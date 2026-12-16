"""Incremental upstream→client relay for the sync HTTP servers.

The whole point of fronting an interactive agent is that tokens appear as the
model produces them. Buffering an SSE response start-to-finish turns
time-to-first-token into time-to-last-token, so this module relays the
upstream response chunk-by-chunk instead — while still returning the complete
buffered body to the caller for content-free accounting (shadow-mode decision
signatures). Chunked transfer framing is emitted when the upstream declares no
Content-Length (the SSE case); requires the handler to speak HTTP/1.1.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from typing import Any, Callable

_CHUNK = 8192
#: Response framing headers: stream_upstream sets exactly one itself, never relays them.
_FRAMING = frozenset({"content-length", "transfer-encoding"})

# Provider-reported quota state, echoed on every response as `anthropic-ratelimit-*`.
# Worth recording because it is the ONLY first-party signal for how a request is charged
# against a plan's budget: billed token counts say what was sent, these say what it cost
# the quota. On cache-heavy traffic the two diverge sharply — a cached read is ~90% off
# the metered price, but whether a *subscription* cap discounts it the same way is not
# published, and this is the measurement that settles it for a given account.
_RATELIMIT_PREFIX = "anthropic-ratelimit-"


def capture_ratelimit(headers: Any) -> dict[str, str] | None:
    """Extract the ``anthropic-ratelimit-*`` response headers, keyed without the vendor
    prefix (``requests-remaining``, ``input-tokens-limit``, ...). Returns None when the
    upstream sent none, so the record stays absent rather than empty. Header values only
    — counters and timestamps, never content."""
    try:
        out = {
            k.lower()[len(_RATELIMIT_PREFIX) :]: v
            for k, v in headers.items()
            if k.lower().startswith(_RATELIMIT_PREFIX)
        }
    except Exception:  # noqa: BLE001 — a diagnostic must never break the relay
        return None
    return out or None


# Billed-usage capture. Works on a plain JSON response and on SSE bytes alike:
# input_tokens appears once near the start (message_start), output_tokens is
# cumulative so the LAST occurrence (final message_delta) is the total.
_USAGE_IN = re.compile(rb'"input_tokens"\s*:\s*(\d+)')
_USAGE_OUT = re.compile(rb'"output_tokens"\s*:\s*(\d+)')
# Prompt-caching: input_tokens counts ONLY the uncached tokens. The cached prefix is billed
# separately as cache_read / cache_creation. The *full* input the heuristic estimates is the
# sum of all three — without these, token accounting (and calibration) is wrong on cached traffic.
_CACHE_READ = re.compile(rb'"cache_read_input_tokens"\s*:\s*(\d+)')
_CACHE_CREATE = re.compile(rb'"cache_creation_input_tokens"\s*:\s*(\d+)')
# The write split by TTL (usage.cache_creation.ephemeral_{1h,5m}_input_tokens): a 1-hour
# write bills at 2x input, a 5-minute one at 1.25x, so the total alone misprices writes.
_CACHE_1H = re.compile(rb'"ephemeral_1h_input_tokens"\s*:\s*(\d+)')
_CACHE_5M = re.compile(rb'"ephemeral_5m_input_tokens"\s*:\s*(\d+)')
# Chat Completions and Gemini name the same counts differently. Chat's prompt_tokens
# INCLUDES its cached tokens (a subset, prompt_tokens_details.cached_tokens); Anthropic's
# input_tokens EXCLUDES them. Mapped to the Anthropic convention so every consumer can
# keep summing input + cache_read + cache_creation. Before this, a Chat Completions or
# Gemini request recorded no usage at all.
_CHAT_IN = re.compile(rb'"prompt_tokens"\s*:\s*(\d+)')
_CHAT_OUT = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')
_CHAT_CACHED = re.compile(rb'"cached_tokens"\s*:\s*(\d+)')
_GEM_IN = re.compile(rb'"promptTokenCount"\s*:\s*(\d+)')
_GEM_OUT = re.compile(rb'"candidatesTokenCount"\s*:\s*(\d+)')
_GEM_CACHED = re.compile(rb'"cachedContentTokenCount"\s*:\s*(\d+)')
# Gemini bills thinking as output but reports it apart from candidatesTokenCount
# (usageMetadata.thoughtsTokenCount); Anthropic's output_tokens and OpenAI's
# completion/output tokens already include their reasoning, so it is added here.
_GEM_THOUGHTS = re.compile(rb'"thoughtsTokenCount"\s*:\s*(\d+)')
# The Responses API reuses Anthropic's key names with OpenAI's semantics: its input_tokens
# INCLUDES the cached prefix and, on GPT-5.6+, the cache write, both broken out under
# input_tokens_details ({cached_tokens, cache_write_tokens}; the prompt-caching guide's own
# cost code is ``input_tokens - cached_tokens - cache_write_tokens``,
# https://developers.openai.com/api/docs/guides/prompt-caching). Read as the Anthropic
# convention, a Codex turn priced its whole cached prefix at the full input rate.
_OAI_DETAILS = re.compile(rb'"(?:input|prompt)_tokens_details"\s*:\s*\{([^{}]*)\}')
_OAI_WRITE = re.compile(rb'"cache_write_tokens"\s*:\s*(\d+)')
# With the thinking-binding-controls beta the API lists, beside usage (in message_start on
# a stream), each thinking block whose prefix had changed but which it let through:
# {"type": "thinking_mismatch_allowed", "path": "messages.1.content.0", ...}. That is the
# provider saying an earlier byte differs from what the block was produced over. Unescaped
# quotes, so model text that merely mentions the name (escaped inside a JSON string) is
# not counted.
_PREFIX_MISMATCH = re.compile(rb'"type"\s*:\s*"thinking_mismatch_allowed"')
_USAGE_SCAN_CAP = 16384  # head/tail window — usage lives at the edges of a stream


def _split_openai_input(out: dict[str, int], details: bytes) -> None:
    """OpenAI's input count includes the cache hit and the cache write; move both out of
    ``input_tokens`` into the Anthropic-convention keys every consumer sums."""
    cm = _CHAT_CACHED.search(details)
    wm = _OAI_WRITE.search(details)
    cached = int(cm.group(1)) if cm else 0
    write = int(wm.group(1)) if wm else 0
    out["input_tokens"] = max(0, out["input_tokens"] - cached - write)
    if cached:
        out["cache_read_input_tokens"] = cached
    if write:
        out["cache_creation_input_tokens"] = write


def eventstream_payloads(blob: bytes) -> bytes:
    """Decoded event JSON from an AWS binary eventstream (Bedrock InvokeModelWithResponseStream),
    newline-joined, for :func:`scan_usage`. Frame = total_len(4) headers_len(4) prelude_crc(4)
    headers payload message_crc(4); a ``chunk`` payload is ``{"bytes": base64(event JSON)}``.
    Read-only and best-effort: CRCs are not checked and a truncated or malformed frame ends the
    scan, since the relayed bytes are never touched."""
    import base64
    import json

    out: list[bytes] = []
    i = 0
    while i + 16 <= len(blob):
        total = int.from_bytes(blob[i : i + 4], "big")
        hlen = int.from_bytes(blob[i + 4 : i + 8], "big")
        if total < 16 + hlen or i + total > len(blob):
            break
        payload = blob[i + 12 + hlen : i + total - 4]
        i += total
        try:
            obj = json.loads(payload)
            out.append(base64.b64decode(obj["bytes"]) if "bytes" in obj else payload)
        except (ValueError, KeyError, TypeError):
            continue
    return b"\n".join(out)


def scan_usage(blob: bytes) -> dict[str, int]:
    """Best-effort billed-token extraction from a response body (JSON or SSE).

    Returns any of ``{"input_tokens", "output_tokens", "cache_read_input_tokens",
    "cache_creation_input_tokens", "ephemeral_1h_input_tokens",
    "ephemeral_5m_input_tokens"}`` found — empty dict when the body carries no usage. The
    cache fields matter: on cached traffic ``input_tokens`` is only the uncached remainder, so
    the true billed input is ``input_tokens + cache_read + cache_creation``.
    """
    out: dict[str, int] = {}
    m = _USAGE_IN.search(blob)
    if m:
        out["input_tokens"] = int(m.group(1))
    if n := len(_PREFIX_MISMATCH.findall(blob)):
        out["prefix_mismatches"] = n  # not a token count: see _PREFIX_MISMATCH
    for key, rx in (
        ("cache_read_input_tokens", _CACHE_READ),
        ("cache_creation_input_tokens", _CACHE_CREATE),
        ("ephemeral_1h_input_tokens", _CACHE_1H),
        ("ephemeral_5m_input_tokens", _CACHE_5M),
    ):
        cm = rx.search(blob)
        if cm:
            out[key] = int(cm.group(1))
    last = None
    for last in _USAGE_OUT.finditer(blob):  # noqa: B007 — want the final (cumulative) one
        pass
    if last is not None:
        out["output_tokens"] = int(last.group(1))
    details = None
    for details in _OAI_DETAILS.finditer(blob):  # noqa: B007 — the final report
        pass
    if "input_tokens" in out and "cache_read_input_tokens" not in out and details is not None:
        # Responses: the final usage report (response.completed), not the first match.
        out["input_tokens"] = int(list(_USAGE_IN.finditer(blob))[-1].group(1))
        _split_openai_input(out, details.group(1))
    if "input_tokens" not in out:
        for rin, rout, rcached in (
            (_CHAT_IN, _CHAT_OUT, _CHAT_CACHED),
            (_GEM_IN, _GEM_OUT, _GEM_CACHED),
        ):
            m = None
            for m in rin.finditer(blob):  # noqa: B007 — the final (cumulative) report
                pass
            if m is None:
                continue
            out["input_tokens"] = int(m.group(1))
            if rin is _CHAT_IN and details is not None:
                _split_openai_input(out, details.group(1))
            else:
                cached = 0
                for cm in rcached.finditer(blob):
                    cached = int(cm.group(1))
                out["input_tokens"] = max(0, out["input_tokens"] - cached)
                if cached:
                    out["cache_read_input_tokens"] = cached
            o = None
            for o in rout.finditer(blob):  # noqa: B007
                pass
            if o is not None:
                out["output_tokens"] = int(o.group(1))
            if rin is _GEM_IN:
                th = None
                for th in _GEM_THOUGHTS.finditer(blob):  # noqa: B007
                    pass
                if th is not None:
                    out["output_tokens"] = out.get("output_tokens", 0) + int(th.group(1))
            break
    return out


#: Usage keys that are summed when one client request costs several upstream calls.
TTL_KEYS = ("ephemeral_1h_input_tokens", "ephemeral_5m_input_tokens")
USAGE_KEYS = (
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "output_tokens",
    *TTL_KEYS,  # the cache write split by TTL: summed like the total it splits
)


def add_usage(total: dict[str, int], part: dict[str, int], *, prefix: str = "") -> None:
    """Add one upstream call's usage into *total* (keys prefixed with *prefix*)."""
    for k in USAGE_KEYS:
        if k in part:
            total[prefix + k] = total.get(prefix + k, 0) + int(part[k] or 0)
    # The provider's prefix-mismatch report is per upstream call and not a token count:
    # summed once into the request total, never into the requery_ share.
    if not prefix and part.get("prefix_mismatches"):
        total["prefix_mismatches"] = total.get("prefix_mismatches", 0) + int(
            part["prefix_mismatches"]
        )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Relay 3xx to the client instead of following it: auto-following would
    re-send the client's Authorization/x-api-key to whatever host the upstream
    names — the client's own HTTP stack must decide that."""

    def redirect_request(self, *a, **k):  # noqa: ANN002, ANN003
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _is_timeout(exc: urllib.error.URLError) -> bool:
    import socket

    return isinstance(exc.reason, (socket.timeout, TimeoutError))


def stream_upstream(
    handler: BaseHTTPRequestHandler,
    url: str,
    body: bytes | None,
    headers: dict[str, str],
    *,
    method: str = "POST",
    timeout: float,
    hop_by_hop: frozenset[str],
    extras: dict[str, str] | None = None,
    want_body: bool = False,
    usage_sink: dict[str, int] | None = None,
    chunk_transform: Callable[[bytes], bytes] | None = None,
    on_upstream_error: Callable[[int, bytes], None] | None = None,
) -> tuple[int, bytes | None]:
    """Send the request and relay the response to *handler* incrementally.

    When ``usage_sink`` is given, the first/last ``_USAGE_SCAN_CAP`` bytes of
    the relayed stream are scanned for billed usage after relay completes and
    the result is merged into the dict — without buffering the full body.

    When ``want_body`` is set, returns the complete response body (buffered as
    it streamed) so callers can run post-hoc accounting (shadow sampling); when
    it is not, the body is relayed but never accumulated — N concurrent large
    streams would otherwise pin N full responses in memory. Always returns the
    relayed HTTP status (a synthetic 502/504 on connection failure) as the first
    element so callers can book accounting only on a confirmed 2xx; the body is
    ``None`` unless ``want_body`` was set and a response was read.
    Once streaming has begun, a mid-stream failure closes the connection —
    there is no valid way to append an error to a partially-delivered body.
    """
    req = urllib.request.Request(
        url,
        data=body,
        headers={**headers, **({"Content-Length": str(len(body))} if body else {})},
        method=method,
    )

    def _error(status: int, payload: bytes) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    try:
        resp = _OPENER.open(req, timeout=timeout)  # noqa: S310 — operator-set upstream
    except urllib.error.HTTPError as exc:
        rbody = exc.read() if exc.fp else b'{"error":"upstream error"}'
        # A 429 carries the most informative quota state of any response — capture it
        # here too, or the one request that proves the cap is the one we fail to record.
        handler._distil_ratelimit = capture_ratelimit(exc.headers)  # type: ignore[attr-defined]
        if on_upstream_error is not None:
            try:
                on_upstream_error(exc.code, rbody)
            except Exception:  # noqa: BLE001 — a callback must never break the relay
                pass
        handler.send_response(exc.code)
        for k, v in exc.headers.items():
            if k.lower() not in hop_by_hop:
                handler.send_header(k, v)
        handler.send_header("Content-Length", str(len(rbody)))
        handler.end_headers()
        handler.wfile.write(rbody)
        return exc.code, None  # non-2xx relayed to client; not a bookable success
    except urllib.error.URLError as exc:
        status = 504 if _is_timeout(exc) else 502
        _error(
            status,
            json.dumps(
                {"error": "upstream connection failed", "detail": str(exc.reason)[:200]}
            ).encode(),
        )
        return status, None
    except TimeoutError:
        _error(504, b'{"error":"upstream timed out"}')
        return 504, None

    with resp:
        # Before relaying: the handler is per-request, so this reaches _emit_detail
        # without threading a return value through every streaming call site.
        handler._distil_ratelimit = capture_ratelimit(resp.headers)  # type: ignore[attr-defined]
        length = resp.headers.get("Content-Length")
        # A transform may change the byte count, so an upstream length can't be relayed.
        chunked = length is None or chunk_transform is not None
        handler.send_response(resp.status)
        for k, v in resp.headers.items():
            # Framing is decided here, never copied: a caller's hop set may omit it.
            if k.lower() not in hop_by_hop and k.lower() not in _FRAMING:
                handler.send_header(k, v)
        for k, v in (extras or {}).items():
            handler.send_header(k, v)
        if chunked:
            handler.send_header("Transfer-Encoding", "chunked")
        else:
            handler.send_header("Content-Length", length)
        handler.end_headers()

        buf = bytearray()
        head = bytearray()
        tail = bytearray()
        try:
            while True:
                # read1: return as soon as ANY bytes arrive (at most one socket
                # read) — resp.read(n) would block until n bytes accumulate,
                # defeating incremental delivery on a dribbling SSE stream.
                chunk = resp.read1(_CHUNK)
                if not chunk:
                    break
                # Accounting always uses the original (unmodified) upstream bytes —
                # usage figures, savings, and shadow decisions must not be based on
                # the client-bound rewrite.
                if want_body:
                    buf += chunk
                if usage_sink is not None:
                    if len(head) < _USAGE_SCAN_CAP:
                        head += chunk
                    tail += chunk
                    if len(tail) > _USAGE_SCAN_CAP:
                        del tail[: len(tail) - _USAGE_SCAN_CAP]
                # Client-bound: transform only what goes to the client.
                out = chunk_transform(chunk) if chunk_transform is not None else chunk
                if out:
                    if chunked:
                        handler.wfile.write(f"{len(out):X}\r\n".encode() + out + b"\r\n")
                    else:
                        handler.wfile.write(out)
                    handler.wfile.flush()
            # Flush any bytes the transform buffered (e.g. StreamGuard holding a
            # partial SSE event across chunk boundaries).
            if chunk_transform is not None and hasattr(chunk_transform, "flush"):
                out = chunk_transform.flush()  # type: ignore[call-arg]
                if out:
                    if chunked:
                        handler.wfile.write(f"{len(out):X}\r\n".encode() + out + b"\r\n")
                    else:
                        handler.wfile.write(out)
                    handler.wfile.flush()
            if chunked:
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
        except OSError:
            # Client disconnected or upstream stalled mid-stream: nothing valid
            # can be appended once bytes have flowed — drop the connection but
            # keep what streamed for accounting.
            handler.close_connection = True
        if usage_sink is not None:
            try:
                usage_sink.update(scan_usage(bytes(head) + b"\n" + bytes(tail)))
            except Exception:  # noqa: BLE001 — usage capture must never break the relay
                pass
        return resp.status, (bytes(buf) if want_body else None)
