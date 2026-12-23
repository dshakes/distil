"""HTTP proxy that applies distil compression to LLM API requests.

Drop-in for any client that honours a ``base_url`` parameter — Anthropic SDK,
OpenAI SDK, LiteLLM, LangChain, etc. Point the client at the proxy and every
``/v1/messages``, ``/v1/chat/completions``, or ``/v1/responses`` request will
have its ``messages`` array compressed before being forwarded to the real
upstream. All other paths and methods are forwarded unchanged.

Usage
-----
::

    from distil.proxy import serve
    serve(host="127.0.0.1", port=8788, upstream="https://api.anthropic.com")

Or as a module::

    python -m distil.proxy
"""

from __future__ import annotations

import contextlib
import json
import os
import ssl
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from . import config_wrap
from . import coldpoint as _coldpoint
from ._log import log
from .adapters.gemini import is_gemini_path
from .httpguard import (
    framing_rejection,
    is_compressible_path,
    is_eventstream_path,
    sigv4_refusal,
    is_messages_path,
    parse_content_length,
    safe_forward_path,
    strip_query,
)
from .otel import request_span, set_result_attrs
from .prefixreplay import credential_scope as _credential_scope
from .prefixreplay import query_credentials as _query_credentials
from .pricing import DEFAULT_MODEL
from .serve_core import (  # noqa: F401 — re-exported: tests and siblings import them from here
    _STREAM_ONLY_FIELDS,
    _ErrStream,
    _expand_should_intercept,
    _has_recoverable_stub,
    _is_timeout,
    _model_from_path,
    _serialize_if_changed,
    _unstream_path,
    buffer_for_expand,
    compress_or_forward,
    open_stream,
    run_expand,
    sse_body,
)
from .tokenizer import DEFAULT as _tokenizer

# ---------------------------------------------------------------------------
# Paths that carry a ``messages`` payload worth compressing
# ---------------------------------------------------------------------------

# Which endpoints carry a compressible body now lives in httpguard.is_compressible_path
# — one definition all three servers share, including the Azure OpenAI path forms.

# Hop-by-hop headers must never be forwarded; they are connection-specific.
_HOP_BY_HOP = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "transfer-encoding",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailers",
        "upgrade",
    }
)


def _cache_ttl(usage: dict[str, Any], key: str) -> int | None:
    """One TTL bucket of the cache write, flat (``scan_usage``) or nested under
    ``usage.cache_creation`` (a parsed body). None when the provider did not report it."""
    if key in usage:
        return int(usage[key] or 0)
    split = usage.get("cache_creation")
    return int(split[key] or 0) if isinstance(split, dict) and key in split else None


def _upstream_error_type(status: int, rbody: bytes) -> str | None:
    """The provider's error `type` for a failed request — content-free.

    Anthropic and OpenAI both return ``{"error": {"type": ..., "message": ...}}``.
    The type is a short enum (``invalid_request_error``, ``rate_limit_error``,
    ``overloaded_error``); the message can quote request content, so it is never
    stored. Returns None for a success or an unparseable body.

    Without this a non-2xx recorded only its status, which cannot distinguish "your
    prompt exceeded the context limit" from "distil corrupted the body" — the two
    diagnoses with opposite fixes.
    """
    if 200 <= status < 300:
        return None
    try:
        err = (json.loads(rbody) or {}).get("error")
        if isinstance(err, dict):
            t = err.get("type")
            if isinstance(t, str) and len(t) <= 64:
                return t
    except (ValueError, TypeError, AttributeError):
        pass
    return f"http_{status}"


def _replay_record(extras: dict[str, str]) -> dict[str, int | str]:
    """The three prefix-replay counters and why the walk stopped, or nothing at all when
    replay did not run. ``replay_stop`` is what lets an in-window cache write be blamed on
    the client or on distil — see :class:`distil.prefixreplay.ReplayStats`.

    `distil dissect` reports `None` for a session with no such fields and says so in
    words ("not recorded"). Writing zeros for a `--no-prefix-replay` session would make
    that read "replay ran and held nothing", which is the opposite diagnosis and sits
    directly beside the cache-read share it would be used to explain.
    """
    if "x-distil-replay-hits" not in extras:
        return {}
    return {
        "replay_hits": int(extras.get("x-distil-replay-hits", 0) or 0),
        "replay_misses": int(extras.get("x-distil-replay-misses", 0) or 0),
        "replay_restored": int(extras.get("x-distil-replay-restored", 0) or 0),
        "replay_stop": extras.get("x-distil-replay-stop", ""),
    }


def _mcp_server(name: object) -> str | None:
    """``mcp__<server>`` for a Claude Code MCP tool name, else None (built-ins)."""
    if not isinstance(name, str) or not name.startswith("mcp__"):
        return None
    server = name.split("__", 2)[1]
    return f"mcp__{server}" if server else None


def _mcp_record(body: Any, tool_tokens: dict[str, int]) -> dict[str, Any]:
    """Per-MCP-server definition tokens sent, and which servers the conversation has
    CALLED so far — names only, never schemas or arguments.

    ``tool_tokens`` maps each non-deferred tool name to its counted size. "Called"
    reads the tool_use blocks already in the request's own history, so it needs no
    state across requests: the latest request of a session knows every server that
    session ever used. Absent when the request carried no MCP definitions, so
    `distil discover` can tell "no connectors" from a record that predates this.
    """
    servers: dict[str, int] = {}
    for name, n in tool_tokens.items():
        s = _mcp_server(name)
        if s is not None:
            servers[s] = servers.get(s, 0) + n
    if not servers:
        return {}
    called: set[str] = set()
    messages = body.get("messages") if isinstance(body, dict) else None
    for msg in messages if isinstance(messages, list) else []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                s = _mcp_server(block.get("name"))
                if s is not None:
                    called.add(s)
    return {"mcp_servers": servers, "mcp_called": sorted(called)}


def billed_input_equiv(usage: dict[str, int] | None, model: str | None, *, prefix: str = "") -> int:
    """Billed usage expressed in base-input tokens — the savings ledger's unit.

    The ledger prices a token at the model's base input rate, so spend distil CAUSES
    (an expand re-query, a shadow replay) is converted into that unit before it is
    added to the distil side: uncached input at 1x, cache read at 0.1x, cache write at
    1.25x (5-minute) or 2x (the 1-hour share the provider reports), output at
    output/input. Then tokens-saved and dollars-saved both net it out.
    An unpriceable model adds the input tokens it sent, unweighted.
    """
    u = usage or {}
    inp = int(u.get(prefix + "input_tokens", 0) or 0)
    cr = int(u.get(prefix + "cache_read_input_tokens", 0) or 0)
    cw = int(u.get(prefix + "cache_creation_input_tokens", 0) or 0)
    cw1h = min(cw, int(u.get(prefix + "ephemeral_1h_input_tokens", 0) or 0))
    out = int(u.get(prefix + "output_tokens", 0) or 0)
    from . import pricing as _pricing

    p = _pricing.resolve(model)
    if p is None:
        return inp + cr + cw
    write = (cw - cw1h) * p.cache_write + cw1h * p.cache_write_1h
    return round((inp * p.input + cr * p.cache_read + write + out * p.output) / p.input)


def requery_input_equiv(usage: dict[str, int] | None, model: str | None) -> int:
    """What this request's ``distil_expand`` re-queries cost, in base-input tokens.

    A re-query is spend distil caused: without compression there would have been one
    call, not several. Added to the distil side of the savings ledger, so a request
    whose expand cost more than its compression saved books a negative saving.
    """
    if not (usage or {}).get("requeries"):
        return 0
    return billed_input_equiv(usage, model, prefix="requery_")


# Upstream socket timeout (seconds). Generous — LLM generations run minutes —
# but finite, so a wedged upstream can never pin a worker thread forever.
_UPSTREAM_TIMEOUT = float(os.environ.get("DISTIL_UPSTREAM_TIMEOUT", "600"))

# Client socket timeout (seconds) — the same bargain as the upstream one above,
# for the other end of the pipe. Without it (StreamRequestHandler.timeout is None)
# a client that opens a connection and then stops reading, or stops sending
# mid-request, pins its handler thread forever: the write blocks on a full socket
# buffer that will never drain. Generous, because HTTP/1.1 keep-alive means an
# idle agent between turns is sitting in exactly this read — but finite, so a
# stalled client leaks a thread for minutes instead of for the process's life.
_CLIENT_TIMEOUT = float(os.environ.get("DISTIL_CLIENT_TIMEOUT", "600"))


class QuietHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that doesn't traceback-spam on client disconnects.

    Agents (Claude Code especially) reset/abandon connections constantly —
    cancelled streams, retries, statusline polls. Those surface here as
    ConnectionResetError/BrokenPipeError in the handler thread; they are
    routine, not bugs. Everything else still gets the stdlib traceback.
    """

    def handle_error(self, request, client_address):  # noqa: ANN001 - stdlib signature
        import sys

        exc = sys.exc_info()[1]
        # socket.timeout (== TimeoutError on 3.10+) joins the list: with a client
        # socket timeout set, a stalled peer surfaces here on write the same way a
        # vanished one does. Upstream timeouts never reach this — they are caught
        # in the handler and answered 504.
        if isinstance(
            exc,
            (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, socket.timeout),
        ):
            return
        super().handle_error(request, client_address)


def _listen(host: str, port: int, handler: type) -> tuple[QuietHTTPServer, bool]:
    """The proxy's server, preferring a socket the supervisor already holds.

    Returns ``(server, activated)``. When *activated* is True the listening
    socket belongs to launchd/systemd, so connections queue in the kernel
    backlog across a crash-and-restart instead of being refused — see
    :mod:`distil.activation`. When it is False we bound the socket ourselves,
    which is the historical behaviour and works identically until we die.
    """
    from .activation import inherited_listener

    inherited = inherited_listener()
    if inherited is None:
        return QuietHTTPServer((host, port), handler), False
    # bind_and_activate=False so TCPServer does not bind a second socket to a
    # port the supervisor is already holding — that would raise EADDRINUSE and
    # turn a fault-tolerance feature into a startup failure.
    server = QuietHTTPServer((host, port), handler, bind_and_activate=False)
    server.socket.close()
    server.socket = inherited
    server.server_address = inherited.getsockname()
    # server_bind() normally sets these and we skipped it; BaseHTTPRequestHandler
    # reads server_name for the Host/Server headers it generates.
    server.server_name = socket.getfqdn(host)
    server.server_port = port
    return server, True


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Relay 3xx instead of following: auto-following would re-send the
    client's credentials to whatever host the upstream redirect names."""

    def redirect_request(self, *a, **k):  # noqa: ANN002, ANN003
        return None


#: CA-bundle variables, in the order the ecosystem already resolves them. distil
#: honours the names a corporate environment has ALREADY set for curl/requests
#: rather than inventing a distil-specific one nobody has exported.
_CA_BUNDLE_VARS = ("DISTIL_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE")


def ca_bundle_path() -> str | None:
    """The CA bundle to trust for upstream TLS, or None for the system default.

    Behind an SSL-inspecting corporate proxy (Zscaler, Netskope, a company MITM
    box) every outbound TLS connection is re-signed by an internal CA. Python
    does not read the macOS keychain or the Windows store for this, so distil's
    upstream call fails certificate verification while curl and the browser —
    which do read them, or have been pointed at the corporate bundle — work
    fine. The user sees "upstream connection failed" and concludes distil is
    broken, which from where they are sitting is indistinguishable from true.

    Returns the first variable that names a file that actually exists. A path
    that does not exist is ignored rather than passed to OpenSSL, which would
    raise at context-construction time and take down the proxy at startup for a
    stale export in someone's shell profile.
    """
    for var in _CA_BUNDLE_VARS:
        val = (os.environ.get(var) or "").strip()
        if val and os.path.isfile(val):
            return val
    return None


def tls_failure_hint(reason: object) -> str | None:
    """Turn a certificate-verification failure into the sentence that fixes it.

    Raw, this arrives as ``[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify
    failed: unable to get local issuer certificate``, which reads like distil is
    broken. It usually means one thing: an SSL-inspecting corporate proxy is
    re-signing traffic with a CA that Python does not trust. The user's browser
    and curl work, so distil looks uniquely at fault.

    Returns None for every other connection error — a hint about certificates on
    a DNS failure or a refused connection is worse than silence, because it sends
    the reader somewhere the problem is not.
    """
    text = str(reason)
    if "CERTIFICATE_VERIFY_FAILED" not in text and "SSLCertVerificationError" not in text:
        return None
    current = ca_bundle_path()
    if current is not None:
        return (
            f"TLS verification failed against the CA bundle at {current} "
            f"(from {_which_ca_var()}). That file exists but does not contain the "
            "issuer your network re-signs with — check it is the full corporate "
            "root chain, not a single leaf certificate."
        )
    return (
        "This is what an SSL-inspecting corporate proxy looks like: traffic is "
        "re-signed by an internal CA that Python does not trust, so curl and your "
        "browser work while distil does not. Point distil at your organisation's "
        "CA bundle, e.g. export REQUESTS_CA_BUNDLE=/path/to/corp-ca.pem (or "
        "SSL_CERT_FILE / CURL_CA_BUNDLE / DISTIL_CA_BUNDLE), then restart the proxy."
    )


def _which_ca_var() -> str:
    """Which variable supplied the active bundle — named so the user edits the
    right one when several are exported and only the first takes effect."""
    for var in _CA_BUNDLE_VARS:
        val = (os.environ.get(var) or "").strip()
        if val and os.path.isfile(val):
            return var
    return "(none)"


def _build_opener() -> urllib.request.OpenerDirector:
    """The upstream opener, with a corporate CA bundle applied when present.

    Verification is never disabled. There is no distil flag to turn it off, and
    that is deliberate: "it works with verification off" is how a proxy holding
    every prompt on the machine ends up trusting anything on the wire.
    """
    bundle = ca_bundle_path()
    if bundle is None:
        return urllib.request.build_opener(_NoRedirect)
    ctx = ssl.create_default_context(cafile=bundle)
    return urllib.request.build_opener(_NoRedirect, urllib.request.HTTPSHandler(context=ctx))


_OPENER = _build_opener()


# ---------------------------------------------------------------------------
# Token-saving estimator
# ---------------------------------------------------------------------------


def _image_tokens(block: dict[str, Any]) -> int:
    """Billed token cost of a vision block, which is NOT its base64 length.

    Providers price an image by pixel area, so counting the base64 payload as
    text (or, as this function used to, not counting it at all) makes the
    baseline wrong for any agent that screenshots. Left uncounted, an elided
    duplicate scored as *negative* savings: zero on the before side, the
    replacement stub's tokens on the after side.
    """
    from .compress.vision import block_tokens

    # Shared with the eligibility census, which is compared against this baseline by an
    # exhaustiveness test — so the rule lives in one place rather than two.
    return block_tokens(block)


def _image_url_tokens(block: dict[str, Any]) -> int:
    """Billed token cost of an OpenAI ``image_url`` content part.

    Same rule as :func:`_image_tokens`, on OpenAI's shape: the source dict lives
    under ``image_url`` rather than ``source``. Shared with
    ``adapters.openai``'s eligibility census via ``vision.source_tokens`` so both
    sides of the exhaustiveness check agree.
    """
    from .compress.vision import source_tokens

    src = block.get("image_url")
    return source_tokens(src if isinstance(src, dict) else None)


def _count_messages(msgs: list[dict[str, Any]]) -> int:
    """Heuristic token count of an Anthropic/OpenAI messages list."""
    total = 0
    for msg in msgs:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += _tokenizer.count(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "image":
                    total += _image_tokens(block)
                    continue
                if block.get("type") == "image_url":
                    total += _image_url_tokens(block)
                    continue
                # Extended thinking carries its payload under `thinking`, not `text`.
                # On Claude 4.6+ prior-turn thinking is re-sent as input and BILLED, so
                # leaving it out of the baseline hid real tokens from every percentage
                # distil reports: they were in neither the before nor the after count.
                # distil does not rewrite these blocks (the provider pins them by
                # signature and re-expands server-side), but it must SEE them.
                # The two block types keep their payload under DIFFERENT keys:
                # `thinking` holds text under "thinking"; `redacted_thinking` holds an
                # opaque blob under "data". Reading "redacted_thinking" as a key finds
                # nothing on a real block, so those tokens counted as zero — the same
                # blind spot this change exists to remove. Kept aligned with the census
                # in adapters.anthropic, which reads both.
                if block.get("type") == "thinking":
                    tval = block.get("thinking")
                    if isinstance(tval, str):
                        total += _tokenizer.count(tval)
                elif block.get("type") == "redacted_thinking":
                    tval = block.get("data")
                    if isinstance(tval, str):
                        total += _tokenizer.count(tval)
                for key in ("text", "content"):
                    val = block.get(key)
                    if isinstance(val, str):
                        total += _tokenizer.count(val)
                    elif isinstance(val, list):
                        for sub in val:
                            if isinstance(sub, dict):
                                if sub.get("type") == "image":
                                    total += _image_tokens(sub)
                                    continue
                                if sub.get("type") == "image_url":
                                    total += _image_url_tokens(sub)
                                    continue
                                sv = sub.get("text", "")
                                if isinstance(sv, str):
                                    total += _tokenizer.count(sv)
    return total


def _adapter_census() -> dict[str, int] | None:
    """The eligibility census left by this thread's most recent compression pass.

    Read here rather than threaded through the call sites because all three relays
    (JSON, streaming, expand-splice) compress on the handler's own thread, and every
    entry point opens a fresh census — so the value is this request's by construction.
    """
    try:
        from .adapters.anthropic import take_census

        return take_census()
    except Exception:  # noqa: BLE001 — a diagnostic must never break a request
        return None


_loops_tls = threading.local()


def _take_loops() -> dict[str, Any] | None:
    """This thread's loop/re-fetch record for the request just compressed (read once)."""
    rec = getattr(_loops_tls, "record", None)
    _loops_tls.record = None
    return rec


def _adapter_quote_hazard() -> dict[str, int] | None:
    """This thread's most recent quote-survival counts, or None when no edit needed one."""
    try:
        from .adapters.anthropic import take_quote_hazard

        return take_quote_hazard()
    except Exception:  # noqa: BLE001 — a diagnostic must never break a request
        return None


def _tokens_saved(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> int:
    """Rough estimate of tokens saved via the default heuristic tokeniser."""
    return max(0, _count_messages(before) - _count_messages(after))


# ---------------------------------------------------------------------------
# Handler factory
# ---------------------------------------------------------------------------


_VERSION_CHECK_TTL = 30.0  # seconds between on-disk version re-checks (throttled, cheap)


def _warn_if_version_skew(state: dict[str, Any]) -> None:
    """Warn ONCE if distil was upgraded on disk while this long-lived proxy keeps
    running its old in-memory code — a running interpreter can't reload itself, so
    an in-place ``pip install -U`` leaves the proxy stale until it is restarted.

    Throttled by ``_VERSION_CHECK_TTL`` so it costs ~nothing per request. ``state``
    carries ``{"running": <version at start>, "checked": ts, "warned": bool}``.
    """
    import sys
    import time

    if state.get("warned"):
        return
    now = time.monotonic()
    if now - state.get("checked", 0.0) < _VERSION_CHECK_TTL:
        return
    state["checked"] = now
    try:
        from importlib.metadata import version as _pkg_version

        installed = _pkg_version("distil-llm")
    except Exception:  # noqa: BLE001 — a version check must never affect a request
        return
    running = state.get("running")
    if running and installed != running:
        state["warned"] = True
        print(
            f"distil: upgraded on disk to {installed}; this proxy still runs {running} "
            "— restart wrap to pick up the new version.",
            file=sys.stderr,
        )


def _mark_session_traffic() -> None:
    """Flip this wrap session's traffic marker to "1" — agent traffic reaches
    the proxy. Only acts when the marker exists (i.e. wrap_run created it), so
    a standalone `distil proxy` that happens to inherit DISTIL_SESSION never
    fabricates one."""
    from .ledger import session_marker_path

    mp = session_marker_path()
    try:
        if mp is not None and mp.exists():
            mp.write_text("1", encoding="utf-8")
    except OSError:
        pass


def build_handler(
    upstream: str,
    *,
    lossless_only: bool = False,
    verbatim: bool = False,
    shape_output: str = "auto",
    savings: Any = None,
    flush_every: int = 10,
    expand: bool = False,
    shadow_rate: float = 0.0,
    retention_rate: float = 0.0,
    session_delta: bool = False,
    prefix_replay: bool = True,
    diagnostic: bool = False,
    cold_point: bool = True,
    arm: str = "",
) -> type[BaseHTTPRequestHandler]:
    """Return a ``BaseHTTPRequestHandler`` subclass configured for *upstream*.

    Parameters
    ----------
    upstream:
        Base URL of the real LLM API, e.g. ``"https://api.anthropic.com"``.
        Must not have a trailing slash.
    lossless_only:
        When *True* only Tier-0 lossless transforms are applied.
    shape_output:
        Output-compression mode (``"auto"``/``"off"``/``"light"``/``"aggressive"``).
        When not ``"off"`` and lossy compression is permitted, a verbosity-control
        ``role:"system"`` directive is appended so the model emits fewer tokens.
        ``"auto"`` (the default) asks :func:`distil.output.resolve_shape_output` to
        decide from the live shadow evidence; the resolved decision and its reason
        are exposed on the returned handler as ``shape_decision``.
    """

    _upstream = upstream.rstrip("/")
    # A/B holdout (distil.abtest): this session is the control arm, so every lever is
    # off — no compression (not even Tier-0), no shaping, no expand tool, no cold-point,
    # no prefix replay, no shadow replays. The request body is forwarded as received
    # (see the first branch of _handle_compressible); receipts and the per-request
    # record still run, tagged arm=holdout. Always safe: it is exactly the traffic the
    # agent would have sent without distil.
    # arm="auto" (the managed `distil proxy`, which has no wrap session): the arm is
    # drawn per client CONVERSATION instead, request by request (distil.abtest
    # ConversationArms). Build-time levers stay on; a held-out conversation's requests
    # take the verbatim branch below and skip shadow sampling.
    _conv_arms: Any = None
    if arm == "auto":
        from .abtest import ConversationArms

        _conv_arms, arm = ConversationArms(), ""
    _holdout = arm == "holdout"
    if _holdout:
        verbatim, expand, session_delta, prefix_replay, cold_point = (
            True,
            False,
            False,
            False,
            False,
        )
        shape_output, shadow_rate, retention_rate = "off", 0.0, 0.0
    # A human-readable mode label, echoed on every compressed response as
    # x-distil-mode so a user seeing ▼0 can tell *why*: verbatim disables the
    # reversible digest (savings come only from lossless whitespace/JSON), so
    # ▼0 there is the mode, not a bug.
    _mode_label = "verbatim" if verbatim else ("lossless-only" if lossless_only else "digest")
    # Stamp the recorder so every savings row records the mode it was produced under
    # — answers "why was ▼ low?" from the ledger instead of by inference.
    if savings is not None:
        savings.mode = _mode_label

    # lossless-only is a hard safety boundary: with no injected expand tool the
    # agent can never recover a Tier-1 digest stub, so a stub there is irreversibly
    # lossy. Force Tier-0-only (verbatim) whenever lossless_only is set. The label
    # above stays distinct so x-distil-mode still reports which of the two it is.
    from .policy import may_compress_lossy, session_auth_mode

    # Route the lossy-allowed decision through policy as the single source of truth:
    # subscription / OAuth sessions are lossless-only (a tightening boundary a project
    # can never loosen). This forces Tier-0-only (verbatim) and gates output shaping.
    # Keyed on real billing, not just the flag: `--expand` on a subscription leaves
    # lossless_only False, and must still never get output shaping.
    _auth_mode = session_auth_mode(lossless_only)
    _lossy_ok = may_compress_lossy(_auth_mode)
    # Resolve `auto` HERE, where the policy answer already is — every entry point
    # (serve, wrap_run's in-thread proxy, the hot-swap worker, aproxy) builds its
    # handler through this function, so one call covers all of them and no caller
    # can arrive with an unresolved mode. `wrap_run` resolves first and passes the
    # concrete level down, so this is a no-op there and the worker cannot decide
    # differently mid-session from a ledger that moved.
    from .output import resolve_shape_output

    _shape = resolve_shape_output(shape_output, lossy_ok=_lossy_ok)
    shape_output = _shape.level
    # lossless-only forces verbatim because an *unrecoverable* Tier-1 stub is
    # irreversibly lossy in-context. But `--expand` injects distil_expand, so every
    # stub IS recoverable — the very condition the verbatim-force guards against no
    # longer holds. So an explicit `--expand` lifts the force even on a subscription:
    # the user opted in, and nothing is irreversibly lost. The default (no --expand)
    # stays lossless-only. Output shaping stays gated on `_lossy_ok` (PAYG-only) — it
    # rewrites the *response*, which expand does not make recoverable. See issue #28.
    #
    # Recoverable by default: wherever lossy Tier-1 digest WILL run (any metered/PAYG
    # session that didn't force verbatim), turn the expand loop ON so every stub the
    # digest leaves is recoverable via distil_expand. streamexpand keeps this fully
    # streaming (it speculatively relays and only intercepts an actual expand call), so
    # there is no TTFT reason to leave a metered session emitting irreversible stubs —
    # the exact harm the subscription force-verbatim prevents, now closed on PAYG too.
    # An explicit --verbatim (verbatim=True) still wins; subscription stays lossless-only.
    if _lossy_ok and not verbatim:
        expand = True
    verbatim = verbatim or not (_lossy_ok or expand)
    # Disclose injection on EVERY route into it on a flat-rate session, not just
    # one. This used to be gated on `lossless_only and expand`, which is only the
    # `--lossless-only --expand` spelling. The other way in — `distil default
    # --mode expand`, which is what the docs tell a subscription user to run —
    # leaves lossless_only False, so the notice never fired and the user opted
    # into tool injection with no notice at all. Injecting into a first-party
    # session is precisely what onboard.py promises the safe default does not do,
    # so whoever leaves that path is owed a sentence saying so.
    #
    # Keyed on real billing, not on the flag: the flag says which spelling was
    # used, `subscription_mode()` says whether this is a flat-rate session.
    if expand:
        from .doctor import subscription_mode as _sub_mode

        if lossless_only or _sub_mode():  # startup-only; not on the request path
            import sys as _sys

            print(
                "distil: recoverable digest ON for a flat-rate session (you opted in "
                "with --expand). distil_expand is injected, so nothing is irreversibly "
                "lost — but the request IS modified, which the subscription-safe "
                "default never does. Drop --expand to go back to lossless-only.",
                file=_sys.stderr,
            )

    # Learning flywheel state (loaded once when expand is on): the learned
    # keep-byte-exact policy + the accumulating expand stats. See distil.learn.
    _learn_stats = None
    _expand_keep = None
    _flywheel_on = False
    if expand:
        from . import query_flywheel
        from .learn import ExpandStats, keep_predicate

        _learn_stats = ExpandStats.load()
        _expand_keep = keep_predicate(_learn_stats)
        # Phase-2 dark collection under --expand: an expand IS a label ("the model asked
        # for this block back"), and handles are recoverable here.
        query_flywheel.enable()
        _flywheel_on = True
    elif shadow_rate > 0:
        # Shadow mode supplies a STRONGER label without --expand: a sampled A/B verdict
        # says whether compressing this request changed the agent's next action, which
        # is the property the certificate is about. It is on by default and works on
        # every configuration, subscription included — where expand labels can never
        # exist at all. Without this the flywheel could only ever learn from the one
        # configuration most users are told not to run, which is why the shipped
        # query-salience model stayed inert.
        from . import query_flywheel

        query_flywheel.enable()
        _flywheel_on = True

    # Outcome-guided policy (always on — never-regressing by construction):
    # content classes whose digestion co-occurred with END-TO-END task
    # regressions are kept byte-exact. See distil.compress.guideline.
    from .compress.guideline import OutcomeStats

    _outcome_keep = OutcomeStats.load().keep_predicate()

    # Eager-load the other request-path module that handlers import lazily, so a
    # proxy upgraded in place never loads a post-upgrade .py mid-serve against the
    # already-running interpreter (version skew). guideline is warmed just above;
    # streamrelay is the remaining per-request import. Warmed here at server setup
    # the per-request `from .streamrelay import ...` is a module-cache hit, and CLI
    # cold start stays cheap because this is not run at `import distil` time.
    from .streamrelay import stream_upstream as _stream_upstream  # noqa: F401

    # Cold-point recompression (ADR 0014): on a turn that arrives after the provider's
    # cache for the conversation has certainly expired, evict older tool_results to
    # recoverable stubs. Only where the recoverable digest already runs (expand on, not
    # verbatim — which excludes lossless-only unless the user opted into --expand, the
    # same policy as every other stub). Not with --session-delta: its references would
    # be evicted into stubs of stubs. `DISTIL_COLD_POINT=0` is the kill switch for
    # installs whose argv is pinned in a launch agent.
    _cold_on = (
        cold_point
        and expand
        and not verbatim
        and not session_delta
        and os.environ.get("DISTIL_COLD_POINT", "1") != "0"
    )

    def _learn_keep(text: str) -> bool:
        return _outcome_keep(text) or (_expand_keep is not None and _expand_keep(text))

    def _on_compressed(kind: str, original: Any, compressed: Any, store: Any) -> None:
        """After the messages/contents compressors (serve_core): tally what was digested
        by content-free signature, and feed the live retention meter (messages only)."""
        _loops_tls.record = None
        try:  # extra steps the agent took, and which of them compression caused
            from .loops import detect, feed_stats

            _rep = detect(compressed if compressed is not None else [])
            _loops_tls.record = _rep.as_record()
            if _rep.handles and _learn_stats is not None and store is not None:
                from .learn import signature

                def _sig(h: str) -> str | None:
                    from .expand import is_miss

                    try:
                        text = store.expand(h)
                        return None if is_miss(text) else signature(text)
                    except Exception:  # noqa: BLE001 — a diagnostic must never break a request
                        return None

                if feed_stats(_rep, _learn_stats, _sig):
                    _learn_stats.save()
        except Exception:  # noqa: BLE001 — a diagnostic must never break a request
            log.debug("loop detection failed", exc_info=True)
        if _learn_stats is not None and getattr(store, "handles", None):
            from .learn import signature

            for h in store.handles:
                try:
                    _learn_stats.record_digest(signature(store.expand(h)))
                except Exception:  # noqa: BLE001 — learning never breaks a request
                    log.debug("learning tally failed", exc_info=True)
        # Live retention meter: sampled, content-free (counts only), fail-open.
        if kind == "messages" and _retention_meter is not None and _retention_meter.enabled:
            _retention_meter.observe(original, compressed, store)

    # Shadow-mode live decision-equivalence: sample a fraction of requests, run the
    # decision uncompressed too (in the background), and record whether it matched.
    _shadow_sampler = None
    _shadow_ledger = None
    _shadow_counters = None
    _shadow_threads: list[threading.Thread] = []
    _shadow_threads_lock = threading.Lock()
    from . import __version__ as _running_version

    # Version-skew guard: a long-lived wrap proxy keeps running the code it started
    # with, even after an in-place upgrade. Stamp the running version; the request
    # path re-checks the installed version (throttled) and warns once on drift.
    _version_state: dict[str, Any] = {"running": _running_version}
    if shadow_rate and shadow_rate > 0:
        from .shadow import ShadowCounters, ShadowLedger, ShadowSampler

        _shadow_sampler = ShadowSampler(shadow_rate)
        _shadow_ledger = ShadowLedger()
        _shadow_counters = ShadowCounters()

    # `distil audit`: None unless the user opted in (distil/referee.py). Never on a
    # held-out session (every lever off) or a diagnostic handler, and never on a
    # subscription/OAuth session: `_lossy_ok` comes from real billing
    # (policy.session_auth_mode), and a replay there draws on the plan's rate limit
    # while the per-token dollar cap means nothing on flat-rate billing. Fail-open.
    _auditor = None
    if _lossy_ok and not (_holdout or diagnostic):
        from .referee import Auditor

        _auditor = Auditor.load()

    # Live fact-retention meter: same posture as shadow (sampled, off by default), but
    # cheaper — it needs no second upstream call, only an in-process scan, and it
    # persists counts alone.
    _retention_meter = None
    if retention_rate and retention_rate > 0:
        from .retention import LiveMeter

        _retention_meter = LiveMeter(retention_rate)

    # Drift guard — the budget alarm that acts. When the anytime-valid e-process
    # (distil.drift) proves live decision-change above the shared budget, every later
    # request is served lossless-only (Tier-0, no digest, no output shaping), across
    # restarts, until `distil reset --drift-guard`. Default ON; DISTIL_NO_DRIFT_GUARD=1 opts
    # out. Cost on the request path is one attribute read: the guard is seeded here and
    # fed by the shadow thread, never by a file scan. start() never raises.
    from .drift import RELEASE_CMD as _RELEASE_CMD
    from .drift import DriftGuard

    # A diagnostic handler (doctor's self-test) reads the hold but writes nothing and
    # starts no watcher: a health check must not migrate or quarantine state.
    _drift_guard = DriftGuard.start(watch=not diagnostic, write=not diagnostic)

    def _thinking_lineage(raw: bytes) -> bool:
        """A preserved-thinking lineage is never shaped (ADR 0028), so its shadow rows are
        shape=off evidence whatever the configured level."""
        try:
            from . import thinkguard

            b = json.loads(raw)
            return isinstance(b, dict) and thinkguard.lineage(b)
        except Exception:  # noqa: BLE001 — a label must never break the shadow
            return False

    def _request_mode() -> tuple[bool, str]:
        """(held, x-distil-mode) for one request. Fail-open: a broken guard means the
        request is served exactly as configured, never refused."""
        try:
            held = bool(_drift_guard.engaged)
        except Exception:  # noqa: BLE001 — the alarm must never break a request
            held = False
        return held, ("lossless-only" if held and not verbatim else _mode_label)

    if _request_mode()[0] and not verbatim and not _drift_guard.held:
        import sys as _sys

        print(
            "distil: lossy compression is not certified on this machine's traffic — "
            f"{_drift_guard.uncertified}. Serving lossless-only; it re-checks hourly and "
            "resumes once fresh evidence is inside the budget. Opt out: "
            "DISTIL_NO_DRIFT_GUARD=1.",
            file=_sys.stderr,
        )
    elif _request_mode()[0] and not verbatim:
        import sys as _sys

        print(
            "distil: drift alarm tripped — live decision-change exceeded the certified "
            "budget, so this proxy serves lossless-only. Recalibrate (distil calibrate), "
            f"then release: {_RELEASE_CMD}. Opt out: DISTIL_NO_DRIFT_GUARD=1.",
            file=_sys.stderr,
        )

    def _book_overhead(
        kind: str, model: str | None, calls: list[dict[str, int]], conv: str = ""
    ) -> None:
        """Book upstream calls distil made on the user's key that no client asked for
        (shadow replays): net them out of the savings ledger, and append their usage to
        ``sessions/<sid>.overhead.jsonl`` so per-session cost (``distil ab``) includes
        them. Content-free, fail-open."""
        if not calls:
            return
        try:
            from .streamrelay import add_usage

            total: dict[str, int] = {}
            for c in calls:
                add_usage(total, c)
            if savings is not None:
                savings.record(0, billed_input_equiv(total, model), model=model)
            from . import ledger as _ledger

            rp = _ledger.session_requests_path()
            if rp is not None:
                from . import _filelock

                op = rp.with_name(rp.name.replace(".requests.jsonl", ".overhead.jsonl"))
                with _filelock.locked(op), op.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "ts": time.time(),
                                "kind": kind,
                                "model": model,
                                "calls": len(calls),
                                "conv": conv or None,
                                **total,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
        except Exception:  # noqa: BLE001 — bookkeeping must never break a replay
            log.debug("overhead booking failed", exc_info=True)

    # First-POST latch for the session traffic marker: only the 0→1 transition
    # matters, so after one write the check is a single list lookup.
    _traffic_seen = [False]

    class _DistilHandler(BaseHTTPRequestHandler):
        # HTTP/1.1 so streamed responses can use chunked transfer framing
        # (every non-streaming response still carries an exact Content-Length).
        protocol_version = "HTTP/1.1"

        # StreamRequestHandler.setup() applies this to the accepted socket, so
        # no read or write to a client can block forever. Read at class-creation
        # time (build_handler runs per server), so tests can dial it down.
        timeout = _CLIENT_TIMEOUT

        #: The resolved output-shaping decision and the sentence explaining it —
        #: read by `serve` to print the reason once, and by tests.
        shape_decision = _shape

        # ----------------------------------------------------------------
        # Silence request logs — quiet by design
        # ----------------------------------------------------------------

        def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
            pass

        # ----------------------------------------------------------------
        # HTTP verb dispatch
        # ----------------------------------------------------------------

        def do_POST(self) -> None:  # noqa: N802
            if not _traffic_seen[0]:
                _traffic_seen[0] = True
                _mark_session_traffic()
            _warn_if_version_skew(_version_state)
            p = strip_query(self.path)
            _refusal = sigv4_refusal(p, self.headers.get("Authorization"))
            if _refusal:
                self._reject(400, _refusal)
                return
            if is_compressible_path(p) or is_gemini_path(p):
                # Content-free integration-surface counter (census schema 3).
                try:
                    from . import surfaces as _surfaces

                    _surfaces.bump(p)
                except Exception:  # noqa: BLE001 — counting must never affect a request
                    pass
                # Cold-point lineage this request planned against (ADR 0014). Closed in
                # `finally`, AFTER the response is fully relayed: a stream or an expand
                # re-query refreshes the provider's cache later than the forward did, and
                # the lineage is "in flight" (never cold) until then.
                self._distil_cold_key: str | None = None
                try:
                    self._handle_compressible()
                finally:
                    if self._distil_cold_key is not None:
                        _coldpoint.end(self._distil_cold_key)
            else:
                self._passthrough()

        def do_GET(self) -> None:  # noqa: N802
            if strip_query(self.path) == "/distil/health":
                self._respond_health()
                return
            if "websocket" in (self.headers.get("Upgrade") or "").lower():
                # Codex opens the Responses API as a WebSocket first. This proxy is
                # plain HTTP: relaying the upgrade as a GET would silently bypass
                # compression, so refuse loudly and let the client use HTTP POST.
                log.warning("WebSocket upgrade refused on %s — client should use HTTP", self.path)
                body = (
                    b'{"error":{"type":"websocket_unsupported","message":"distil proxy '
                    b"speaks HTTP only; disable WebSocket (codex: supports_websockets=false, "
                    b'or use distil wrap -- codex)"}}'
                )
                self.send_response(426)
                self.send_header("Upgrade", "http/1.1")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._passthrough()

        def _respond_health(self) -> None:
            # Liveness probe for load balancers/k8s: answers locally, never
            # touches the (billed) upstream and needs no auth.
            payload = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_PUT(self) -> None:  # noqa: N802
            self._passthrough()

        def do_DELETE(self) -> None:  # noqa: N802
            self._passthrough()

        def do_PATCH(self) -> None:  # noqa: N802
            self._passthrough()

        def do_HEAD(self) -> None:  # noqa: N802
            self._passthrough()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._passthrough()

        # ----------------------------------------------------------------
        # Helpers
        # ----------------------------------------------------------------

        def _read_body(self) -> bytes | None:
            """Read the request body; on a malformed/oversized/chunked request,
            send the error response itself and return None (caller just returns)."""
            framing = framing_rejection(
                self.headers.get_all("Content-Length") or [],
                self.headers.get_all("Transfer-Encoding") or [],
            )
            if framing.reject is not None:
                # A TE-framed body would otherwise be read as empty and silently
                # dropped — fail loudly instead (LLM SDKs always send a length).
                # _reject closes the connection: the undrained body is still queued
                # on the socket, and parsing it as the next request is the desync
                # this rejection exists to prevent.
                self._reject(*framing.reject)
                return None
            # The guard's canonical value — see the gateway's _read_body.
            length = parse_content_length(framing.content_length)
            if length is None:
                self._reject(413, "request body too large or malformed Content-Length")
                return None
            return self.rfile.read(length) if length else b""

        def _reject(self, code: int, message: str) -> None:
            # Close the connection on EVERY rejection. All of them answer from the
            # headers alone, before _read_body runs, so whatever body the client
            # already sent is still queued on the socket; on a keep-alive HTTP/1.1
            # connection the next parse would read those bytes as a second request,
            # which is request smuggling. Framing was only the loudest case of it —
            # a 413, a 400 on the path, and every auth 401/403/429 leave exactly the
            # same undrained body behind. One close here covers every caller, and
            # the cost on an error path is one reconnect.
            self.close_connection = True
            body = json.dumps({"error": message}).encode()
            self._relay(code, {"Content-Type": "application/json"}, body)

        def _client_headers(self, *, identity: bool = False) -> dict[str, str]:
            """Client headers with hop-by-hop stripped (Content-Length excluded
            so we can recompute it after compression). ``identity=True`` also
            drops Accept-Encoding: on compressible paths a gzip upstream body
            would silently defeat the expand loop and shadow decision parsing
            (both read the response), so those requests ask for identity."""
            out = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
            if identity:
                out = {k: v for k, v in out.items() if k.lower() != "accept-encoding"}
            return out

        def _relay(
            self,
            status: int,
            resp_headers: dict[str, str],
            resp_body: bytes,
            extras: dict[str, str] | None = None,
        ) -> None:
            """Write *status*, *resp_headers*, optional *extras*, and *resp_body* to caller."""
            self.send_response(status)
            for k, v in resp_headers.items():
                if k.lower() not in _HOP_BY_HOP:
                    self.send_header(k, v)
            if extras:
                for k, v in extras.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def _post_upstream(
            self,
            path: str,
            body: bytes,
            headers: dict[str, str],
        ) -> tuple[int, dict[str, str], bytes]:
            """POST *body* to upstream *path*. Returns (status, headers, body)."""
            if safe_forward_path(path) is None:
                return (
                    400,
                    {"Content-Type": "application/json"},
                    b'{"error":"invalid request path"}',
                )
            url = _upstream + path
            req = urllib.request.Request(
                url,
                data=body,
                headers={**headers, "Content-Length": str(len(body))},
                method="POST",
            )
            # Module-cache hit: streamrelay is warmed at server setup (see above).
            from .streamrelay import capture_ratelimit

            try:
                with _OPENER.open(req, timeout=_UPSTREAM_TIMEOUT) as resp:
                    rbody = resp.read()
                    rhdrs = {k: v for k, v in resp.headers.items() if k.lower() not in _HOP_BY_HOP}
                    self._distil_ratelimit = capture_ratelimit(resp.headers)
                    return resp.status, rhdrs, rbody
            except urllib.error.HTTPError as exc:
                rbody = exc.read() if exc.fp else b'{"error":"upstream error"}'
                rhdrs = {k: v for k, v in exc.headers.items() if k.lower() not in _HOP_BY_HOP}
                self._distil_ratelimit = capture_ratelimit(exc.headers)
                return exc.code, rhdrs, rbody
            except urllib.error.URLError as exc:
                status = 504 if _is_timeout(exc) else 502
                payload: dict[str, Any] = {
                    "error": "upstream connection failed",
                    "detail": str(exc.reason)[:200],
                }
                hint = tls_failure_hint(exc.reason)
                if hint:
                    payload["hint"] = hint
                rbody = json.dumps(payload).encode()
                return status, {"Content-Type": "application/json"}, rbody
            except TimeoutError:
                rbody = b'{"error":"upstream timed out"}'
                return 504, {"Content-Type": "application/json"}, rbody

        # ----------------------------------------------------------------
        # Compression path
        # ----------------------------------------------------------------

        def _handle_compressible(self) -> None:
            if safe_forward_path(self.path) is None:
                self._reject(400, "invalid request path")
                return
            raw = self._read_body()
            if raw is None:
                return  # _read_body already sent the error response
            headers = self._client_headers(identity=True)
            extras: dict[str, str] = {}
            # The drift guard's hold, decided once per request: Tier-0 only (the same
            # force lossless_only applies) and no output shaping. The expand tool stays
            # injected, so stubs already in the history remain recoverable and the
            # cached tools prefix does not change shape at the trip.
            _held, _req_mode = _request_mode()
            # Bedrock's streamed answer is binary eventstream: no digest handles (so no
            # distil_expand tool the splice/loop could not resolve), Tier-0 only.
            _eventstream = is_eventstream_path(self.path)
            _expand_here = expand and not _eventstream
            _verb = verbatim or _held or _eventstream
            _shape_ok = _lossy_ok and not _held
            if _held and savings is not None:
                savings.mode = _req_mode
            # The URL's ?key= (Gemini) is a credential too: see prefixreplay.query_credentials.
            _creds = {**headers, **_query_credentials(self.path)}
            _cold_scope = _coldpoint.account_scope(_creds) if _cold_on else ""
            store: Any = None  # RestoreStore once messages are compressed (for expand)
            before_tok: int | None = None  # set only if a messages/gemini branch below runs
            after_tok: int | None = None
            # Savings are booked only after a confirmed 2xx (P0-1): (before, after, model).
            _pending_savings: tuple[int, int, str | None] | None = None

            # Reset per request: a keep-alive connection reuses this handler instance.
            self._distil_arm, self._distil_conv, self._distil_rate = arm, "", None
            try:
                body: dict[str, Any] = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                # Not valid JSON — forward as-is, no extras.
                status, rhdrs, rbody = self._post_upstream(self.path, raw, headers)
                self._relay(status, rhdrs, rbody)
                return
            _hold = _holdout
            if _conv_arms is not None:
                try:
                    from .abtest import CONV_HEADER, HOLDOUT

                    _a, self._distil_conv = _conv_arms.assign(self.headers.get(CONV_HEADER), body)
                    self._distil_arm, self._distil_rate = _a.arm, _a.rate
                    _hold = _a.arm == HOLDOUT
                except Exception:  # noqa: BLE001 — an unassigned request is served normally
                    log.debug("A/B conversation assignment failed", exc_info=True)

            # Tag any flywheel rows this request produces with the SAME digest shadow
            # records its verdict under, so a later retrain can join "this block was
            # folded" to "the decision changed". Same hash of the same bytes on both
            # sides, or the join silently yields nothing.
            if _flywheel_on:
                import hashlib as _hl

                from . import query_flywheel as _qfw

                _qfw.set_request_digest(_hl.sha256(raw).hexdigest()[:16])

            # Path-based dispatch: route to the right adapter per endpoint.
            # /v1/messages    → Anthropic adapter (compress_messages, below)
            # /v1/chat/completions → OpenAI Chat Completions adapter
            # /v1/responses   → OpenAI Responses API adapter (handled here first)
            # Gemini paths    → Gemini adapter (contents branch, below)
            _path = strip_query(self.path)

            self._distil_first_sight = False  # per request: keep-alive reuses `self`
            if _hold:
                # Control arm: the original bytes go upstream untouched (body is not
                # reassigned, so _serialize_if_changed returns `raw`), nothing is booked.
                extras = {"x-distil-mode": "verbatim", "x-distil-arm": "holdout"}
            else:
                # One compress-or-forward path for proxy and gateway (ADR 0023): adapter
                # dispatch by shape, Tier-1 digest, cache-delta, cold-point (ADR 0014),
                # expand-tool injection, output shaping, prefix replay (ADR 0011) — each
                # fail-open. `_count_messages` is looked up here, per request.
                _out = compress_or_forward(
                    body,
                    self.path,
                    count=_count_messages,
                    verbatim=_verb,
                    expand=_expand_here,
                    mode=_req_mode,
                    keep=_learn_keep,
                    session_delta=session_delta,
                    cold=_cold_on,
                    scope=_cold_scope,
                    held=_held,
                    shape_output=shape_output if _shape_ok else "off",
                    replay_scope=_credential_scope(_creds) if prefix_replay else None,
                    on_compressed=_on_compressed,
                )
                if _out is None:  # only an `admit` hook rejects, and none is passed
                    return
                body, store, extras = _out.body, _out.store, _out.extras
                before_tok, after_tok = _out.before_tok, _out.after_tok
                self._distil_first_sight = extras.get("x-distil-first-sight") == "1"
                self._distil_cold_key = _out.cold_key
                if savings is not None:
                    _pending_savings = _out.pending

            if _held and extras:
                extras["x-distil-drift-guard"] = "held"
            new_raw = _serialize_if_changed(raw, body)
            _span_model = body.get("model") or _model_from_path(self.path) or "unknown"

            # Context guard parameters (computed once; used across all relay paths below).
            # tokens_saved is the message-level compression delta; beta_header tells the
            # guard whether the client has a context-1m entitlement.
            _guard_tokens_saved = max(0, (before_tok or 0) - (after_tok or 0))
            _guard_beta = next(
                (v for k, v in headers.items() if k.lower() == "anthropic-beta"), None
            )

            # Decide shadow sampling BEFORE relaying so the marker header can be
            # sent on the streaming path too (headers go out before the body).
            shadow_sampled = (
                _shadow_sampler is not None and not _hold and _shadow_sampler.should_sample()
            )
            if _shadow_sampler is not None and _shadow_counters is not None:
                _shadow_counters.note_seen()
            if shadow_sampled and _shadow_counters is not None:
                _shadow_counters.note_sampled()
            if shadow_sampled:
                extras["x-distil-shadow"] = "sampled"
            # `distil audit` (distil/referee.py, ADR 0024): an opt-in, capped A/A'/B replay
            # of this request as ANOTHER compressor would shape it. One random draw here;
            # everything else runs in the background after the response is relayed.
            audit_sampled = _auditor is not None and not _hold and _auditor.should_sample()

            # Streaming: relay upstream bytes as they arrive so time-to-first-token is
            # preserved. Recoverable-digest requests used to fall back to the buffered
            # expand loop (losing TTFT); streamexpand now speculatively streams and
            # intercepts a distil_expand call mid-stream, splicing the re-query so the
            # agent keeps streaming AND the digest stays recoverable.
            # Bedrock streams by URL (/invoke-with-response-stream), not by a body flag.
            want_stream = (
                bool(body.get("stream")) or ":streamGenerateContent" in self.path or _eventstream
            )
            t_req = time.monotonic()  # upstream + relay latency (compression excluded)
            _intercept = _expand_should_intercept(_expand_here, store, body)
            # The splice only speaks Anthropic Messages SSE. It used to run for ANY
            # provider whose request carried a handle, and on an OpenAI or Gemini
            # stream every event fell through to the "unknown keepalive" arm: each
            # frame was re-labelled ``event: message`` and the turn was terminated
            # with a fabricated Anthropic ``message_stop`` the client could not parse.
            # Those providers take the buffered path below instead, which is
            # shape-correct, and get their answer back as synthesized SSE.
            _sse_shape: str | None = None
            _fwd_path = self.path
            # Expand bookkeeping, declared ahead of BOTH branches. The buffered loop and
            # the streaming splice resolve the same handles and must report them the same
            # way: without this the streaming path resolved expansions and reported none,
            # so `dissect`'s expand_resolved was structurally 0 on every streaming session.
            _expanded_handles: list[str] = []
            _expand_misses: list[str] = []

            def _on_signal(handle: str, original: str) -> None:
                from .expand import is_miss, record_signal

                record_signal(handle, original)  # content-free expand log
                if is_miss(original):
                    # F3: the handle could not be recovered. Counting it as an expansion
                    # would book a failure as a success and train the keep-model on the
                    # placeholder's signature.
                    _expand_misses.append(handle)
                    return
                _expanded_handles.append(handle)
                _coldpoint.note_expanded(
                    _cold_scope, handle
                )  # never evict what the model asked for
                if _learn_stats is not None:  # learn the expanded signature
                    from .learn import signature

                    _learn_stats.record_expand(signature(original))

            def _note_expands() -> None:
                """Fold what the loop resolved into ``extras``, which the receipt reads."""
                if _expanded_handles:
                    extras["x-distil-expanded"] = "1"
                if _expand_misses:
                    extras["x-distil-expand-miss"] = str(len(_expand_misses))

            if want_stream and _intercept and not is_messages_path(_path):
                # sse_from_response renders choices[0] only, so an n>1 request gives up
                # the expand instead (buffer_for_expand returns None): the model's
                # distil_expand call reaches the client as an unknown tool, which is
                # visible and recoverable, where silently dropping n-1 completions is not.
                # ponytail: index-tagged deltas per choice would restore expand here.
                _buf = buffer_for_expand(body, raw, self.path)
                if _buf is None:
                    _intercept = False
                else:
                    _sse_shape, body, new_raw, _fwd_path = _buf
                    want_stream = False  # buffer upstream; re-emit as SSE to the client
            if want_stream and _intercept:
                from .streamexpand import stream_with_expand

                def _send_stream(_b: dict[str, Any]) -> Any:
                    return open_stream(
                        _OPENER,
                        _upstream + self.path,
                        _serialize_if_changed(raw, _b),
                        headers,
                        _UPSTREAM_TIMEOUT,
                    )

                _usage_x: dict[str, int] = {}

                def _nudge_usage_x(u: dict[str, Any]) -> None:
                    from . import context_guard as _cg

                    _cg.nudge_usage(u, _guard_tokens_saved, _span_model, beta_header=_guard_beta)

                with request_span(_span_model, self.path) as _span:
                    status_x = stream_with_expand(
                        self,
                        _send_stream,
                        body,
                        store,
                        hop_by_hop=_HOP_BY_HOP,
                        extras=extras,
                        usage_sink=_usage_x,
                        on_signal=_on_signal,
                        model=_span_model if _span_model != "unknown" else None,
                        on_usage_nudge=_nudge_usage_x,
                    )
                    # After the splice, not before: the response headers were flushed the
                    # moment the first upstream frame arrived, which is before any expand
                    # could be resolved, so `x-distil-expanded` cannot reach the wire on
                    # this path. It still reaches the receipt below, which is what dissect
                    # reads. ponytail: a trailer would carry it on the wire; no client
                    # reads distil's headers, so nobody has needed one.
                    _note_expands()
                    set_result_attrs(
                        _span,
                        original_tokens=before_tok,
                        compressed_tokens=after_tok,
                        compression_ratio=(
                            after_tok / before_tok if before_tok and after_tok is not None else None
                        ),
                        compressed="x-distil-compressed" in extras,
                        shadow_sampled=shadow_sampled,
                    )
                if _learn_stats is not None:
                    _learn_stats.save()
                if savings is not None and _pending_savings is not None and 200 <= status_x < 300:
                    _bt, _at, _m = _pending_savings
                    savings.record(_bt, _at + requery_input_equiv(_usage_x, _m), model=_m)
                    savings.maybe_flush(every=flush_every)
                self._emit_detail(
                    extras=extras,
                    store=store,
                    body=body if isinstance(body, dict) else None,
                    model=_span_model,
                    stream=True,
                    client_stream=want_stream,
                    status=status_x,
                    booked=(
                        savings is not None
                        and _pending_savings is not None
                        and 200 <= status_x < 300
                    ),
                    duration_ms=int((time.monotonic() - t_req) * 1000),
                    usage=_usage_x,
                    # Streaming path: the body was relayed frame-by-frame and never
                    # buffered, so only the status is knowable here.
                    error_type=_upstream_error_type(status_x, b""),
                    expanded_handles=_expanded_handles,
                )
                if shadow_sampled:
                    self._spawn_shadow(raw, headers, new_raw)
                if audit_sampled:
                    self._spawn_audit(raw, headers, new_raw)
                return
            if want_stream:
                from .streamrelay import stream_upstream

                _usage_s: dict[str, int] = {}
                from . import context_guard as _cg_s

                _stream_guard = _cg_s.StreamGuard(
                    _guard_tokens_saved, _span_model, beta_header=_guard_beta
                )

                def _on_stream_error(code: int, rbody_err: bytes) -> None:
                    if code == 400:
                        _cg_s.learn_from_error(_span_model, rbody_err, beta_header=_guard_beta)

                with request_span(_span_model, self.path) as _span:
                    status_s, _rbody_opt = stream_upstream(
                        self,
                        _upstream + self.path,
                        new_raw,
                        headers,
                        timeout=_UPSTREAM_TIMEOUT,
                        hop_by_hop=_HOP_BY_HOP,
                        extras=extras,
                        # Binary eventstream: kept (usage is read from decoded frames
                        # below) and never fed to the SSE guard or the text usage scan.
                        want_body=_eventstream,
                        usage_sink=None if _eventstream else _usage_s,
                        chunk_transform=None if _eventstream else _stream_guard,
                        on_upstream_error=_on_stream_error,
                    )
                    if _eventstream and _rbody_opt:
                        from .streamrelay import eventstream_payloads, scan_usage

                        try:
                            _usage_s = scan_usage(eventstream_payloads(_rbody_opt))
                        except Exception:  # noqa: BLE001 — usage capture is bookkeeping only
                            log.debug("eventstream usage scan failed", exc_info=True)
                    set_result_attrs(
                        _span,
                        original_tokens=before_tok,
                        compressed_tokens=after_tok,
                        compression_ratio=(
                            after_tok / before_tok if before_tok and after_tok is not None else None
                        ),
                        compressed="x-distil-compressed" in extras,
                        shadow_sampled=shadow_sampled,
                    )
                if _learn_stats is not None:
                    _learn_stats.save()
                # Book savings only after a fully-relayed 2xx (P0-1).
                if savings is not None and _pending_savings is not None and 200 <= status_s < 300:
                    _bt, _at, _m = _pending_savings
                    savings.record(_bt, _at, model=_m)
                    savings.maybe_flush(every=flush_every)
                self._emit_detail(
                    extras=extras,
                    store=store,
                    body=body if isinstance(body, dict) else None,
                    model=_span_model,
                    stream=True,
                    client_stream=want_stream,
                    status=status_s,
                    booked=(
                        savings is not None
                        and _pending_savings is not None
                        and 200 <= status_s < 300
                    ),
                    duration_ms=int((time.monotonic() - t_req) * 1000),
                    usage=_usage_s,
                    error_type=_upstream_error_type(status_s, b""),
                )
                if shadow_sampled:
                    self._spawn_shadow(raw, headers, new_raw)
                if audit_sampled:
                    self._spawn_audit(raw, headers, new_raw)
                return

            with request_span(_span_model, self.path) as _span:
                status, rhdrs, rbody = self._post_upstream(_fwd_path, new_raw, headers)
                set_result_attrs(
                    _span,
                    original_tokens=before_tok,
                    compressed_tokens=after_tok,
                    compression_ratio=(
                        after_tok / before_tok if before_tok and after_tok is not None else None
                    ),
                    compressed="x-distil-compressed" in extras,
                    shadow_sampled=shadow_sampled,
                )

            # Billed usage of EVERY upstream call this client request costs: the first
            # response now, each expand re-query in `_post` below. Scanning only the
            # final body (as this did until 1.54) recorded the last call and dropped the
            # first one and every intermediate re-query, so a request that expanded
            # looked cheaper than it was — biasing every savings figure toward distil.
            from .streamrelay import add_usage, eventstream_payloads, scan_usage

            _usage_b: dict[str, int] = {}
            try:
                _usage_b = scan_usage(
                    eventstream_payloads(rbody)
                    if _eventstream
                    else rbody[:16384] + b"\n" + rbody[-16384:]
                )
            except Exception:  # noqa: BLE001 — usage capture is bookkeeping only
                pass

            # Transparent expand loop: resolve any distil_expand tool calls against
            # the local store and re-query, invisibly, before returning to the agent.
            # Dispatches to the Gemini loop (contents/functionCall shape) or the
            # Anthropic/OpenAI loop (messages/tool_use shape) based on body type.
            if _expand_should_intercept(_expand_here, store, body):
                try:
                    resp_json = json.loads(rbody)
                except (ValueError, TypeError):
                    resp_json = None
                if isinstance(resp_json, dict):

                    def _post(b: dict[str, Any]) -> dict[str, Any]:
                        _s, _h, rb = self._post_upstream(_fwd_path, json.dumps(b).encode(), headers)
                        _usage_b["requeries"] = _usage_b.get("requeries", 0) + 1
                        try:
                            _u = scan_usage(rb[:16384] + b"\n" + rb[-16384:])
                            add_usage(_usage_b, _u)
                            add_usage(_usage_b, _u, prefix="requery_")
                        except Exception:  # noqa: BLE001 — usage capture is bookkeeping only
                            pass
                        return json.loads(rb)

                    final = run_expand(body, resp_json, store, _post, self.path, _on_signal)
                    if final is not resp_json:
                        rbody = json.dumps(final).encode()
                        _note_expands()
            if _learn_stats is not None:  # persist the learned policy (atomic)
                _learn_stats.save()

            # Shadow-mode: on a sampled request, re-run the decision UNCOMPRESSED in
            # the background and record whether it matched — a live decision-change
            # signal on real traffic. Never blocks the client's response.
            if shadow_sampled:
                self._spawn_shadow(raw, headers, new_raw)
            if audit_sampled:
                self._spawn_audit(raw, headers, new_raw)
            # Per-request detail written synchronously before the relay: this guarantees
            # a record for every request (deterministic, none lost on abrupt shutdown) —
            # the property dissect relies on. The write is a bounded ~5-15ms of local disk
            # I/O and is fail-open. (A future async-write could shave that latency without
            # losing the guarantee; deliberately not doing it under a synchronous contract.)
            self._emit_detail(
                extras=extras,
                store=store,
                body=body if isinstance(body, dict) else None,
                model=_span_model,
                stream=False,
                client_stream=want_stream or _sse_shape is not None,
                status=status,
                booked=(
                    savings is not None and _pending_savings is not None and 200 <= status < 300
                ),
                duration_ms=int((time.monotonic() - t_req) * 1000),
                usage=_usage_b,
                error_type=_upstream_error_type(status, rbody),
                expanded_handles=_expanded_handles,
            )
            # Book savings only after a confirmed 2xx (P0-1): failed or SDK-retried
            # upstream calls must not be counted as savings.
            if savings is not None and _pending_savings is not None and 200 <= status < 300:
                _bt, _at, _m = _pending_savings
                savings.record(_bt, _at + requery_input_equiv(_usage_b, _m), model=_m)
                savings.maybe_flush(every=flush_every)
            # Context guard: learn from "prompt is too long" errors; nudge usage
            # on 2xx so the client compacts before hitting the wall. Both are
            # fail-open — a parsing error leaves rbody/rhdrs unmodified.
            if status == 400:
                from . import context_guard as _cg_b

                _cg_b.learn_from_error(_span_model, rbody, beta_header=_guard_beta)
            if _sse_shape is not None and 200 <= status < 300:
                # The client asked for a stream and we buffered to run the expand
                # loop; hand the finished answer back in the wire format it expects.
                # Nudge usage in the JSON body BEFORE sse_body converts it to SSE
                # so the synthetic SSE stream carries the inflated values.
                from . import context_guard as _cg_b

                rbody = _cg_b.nudge_body(
                    rbody, _guard_tokens_saved, _span_model, beta_header=_guard_beta
                )
                _sse = sse_body(_sse_shape, rhdrs, rbody)
                if _sse is not None:
                    rhdrs, rbody = _sse
            elif 200 <= status < 300:
                from . import context_guard as _cg_b

                rbody = _cg_b.nudge_body(
                    rbody, _guard_tokens_saved, _span_model, beta_header=_guard_beta
                )
            self._relay(status, rhdrs, rbody, extras=extras)

        def _emit_detail(
            self,
            *,
            extras: dict[str, str],
            store: Any,
            body: dict[str, Any] | None,
            model: str,
            stream: bool,
            client_stream: bool,
            status: int,
            booked: bool,
            duration_ms: int | None = None,
            usage: dict[str, int] | None = None,
            expanded_handles: list[str] | None = None,
            error_type: str | None = None,
        ) -> None:
            """Append one content-free per-request record to the wrap session's
            ``sessions/<sid>.requests.jsonl`` (read by ``distil dissect``).
            Records token accounting, per-block digest signatures (handle + kind
            + size only — never content), and shadow/expand flags. Best-effort:
            any failure is a debug log — bookkeeping must never break a request."""
            # Per-request receipt — the exportable, hash-chained artifact. Emitted for
            # every 2xx the proxy serves: not only inside a `wrap` session, and not only
            # when a savings ledger happens to be attached (`booked`). A compliance
            # record that disappears depending on how you launched the proxy, or on
            # whether accounting is on, is not a compliance record. Own try/except so it
            # cannot be skipped by — or skip — the diagnostic record below.
            if 200 <= int(status or 0) < 300:
                try:
                    import hashlib as _hashlib

                    from . import receipts as _receipts

                    _ts = time.time()
                    _handles = sorted(getattr(store, "handles", None) or ())
                    # "restorable" is measured, not assumed: every handle this request
                    # issued must resolve right now, or the receipt says it did not.
                    _restorable = True
                    for _h in _handles:
                        try:
                            if store.expand(_h) is None:
                                _restorable = False
                                break
                        except Exception:  # noqa: BLE001 — unresolvable counts as not restorable
                            _restorable = False
                            break
                    _mode = extras.get("x-distil-mode", "verbatim")
                    _saved = int(extras.get("x-distil-tokens-saved", 0) or 0)
                    _orig = int(extras.get("x-distil-compressible-tokens", 0) or 0)
                    _receipts.append(
                        _receipts.Receipt(
                            ts=_ts,
                            request_id=_hashlib.sha256(
                                f"{_ts}:{model}:{_saved}:{','.join(_handles)}".encode()
                            ).hexdigest()[:16],
                            session=str(os.environ.get("DISTIL_SESSION") or ""),
                            model=str(model or "unknown"),
                            mode=_mode,
                            tokens_original=_orig,
                            tokens_compressed=max(0, _orig - _saved),
                            # Tier-0 (verbatim/lossless) round-trips byte-exact. digest is
                            # recoverable-on-demand via a handle — a weaker claim, so it is
                            # not reported as reversible.
                            # lossless-only is Tier-0 too (the flag and the drift hold
                            # both force it) — unless --expand let a digest run, which
                            # issued handles; any handle means recoverable, not reversible.
                            reversible=_mode in ("verbatim", "lossless", "lossless-only")
                            and not _handles,
                            handles=list(_handles),
                            restorable=_restorable,
                            certificate=str(extras.get("x-distil-certificate", "")),
                        )
                    )
                except Exception:  # noqa: BLE001 — a receipt must never break a request
                    log.debug("receipt emit failed", exc_info=True)

            try:
                from . import ledger

                if ledger.session_requests_path() is None:
                    return  # not a wrap session; nothing to attribute the request to
                from .learn import signature

                blocks: list[dict[str, Any]] = []
                for h in sorted(getattr(store, "handles", None) or ()):
                    try:
                        text = store.expand(h)
                        blocks.append(
                            {"h": h, "sig": signature(text), "tokens": _tokenizer.count(text)}
                        )
                    except Exception:  # noqa: BLE001 — one bad handle must not drop the record
                        continue
                system_tok = tools_tok = tools_deferred = 0
                tool_costs: list[dict[str, Any]] = []
                if isinstance(body, dict):
                    # The system prompt, under whichever key the provider uses for it:
                    # Responses ``instructions``, Gemini ``systemInstruction``. Without
                    # them the calibrator compared a smaller estimate to the same bill.
                    sys_val = (
                        body.get("system")
                        or body.get("instructions")
                        or body.get("systemInstruction")
                    )
                    if sys_val:
                        system_tok = _tokenizer.count(
                            sys_val if isinstance(sys_val, str) else json.dumps(sys_val)
                        )
                    for tool in body.get("tools") or []:
                        try:
                            if isinstance(tool, dict) and tool.get("defer_loading") is True:
                                # Tool search: the API keeps a deferred definition OUT of
                                # the prompt until the model asks for it, so it is not
                                # billed and must not count as overhead (or feed the
                                # calibrator an estimate the bill never saw).
                                tools_deferred += 1
                                continue
                            n = _tokenizer.count(json.dumps(tool))
                            tools_tok += n
                            name = None
                            if isinstance(tool, dict):
                                # Anthropic/Responses ``name``, Chat ``function.name``,
                                # Gemini ``functionDeclarations[].name``.
                                fn = tool.get("function")
                                decls = tool.get("functionDeclarations")
                                name = (
                                    tool.get("name")
                                    or (fn.get("name") if isinstance(fn, dict) else None)
                                    or (
                                        ",".join(
                                            str(d.get("name")) for d in decls if isinstance(d, dict)
                                        )
                                        if isinstance(decls, list)
                                        else None
                                    )
                                )
                            tool_costs.append({"name": str(name or "?"), "tokens": n})
                        except Exception:  # noqa: BLE001 — one odd tool must not drop the rest
                            continue
                    tool_costs.sort(key=lambda t: -t["tokens"])
                try:
                    _mcp = _mcp_record(body, {t["name"]: t["tokens"] for t in tool_costs})
                except Exception:  # noqa: BLE001 — a diagnostic must not drop the record
                    _mcp = {}
                overhead = system_tok + tools_tok
                # Full billed input = uncached + cached prefix. Prompt caching bills the cached
                # prefix under cache_read/cache_creation, NOT input_tokens — so the true input
                # the heuristic estimates is the sum. Comparing est to input_tokens alone (as the
                # old dissect.calibration did) is apples-to-oranges on cached traffic.
                _u = usage or {}
                _cache = int(_u.get("cache_read_input_tokens", 0) or 0) + int(
                    _u.get("cache_creation_input_tokens", 0) or 0
                )
                _billed_full = int(_u.get("input_tokens") or 0) + _cache
                if _u.get("prefix_mismatches"):
                    log.warning(
                        "provider reports %s thinking block(s) produced over a different"
                        " prefix than this request carried — an earlier message, system or"
                        " tools changed in flight (distil doctor)",
                        _u["prefix_mismatches"],
                    )
                # Learned cache TTL (ttl_estimator): was the prefix still cached after the idle
                # gap this request arrived on? Anthropic reports cache_read_input_tokens, OpenAI
                # prompt_tokens_details.cached_tokens. Fail-open; once per request.
                _ck_obs = getattr(self, "_distil_cold_key", None)
                if _ck_obs is not None:
                    try:
                        _det = _u.get("prompt_tokens_details")
                        _read = int(
                            _u.get("cache_read_input_tokens")
                            or (_det.get("cached_tokens") if isinstance(_det, dict) else 0)
                            or 0
                        )
                        _coldpoint.observe_usage(_ck_obs, _read)
                    except (TypeError, ValueError):
                        pass
                # A+C: feed the (heuristic estimate, full billed) pairing into the token calibrator
                # so reported counts converge to the real tokenizer. Content-free, fail-open.
                # The estimate describes the FIRST call's prompt; expand re-queries (summed
                # into `usage` since 1.54) re-send a longer one and must not skew the factor.
                _first_billed = _billed_full - sum(
                    int(_u.get("requery_" + k, 0) or 0)
                    for k in (
                        "input_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                )
                # A thread's usage bills the whole stored conversation; the estimate only
                # covers the new messages in this body. Not a tokenizer signal.
                _threaded = isinstance(body, dict) and isinstance(body.get("thread"), dict)
                if _first_billed > 0 and not _threaded:
                    _est = overhead + max(
                        0,
                        int(extras.get("x-distil-compressible-tokens", 0) or 0)
                        - int(extras.get("x-distil-tokens-saved", 0) or 0),
                    )
                    from . import calibration

                    calibration.record(str(model or "unknown"), _est, _first_billed)
                _prefix_hash, _prefix_bytes = "", 0
                if isinstance(body, dict):
                    try:
                        from . import prefix as _prefix

                        _stable = {k: body[k] for k in _prefix.STABLE_KEYS if k in body}
                        _rep = _prefix.analyse(None, _stable)
                        _prefix_hash, _prefix_bytes = _rep.stable_hash, _rep.stable_bytes
                    except Exception:  # noqa: BLE001 — a diagnostic must not drop the record
                        pass
                from .abtest.outcomes import client_tag, is_user_turn

                rec = {
                    "ts": time.time(),
                    "model": model,
                    # Task-level A/B (distil.abtest), content-free: the session's arm
                    # ("" when not randomised), the client as name/major.minor from the
                    # User-Agent, and whether this request opens a user turn (roles and
                    # block types only) — which is what delimits a task.
                    "arm": getattr(self, "_distil_arm", arm),
                    # Keyed hash of the client conversation (managed installs only).
                    "conv": getattr(self, "_distil_conv", "") or None,
                    "arm_rate": getattr(self, "_distil_rate", None),
                    "client": client_tag((getattr(self, "headers", None) or {}).get("User-Agent")),
                    "user_turn": is_user_turn(body),
                    "stream": stream,
                    "client_stream": client_stream,
                    "status": status,
                    # WHY a request failed, not merely that it did. 5,397 of 18,455
                    # recorded requests were non-2xx with the reason discarded, so the
                    # single most common question about a distil session — "what went
                    # wrong?" — had no answer in distil's own logs. The provider's
                    # error `type` is a short enum (invalid_request_error,
                    # rate_limit_error, overloaded_error, …); the human message is NOT
                    # stored, since it can quote request content.
                    "error_type": error_type,
                    "booked": booked,
                    "duration_ms": duration_ms,
                    "usage_input_tokens": (usage or {}).get("input_tokens"),
                    "usage_output_tokens": (usage or {}).get("output_tokens"),
                    "usage_cache_tokens": _cache or None,
                    # usage_* above are the SUM over every upstream call this request cost
                    # (since 1.54). `upstream_calls` says how many; `expand_requery_usage`
                    # is the re-queries' share, which the savings ledger nets out. Absent
                    # on rows written before the fix: those recorded the first (streaming)
                    # or last (buffered) call only.
                    "upstream_calls": 1 + int(_u.get("requeries", 0) or 0),
                    # Thinking blocks the API reported as produced over a different prefix
                    # than the one this request carried (only reported when the client
                    # sends the thinking-binding-controls beta). Anything above zero means
                    # an earlier byte changed in flight: distil's or the client's.
                    "prefix_mismatches": _u.get("prefix_mismatches") or None,
                    "expand_requery_usage": {
                        k[len("requery_") :]: int(v)
                        for k, v in _u.items()
                        if k.startswith("requery_")
                    }
                    or None,
                    # Split, because the sum cannot tell a working cache from a thrashing
                    # one: a write is a 25% surcharge, a read a ~90% discount, and a prefix
                    # that drifts every turn writes forever and never reads — which looks
                    # identical to a healthy cache once the two are added together.
                    #
                    # A genuine zero (the provider returned the field, valued at 0) and
                    # "the provider never returned this field at all" are opposite
                    # diagnoses — the first is a measured cache miss, the second is no
                    # measurement — so `None` is reserved for the field's real absence
                    # from the provider's usage object, never used to mean "was zero".
                    "usage_cache_read": (
                        int(_u["cache_read_input_tokens"] or 0)
                        if "cache_read_input_tokens" in _u
                        else None
                    ),
                    "usage_cache_create": (
                        int(_u["cache_creation_input_tokens"] or 0)
                        if "cache_creation_input_tokens" in _u
                        else None
                    ),
                    # The same write split by TTL: 1h bills at 2x input, 5m at 1.25x.
                    # None (not 0) when the provider did not report the split.
                    "usage_cache_create_1h": _cache_ttl(_u, "ephemeral_1h_input_tokens"),
                    "usage_cache_create_5m": _cache_ttl(_u, "ephemeral_5m_input_tokens"),
                    # Content-free fingerprint of the stable prefix we actually sent. Lets
                    # `distil cache` say WHERE a prefix broke between two turns instead of
                    # only that the provider re-billed it.
                    "prefix_hash": _prefix_hash,
                    "prefix_bytes": _prefix_bytes,
                    "expanded_handles": expanded_handles or [],
                    "mode": extras.get("x-distil-mode", "verbatim"),
                    "compressible_tokens": int(extras.get("x-distil-compressible-tokens", 0) or 0),
                    "tokens_saved": int(extras.get("x-distil-tokens-saved", 0) or 0),
                    "overhead_tokens": overhead,
                    "system_tokens": system_tok,
                    "tools_tokens": tools_tok,
                    "tools": tool_costs[:24],  # names + token counts only; content-free
                    "tools_deferred": tools_deferred,
                    **_mcp,
                    "delta_refs": int(extras.get("x-distil-cache-refs", 0) or 0),
                    "delta_tokens_saved": int(extras.get("x-distil-cache-tokens-saved", 0) or 0),
                    "prefix_msgs": int(extras.get("x-distil-cache-prefix-msgs", 0) or 0),
                    # Prefix replay (ADR 0011), content-free. `hits` without `restored`
                    # is the healthy case — nothing needed repairing. `restored` is the
                    # only one that moved money, so it is not folded into the other two.
                    # ABSENT rather than zero when replay did not run: `distil dissect`
                    # reads the absence as "did not run", and zeros would report a
                    # switched-off feature as one that ran and found nothing to hold.
                    **_replay_record(extras),
                    # Cold-point recompression (ADR 0014): this turn's decision and the
                    # lineage's evicted-id count. Absent when it did not run, for the same
                    # reason as replay's counters.
                    **(
                        {
                            "cold": extras["x-distil-cold"],
                            "cold_evicted": int(extras.get("x-distil-cold-evicted") or 0),
                        }
                        if "x-distil-cold" in extras
                        else {}
                    ),
                    # Provider-reported quota state (counters/timestamps only). Billed
                    # tokens say what was sent; this says what it cost the plan's budget.
                    "ratelimit": getattr(self, "_distil_ratelimit", None),
                    # Why this request compressed as much (or as little) as it did:
                    # tokens bucketed by the gate that claimed each block. Without it,
                    # a low saving is only explicable by inference from outside — and
                    # inference cannot tell "mostly assistant prose" (working as designed)
                    # from "the digester declined" (a defect) from "mostly recent"
                    # (transient). Content-free; see adapters.anthropic.take_census.
                    "census": _adapter_census(),
                    # Extra steps: repeated calls in the newest round, and how many re-fetched
                    # a digest (compression likely caused them). Counts only; absent = none.
                    "loops": _take_loops(),
                    # Does the exact-quote guarantee actually hold? For every
                    # literal-match edit in the history, whether its `old_string` still
                    # occurs in the payload we forwarded. Two counts, no text. Absent
                    # when the request carried no such edit. This is the measurement
                    # that would have caught the shell-read gap the moment it shipped.
                    "quotes": _adapter_quote_hazard(),
                    "shadow_sampled": extras.get("x-distil-shadow") == "sampled",
                    "expanded": extras.get("x-distil-expanded") == "1",
                    "expand_misses": int(extras.get("x-distil-expand-miss") or 0),
                    "output_shaping": extras.get("x-distil-output-shaping", ""),
                    "blocks": blocks,
                }
                ledger.append_session_request(rec)

            except Exception:  # noqa: BLE001 — bookkeeping must never break a request
                log.debug("request-detail record failed", exc_info=True)

        def _spawn_shadow(
            self,
            orig_raw: bytes,
            headers: dict[str, str],
            compressed_raw: bytes,
        ) -> None:
            """Re-run a sampled request in the background and record whether the
            agent's decision matched. Never blocks the client's response.

            v5 is PAIRED: the SAME request is replayed as A and A' on the ORIGINAL
            body and B on the compressed one, in randomized order, and the row carries
            the per-request statistic ``1{A==B} - 1{A==A'}`` — the paper's paired
            difference rather than a ratio between two disjoint request sets. Three v4
            defects close here:

              * the A/A arm replayed the COMPRESSED body twice, so the "self-agreement
                baseline" was really a B/B arm — under digest mode it measured noise on
                the wrong distribution;
              * a request whose compression left the body byte-identical was still
                labelled A/B by the 1/3 coin (32 of 44 "A/B" rows on the maintainer's
                lossless-only traffic). Those are A/A samples wearing an A/B label, and
                they made the headline mostly self-noise. Now reclassified at spawn
                time, which also costs one replay instead of three;
              * a fixed call order put the warm-prefix-cache read on the same arm every
                time; the order is now shuffled.

            Cost: 1.5x the v4 replay budget, and only on samples where compression
            actually changed the body. ``DISTIL_SHADOW_PAIRED=0`` restores the cheaper
            two-replay design (with the A/A arm fixed) for anyone who wants it.
            """
            import hashlib
            import os as _os
            import random as _random

            paired = _os.environ.get("DISTIL_SHADOW_PAIRED", "1") != "0"
            # Captured now, on the request thread: a keep-alive connection's next request
            # re-sets it before the replay thread finishes.
            _conv = getattr(self, "_distil_conv", "") or ""
            # First-sight rows are their own mode (ADR 0028 addendum 3): the newest result
            # goes out digested even where the recency window used to protect it.
            _first_sight = bool(getattr(self, "_distil_first_sight", False))
            # ponytail: the unpaired fallback keeps v4's 1/3 split; the paired path
            # ignores it entirely, since every sample now feeds both arms.
            is_aa = _random.random() < 1 / 3

            def _shadow_compare() -> None:
                _attempted = False
                _failed = False
                _fail_reason = ""
                _skipped = False
                _written = False
                try:
                    from .shadow import decision_signature_from_body, deterministic_body
                    from .streamrelay import scan_usage

                    # Every arm is re-issued — the live served response was produced at
                    # the agent's hot temperature and is not comparable. A non-JSON body
                    # can't be replayed at all; skip it rather than compare noise.
                    rb_a = deterministic_body(orig_raw)
                    rb_b = deterministic_body(compressed_raw)
                    if rb_a is None or rb_b is None:
                        return  # not replayable; flush pending seen/sampled via finally
                    identical = rb_a.body == rb_b.body
                    if identical or (not paired and is_aa):
                        arms = [("a", rb_a.body), ("aa", rb_a.body)]
                    elif paired:
                        arms = [("a", rb_a.body), ("aa", rb_a.body), ("b", rb_b.body)]
                    else:
                        arms = [("a", rb_a.body), ("b", rb_b.body)]
                    _random.shuffle(arms)
                    _attempted = True
                    sigs: dict[str, str] = {}
                    usage: dict[str, dict[str, int]] = {}
                    try:
                        for _name, _body in arms:
                            _st, _h, _rbody = self._post_upstream(self.path, _body, headers)
                            if not (200 <= _st < 300):
                                _failed = True
                                _fail_reason = str(_st)
                            # decision_signature_from_body handles both JSON and streamed
                            # (SSE / chunk-array) bodies, so this works for Claude Code /
                            # Codex / Gemini sessions, which stream their responses.
                            sigs[_name] = decision_signature_from_body(_rbody)
                            usage[_name] = scan_usage(_rbody[:16384] + b"\n" + _rbody[-16384:])
                    finally:
                        # The replays are billed to the user's key: book them as spend
                        # distil caused, whatever the verdict turns out to be.
                        _book_overhead("shadow", rb_a.model, list(usage.values()), _conv)
                    # "none" means no decision could be extracted (transient upstream
                    # error or empty/unparseable body). Recording it as agreement or
                    # change would inflate the decision-equivalence rate on noise.
                    if "none" in sigs.values():
                        # Only count a skip when the replay SUCCEEDED but carried no
                        # extractable decision. An upstream failure already set _failed,
                        # and its empty error body then yields "none" — counting both
                        # made one event appear as two independent problems. Measured:
                        # replay_failed 594 vs sig_none 592, identical in every version,
                        # which is what a double-count looks like rather than two causes.
                        _skipped = not _failed
                        return
                    if "aa" in sigs and "b" in sigs:
                        kind = "paired"
                        equivalent = sigs["a"] == sigs["b"]
                        aa_equal: bool | None = sigs["a"] == sigs["aa"]
                    elif "b" in sigs:
                        kind, equivalent, aa_equal = "ab", sigs["a"] == sigs["b"], None
                    else:
                        kind, equivalent, aa_equal = "aa", sigs["a"] == sigs["aa"], None
                    # Evidence for diagnosing divergences and for auditing what each row
                    # actually compared. Every value is a hash, a count or a flag —
                    # content-free, same posture as the savings ledger.
                    _mode = _request_mode()[1]
                    if _first_sight and _mode == "digest":
                        _mode = "digest-first-sight"
                    ev: dict[str, Any] = {
                        "digest": hashlib.sha256(orig_raw).hexdigest()[:16],
                        "mode": _mode,
                        # Every lever that shaped the B arm. `compressed_raw` already
                        # carries the shaping directive, so a gate deciding whether to
                        # shape must read only shape=off rows (see output.resolve_shape_output).
                        # A drift-guard hold serves no shaping, so its rows are shape=off.
                        "levers": {
                            "compression": _mode,
                            "shape": "off"
                            if _request_mode()[0] or _thinking_lineage(compressed_raw)
                            else shape_output,
                        },
                        # lossless-only and digest measure different things; the reports
                        # break them out rather than averaging two experiments.
                        "bytes_saved": len(rb_a.body) - len(rb_b.body),
                        "identical": identical,
                        # Whether this replay actually got temperature 0. On Claude Code
                        # traffic it usually does NOT (thinking on, no temperature field),
                        # so the reports say what share ran hot instead of implying a
                        # determinism the replay never had.
                        "pinned_temperature": (rb_a.pinned_temperature and rb_b.pinned_temperature),
                        "model": rb_a.model,
                        "sig_a": sigs["a"],
                    }
                    if "aa" in sigs:
                        ev["sig_aa"] = sigs["aa"]
                    if aa_equal is not None:
                        ev["aa_equal"] = aa_equal
                    if "b" in sigs:
                        ev["sig_b"] = sigs["b"]
                        # Output-token accounting: the replays already returned both
                        # responses, so the provider's own usage is free here. A
                        # compressor that shortens the prompt but lengthens the answer
                        # can cost MORE than it saves (output is priced ~5x input) —
                        # without this the ledger could never see that.
                        ev.update(
                            {
                                "in_a": int(usage["a"].get("input_tokens", 0)),
                                "in_b": int(usage["b"].get("input_tokens", 0)),
                                "out_a": int(usage["a"].get("output_tokens", 0)),
                                "out_b": int(usage["b"].get("output_tokens", 0)),
                            }
                        )
                    if _shadow_ledger is not None:
                        _shadow_ledger.record(equivalent, kind=kind, evidence=ev)
                        _written = True
                    # Feed the drift guard the same paired difference the ledger just
                    # booked. Here, in the shadow thread — never on the request path.
                    if kind == "paired" and aa_equal is not None:
                        _drift_guard.observe(int(equivalent) - int(aa_equal), ev["mode"])
                except Exception:  # noqa: BLE001 — shadow must never affect the request
                    log.debug("shadow compare failed", exc_info=True)
                    if _attempted and not _written:
                        _failed, _fail_reason = True, "exception"
                finally:
                    if _shadow_counters is not None:
                        _shadow_counters.flush_with(
                            replay_attempted=_attempted,
                            replay_failed=_failed,
                            fail_reason=_fail_reason,
                            sig_none_skipped=_skipped,
                            recorded=_written,
                        )

            # Track the thread so teardown can drain it: a daemon thread is
            # killed on process exit, which loses the sample on a quick run
            # (e.g. `claude -p`) or right after the last turn. Prune finished
            # ones first so the list stays bounded on long sessions.
            # The compressed arm re-sends this lineage's prefix, which refreshes the
            # provider's cache after the request itself has finished — so the lineage
            # stays in flight (never cold, ADR 0014) until the replay is done.
            _ck = getattr(self, "_distil_cold_key", None)

            def _shadow_run() -> None:
                try:
                    _shadow_compare()
                finally:
                    if _ck is not None:
                        _coldpoint.end(_ck)

            if _ck is not None:
                _coldpoint.begin(_ck)
            _t = threading.Thread(target=_shadow_run, daemon=True)
            with _shadow_threads_lock:
                # Prune finished threads and append under one lock — concurrent
                # sampled requests otherwise race here and drop a thread, which
                # _drain_shadow would then miss on shutdown.
                _shadow_threads[:] = [t for t in _shadow_threads if t.is_alive()]
                _shadow_threads.append(_t)
            _t.start()

        def _spawn_audit(self, orig_raw: bytes, headers: dict[str, str], served: bytes) -> None:
            """Run one ``distil audit`` sample in the background, tracked with the shadow
            threads so shutdown drains it. Never blocks the client's response."""
            if _auditor is None:
                return
            _t = _auditor.thread(
                self.path,
                orig_raw,
                served,
                headers,
                self._post_upstream,
                _book_overhead,
                getattr(self, "_distil_conv", "") or "",
            )
            with _shadow_threads_lock:
                _shadow_threads[:] = [t for t in _shadow_threads if t.is_alive()]
                _shadow_threads.append(_t)
            _t.start()

        # ----------------------------------------------------------------
        # Transparent passthrough (unchanged body, any verb)
        # ----------------------------------------------------------------

        def _passthrough(self) -> None:
            if safe_forward_path(self.path) is None:
                self._reject(400, "invalid request path")
                return
            raw = self._read_body()
            if raw is None:
                return  # _read_body already sent the error response
            from .streamrelay import stream_upstream

            stream_upstream(
                self,
                _upstream + self.path,
                raw or None,
                self._client_headers(),
                method=self.command,
                timeout=_UPSTREAM_TIMEOUT,
                hop_by_hop=_HOP_BY_HOP,
            )

    _DistilHandler.shadow_threads = _shadow_threads  # type: ignore[attr-defined]  # drained on shutdown
    _DistilHandler.shadow_lock = _shadow_threads_lock  # type: ignore[attr-defined]
    return _DistilHandler


def _signal_breadcrumb(name: str) -> None:
    """Append a wrap-level signal record to the session's ``.exit`` file.

    A process-group kill (terminal tab close = SIGHUP, plain ``kill`` = SIGTERM)
    takes the wrap down WITH the child, so the child-exit breadcrumb never gets
    written — this line is the only post-mortem trace of what happened."""
    try:
        from .ledger import session_marker_path

        mp = session_marker_path()
        if mp is not None and mp.parent.is_dir():
            with open(mp.with_name(mp.name + ".exit"), "a", encoding="utf-8") as f:
                f.write(f"wrap received {name} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    except OSError:
        pass


def _start_heartbeat_timer(interval: float = 60.0) -> threading.Event:
    """While the proxy serves, tick the near-real-time community heartbeat so a
    long-lived interactive session pulses too (not only at exit). The heartbeat
    is internally throttled (≤1/5min) and sends only when tokens grew, so this
    loop is a cheap no-op most of the time. Daemon thread; stops on the event.
    Fail-open: a heartbeat problem must never touch the serving path."""
    stop = threading.Event()

    def _loop() -> None:
        while not stop.wait(interval):
            try:
                from . import census as _census

                _census.maybe_heartbeat()
            except Exception:  # noqa: BLE001 — heartbeat is best-effort
                pass

    threading.Thread(target=_loop, daemon=True, name="distil-heartbeat").start()
    return stop


def _install_sigterm_flush(proc_holder: list | None = None) -> None:
    """Turn SIGTERM/SIGHUP into KeyboardInterrupt so the caller's ``finally``
    block (savings flush, shadow drain) runs on a plain ``kill`` or a closed
    terminal tab instead of dropping up to a flush-window of recorded savings.
    Writes a signal breadcrumb first (the group kill may not leave time for
    more), then forwards to a wrapped child if one is registered."""
    import signal

    def _on_term(signum: int, frame: object) -> None:  # noqa: ARG001
        try:
            _signal_breadcrumb(signal.Signals(signum).name)
        except Exception:  # noqa: BLE001 — dying; breadcrumb is best-effort
            pass
        if proc_holder:
            try:
                proc_holder[0].terminate()
            except Exception:  # noqa: BLE001 — best-effort child shutdown
                pass
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is None:
            continue  # Windows has no SIGHUP
        try:
            signal.signal(sig, _on_term)
        except ValueError:
            pass  # not the main thread (embedded use) — finally-blocks still cover Ctrl+C


def _drain_shadow(handler: type, budget: float = 6.0) -> None:
    """Let in-flight shadow comparisons finish recording before the proxy exits.

    Shadow runs each sampled decision uncompressed in a background thread; without
    draining, a quick run (or the last turn before shutdown) loses the sample.
    Bounded by ``budget`` seconds total so a hung upstream can't block teardown."""
    import time

    lock = getattr(handler, "shadow_lock", None)
    src = getattr(handler, "shadow_threads", []) or []
    if lock is not None:
        with lock:  # consistent snapshot vs a concurrent spawn prune+append
            threads = [t for t in src if t.is_alive()]
    else:
        threads = [t for t in src if t.is_alive()]
    if not threads:
        return
    deadline = time.monotonic() + budget
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))


# ---------------------------------------------------------------------------
# Blocking server entrypoint
# ---------------------------------------------------------------------------


def serve(
    host: str = "127.0.0.1",
    port: int = 8788,
    upstream: str = "https://api.anthropic.com",
    *,
    lossless_only: bool = False,
    verbatim: bool = False,
    shape_output: str = "auto",
    record: bool = True,
    pricing_model: str = DEFAULT_MODEL,
    expand: bool = False,
    shadow_rate: float = 0.0,
    retention_rate: float = 0.0,
    session_delta: bool = False,
    prefix_replay: bool = True,
    cold_point: bool = True,
) -> None:
    """Run a blocking :class:`ThreadingHTTPServer` proxy.

    Parameters
    ----------
    host:       Interface to bind on.
    port:       Port to listen on.
    upstream:   Real LLM API base URL (no trailing slash).
    lossless_only:
        Policy mode: no lossy output-shaping and no tool injection. Because there
        is then no injected expand tool, a Tier-1 stub would be irreversible in
        context, so this forces Tier-0-only — i.e. the digest does NOT run and
        savings are whatever the lossless transforms find (measured at ~0% on
        real agent traffic). Pass ``expand=True`` to inject the recovery tool and
        lift the force. Earlier wording here claimed the Tier-1 digest still ran;
        it does not, and that mismatch hid the reason live savings were flat.
    verbatim:
        When *True*, skip the Tier-1 digest entirely (Tier-0 only) so the model
        sees content verbatim — for interactive sessions / out-of-distribution
        traffic. Lower savings, byte-in-context fidelity.
    shape_output:
        Output-compression mode: ``"auto"`` (default — decided from the live
        shadow evidence), ``"off"``, ``"light"`` or ``"aggressive"``.
    record:
        When *True* (default), accumulate GENUINE per-request token savings from
        real traffic into the local ledger (`distil leaderboard`). Numbers only,
        never content.
    pricing_model:
        Model id used to price the genuine dollar savings.
    """
    savings = None
    if record:
        from .runtime import RuntimeSavings

        savings = RuntimeSavings(model=pricing_model)
    handler = build_handler(
        upstream,
        lossless_only=lossless_only,
        verbatim=verbatim,
        shape_output=shape_output,
        savings=savings,
        expand=expand,
        shadow_rate=shadow_rate,
        retention_rate=retention_rate,
        session_delta=session_delta,
        prefix_replay=prefix_replay,
        cold_point=cold_point,
        # No wrap session here: the A/B arm is drawn per client conversation.
        arm="auto",
    )
    server, activated = _listen(host, port, handler)
    print(f"distil proxy listening on http://{host}:{port}")
    from .abtest import disclosure as _ab_disclosure

    print(f"  → {_ab_disclosure()}")
    if activated:
        # Worth saying out loud: it is the difference between "a crash is a
        # blip" and "a crash is every session on this machine failing".
        print("  → socket-activated: the listener survives a restart of this process")
    print(f"  → upstream: {upstream}")
    if shadow_rate and shadow_rate > 0:
        print(
            f"  → shadow-mode live decision-equivalence: sampling {shadow_rate * 100:.0f}% "
            "(distil shadow-stats)"
        )
    if retention_rate and retention_rate > 0:
        print(
            f"  → live fact-retention meter: sampling {retention_rate * 100:.0f}% "
            "(content-free; distil retention --live)"
        )
    if expand:
        print(
            "  → recoverable compression: distil_expand tool active (agent recovers detail on demand)"
        )
    # Same reach-into-the-handler-class pattern as _drain_shadow above: the class is
    # built inside build_handler, so its extra attributes are not on the base type.
    _shape = getattr(handler, "shape_decision")  # noqa: B009
    if _shape.on:
        print(f"  → output shaping: {_shape.level} ({_shape.reason})")
    elif _shape.requested != "auto":
        # An explicit ask that did not happen is the one silence worth breaking;
        # `auto` deciding off is the quiet default and says why in the manifest.
        print(f"  ⚠ --shape-output {_shape.requested} SUPPRESSED: {_shape.reason}")
    if savings is not None:
        print("  → recording genuine savings → distil leaderboard")
    _install_sigterm_flush()
    _hb_stop = _start_heartbeat_timer()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _hb_stop.set()
        _drain_shadow(handler)
        if savings is not None:
            savings.flush()  # persist remaining genuine savings on shutdown
        try:
            from . import surfaces as _surfaces

            _surfaces.flush()  # persist integration-surface counts (census schema 3)
        except Exception:  # noqa: BLE001 — counters must never affect shutdown
            pass
        server.server_close()


#: ``$BASE`` / ``${BASE}`` in a preset's env template, wherever it appears in
#: the value. The negative lookahead is what keeps ``$BASE`` from swallowing a
#: passthrough variable that merely starts with those letters (``$BASEBOARD``
#: stays a variable name); ``${BASE}`` is accepted for anyone who wants to be
#: explicit about the boundary.
_BASE_TOKEN = re.compile(r"\$\{BASE\}|\$BASE(?![A-Za-z0-9_])")


def _render_base_template(template: str, base: str) -> str:
    """Substitute this wrap's proxy URL into ``template``.

    Shared by the primary variable (``env_value_template``) and by
    ``extra_env`` so the two can't drift: an agent whose knob wants
    ``$BASE/v1``, or a JSON document with the URL somewhere in the middle,
    behaves identically whichever slot it is declared in.
    """
    return _BASE_TOKEN.sub(lambda _: base, template)


def _replay_session_log(fh: Any, pos: int, seen: set[bytes]) -> int:
    """Write what the session log gained since ``pos`` to stderr; return the new
    position. Each distinct line once per session (``seen``): a guard that
    re-warns hourly, or a swapped-in worker repeating its startup notice, said it once."""
    if fh is None:
        return pos
    import sys

    try:
        # Read by offset where the platform can (the wrap and its workers share
        # one file position, and a worker may be mid-write). Windows has no
        # pread, and no workers: it only reads after the child has exited.
        fd, size = fh.fileno(), os.fstat(fh.fileno()).st_size
        if hasattr(os, "pread"):
            data = os.pread(fd, size - pos, pos)
        else:
            os.lseek(fd, pos, os.SEEK_SET)
            data = os.read(fd, size - pos)
        for line in data.splitlines():
            if line.strip() and line not in seen:
                seen.add(line)
                print(line.decode("utf-8", "replace"), file=sys.stderr)
        return pos + len(data)
    except Exception:  # noqa: BLE001 — a notice must never break the wrap
        log.debug("session log replay failed", exc_info=True)
        return pos


#: True once :func:`wrap_run` has handed off to the agent. ``cmd_wrap`` reads it to tell
#: "distil failed before the agent ran" (run the agent unproxied) from "failed after"
#: (never run it twice).
_child_launched = False


def _missing_command(command: list[str]) -> str | None:
    """Why *command* cannot be started, or ``None`` when it can.

    Asked BEFORE the proxy, worker and session exist. On 2026-12-22 the agent's own
    install had vanished (``~/.local/bin/claude`` pointed at a deleted version); wrap
    booted everything, then reported "distil wrap: command not found: claude", which
    reads as distil being broken and got distil uninstalled. Name the real culprit.
    """
    import shutil

    name = command[0]
    if shutil.which(name):
        return None
    msg = f"distil wrap: cannot start `{name}`: it is not on your PATH (or is not executable)."
    for p in (
        [name] if os.path.dirname(name) else [os.path.join(d, name) for d in os.get_exec_path()]
    ):
        if os.path.islink(p) and not os.path.exists(p):
            msg += f"\n  {p} is a broken link → {os.path.realpath(p)} (missing)"
            break
    return (
        f"{msg}\n  This is {name}'s own install, not distil: nothing was started or proxied. "
        f"Reinstall {name}, then run it again."
    )


def wrap_run(
    command: list[str],
    *,
    host: str = "127.0.0.1",
    upstream: str = "https://api.anthropic.com",
    lossless_only: bool = False,
    verbatim: bool = False,
    shape_output: str = "auto",
    record: bool = True,
    pricing_model: str = DEFAULT_MODEL,
    env_var: str = "ANTHROPIC_BASE_URL",
    expand: bool = False,
    session_delta: bool = False,
    prefix_replay: bool = True,
    cold_point: bool = True,
    shadow_rate: float = 0.0,
    retention_rate: float = 0.0,
    extra_env: dict[str, str] | None = None,
    env_value_template: str | None = None,
    config_ctx: Callable[..., contextlib.AbstractContextManager[list[str]]] | None = None,
) -> int:
    """Run *command* with its API base URL transparently pointed at a Distil proxy.

    Starts the proxy on an ephemeral local port in a background thread, injects
    ``env_var`` (default ``ANTHROPIC_BASE_URL``) into the child's environment so
    any base-url-honoring SDK routes through compression with no code change,
    runs the command to completion, then tears the proxy down — flushing genuine
    savings to the local ledger. Returns the child process's exit code.

    ``env_value_template``, when given, is the literal value to export for
    ``env_var`` with ``$BASE`` replaced by the proxy URL — for an agent whose
    variable takes a document containing the endpoint rather than the endpoint
    itself (see ``onboard.AGENT_ENV_TEMPLATES``).

    ``config_ctx``, when given, is a ``(upstream, base) -> contextmanager``
    factory for a tool whose only routing knob is a config file rather than
    an env var (see ``distil.config_wrap``) — entered before the child spawns
    and exited in the same ``finally`` that already covers SIGTERM/SIGHUP.
    """
    import subprocess
    import sys
    import time

    # Capture session start time before any setup so proof-ledger duration is accurate.
    _start_ts = time.time()

    global _child_launched
    _child_launched = False
    missing = _missing_command(command)
    if missing:
        print(missing, file=sys.stderr)
        return 127

    # One stable id for THIS wrap invocation, exported so BOTH the in-process
    # proxy (which tags every ledger record) and the wrapped agent — plus the
    # status line the agent spawns — see the same value and can attribute
    # savings to this exact session. Each terminal's wrap gets its own.
    os.environ.setdefault("DISTIL_SESSION", f"s{int(_start_ts)}-{os.getpid()}")

    # Statusline bypass detection: marker starts at "0" (wrapped, no request has
    # reached the proxy yet); the first proxied POST flips it to "1". One file
    # per session, single writer — no locking needed.
    from .ledger import session_marker_path

    marker = session_marker_path()
    # Fold every randomised session into the durable A/B store BEFORE the TTL sweep
    # below can delete its files (distil.abtest.outcomes). Never raises.
    from .abtest import outcomes as _ab_outcomes

    _ab_outcomes.harvest()
    if marker is not None:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            now = time.time()
            for old in marker.parent.iterdir():  # opportunistic 7-day TTL sweep
                if now - old.stat().st_mtime > 7 * 86400:
                    old.unlink()
            # A nested wrap (an agent that itself runs `distil wrap`, or a shell
            # alias inside a wrapped session) inherits the sid. Traffic the outer
            # session already proved stays proved: its proxy marks only its first
            # request, so a "0" written here would never be flipped back, and the
            # outer session would read as bypassing distil for the rest of its life.
            if not (marker.exists() and marker.read_text(encoding="utf-8").strip() == "1"):
                marker.write_text("0", encoding="utf-8")
            # A nested wrap can inherit the sid — don't let a previous life's
            # exit breadcrumb masquerade as this session's.
            marker.with_name(marker.name + ".exit").unlink(missing_ok=True)
        except OSError:
            pass  # marker is best-effort; never block the wrap over it

    # Decide output shaping ONCE for the whole session, before anything is spawned:
    # the manifest, the printed reason and the worker must all describe the same
    # decision. Re-deciding per worker (hot-swap restarts one mid-session) would let
    # a session change its own shaping silently when the shadow ledger moved.
    from .output import resolve_shape_output as _resolve_shape
    from .policy import may_compress_lossy, session_auth_mode

    shape = _resolve_shape(
        shape_output,
        lossy_ok=may_compress_lossy(session_auth_mode(lossless_only)),
    )
    shape_output = shape.level
    if shape.on or shape.requested not in ("auto", "off"):
        print(f"distil: {shape.line}", file=sys.stderr)

    # Task-level A/B (distil.abtest): draw this session's arm ONCE, before anything is
    # spawned, so the manifest, the worker and the notice below all agree. A nested or
    # resumed wrap that inherits the session id keeps the arm its manifest records.
    from . import abtest as _abtest

    try:
        from .ledger import session_manifest_path

        _mp = session_manifest_path()
        _prev = json.loads(_mp.read_text(encoding="utf-8")) if _mp and _mp.exists() else None
        _ab = _abtest.assign(os.environ.get("DISTIL_SESSION"), _prev)
    except Exception:  # noqa: BLE001 — an unassigned session is served normally
        log.debug("A/B assignment failed; session not randomised", exc_info=True)
        _ab = _abtest.Assignment("", 0.0)

    # Session manifest: what this wrap *is* (tool, argv, flags, billing) — the
    # header `distil dissect` reads. Best-effort, like the marker above.
    try:
        from . import __version__ as _ver
        from . import ledger as _ledger

        try:
            from .doctor import subscription_mode

            _billing = "subscription" if subscription_mode() else "metered"
        except Exception:  # noqa: BLE001 — billing detection is cosmetic
            _billing = "unknown"
        _ledger.write_session_manifest(
            {
                "sid": os.environ["DISTIL_SESSION"],
                "tool": os.path.basename(command[0]) if command else "",
                # command[:1] only — never persist full argv: a user may pass a
                # credential as a flag (--api-key sk-...) and the manifest is on disk.
                # The "tool" field already carries basename(command[0]).
                "argv": command[:1],
                "cwd": os.getcwd(),
                "started_ts": time.time(),
                "distil_version": _ver,
                "billing": _billing,
                "ab": _ab.manifest(),
                "flags": {
                    "upstream": upstream,
                    "env_var": env_var,
                    "lossless_only": lossless_only,
                    "verbatim": verbatim,
                    # The RESOLVED level plus what was asked for and why, so
                    # `distil dissect` can explain an auto decision instead of
                    # just reporting its outcome.
                    "shape_output": shape_output,
                    "shape_requested": shape.requested,
                    "shape_reason": shape.reason,
                    "expand": expand,
                    "session_delta": session_delta,
                    "prefix_replay": prefix_replay,
                    "cold_point": cold_point,
                    "shadow_rate": shadow_rate,
                    "retention_rate": retention_rate,
                },
            }
        )
    except Exception:  # noqa: BLE001 — manifest is best-effort; never block the wrap
        log.debug("session manifest write failed", exc_info=True)

    # Hot-swap (POSIX default): the proxy runs as a supervised subprocess on a
    # listener FD the wrap owns, so a `pipx upgrade` mid-session swaps in a
    # fresh worker (new code, same port) without touching the agent. Windows
    # and DISTIL_HOT_SWAP=0 keep the historical in-thread proxy; a supervisor
    # start failure falls back to it too — the feature can never cost a session.
    # While the agent runs, its terminal is its own. Anything distil writes there
    # (a drift-guard warning, the hot-swap notice, a fresh worker's startup lines)
    # lands inside a TUI's input box, or corrupts piped output. So for the life of
    # the child, this process and every proxy worker write to a session log
    # instead, and it is replayed on stderr once the child has exited.
    # DISTIL_DEBUG / DISTIL_LOG_LEVEL ask to watch live, so they keep the terminal.
    session_log = None
    if not (os.environ.get("DISTIL_DEBUG") or os.environ.get("DISTIL_LOG_LEVEL")):
        import tempfile

        try:
            session_log = tempfile.TemporaryFile()
        except OSError:
            session_log = None  # no temp dir: the old behaviour beats no session
    session_log_pos = 0
    session_log_seen: set[bytes] = set()

    supervisor = None
    if os.name == "posix" and os.environ.get("DISTIL_HOT_SWAP", "1") != "0":
        from .hotswap import ProxySupervisor, WorkerConfig

        try:
            supervisor = ProxySupervisor(
                WorkerConfig(
                    upstream=upstream,
                    lossless_only=lossless_only,
                    verbatim=verbatim,
                    shape_output=shape_output,
                    record=record,
                    pricing_model=pricing_model,
                    expand=expand,
                    session_delta=session_delta,
                    prefix_replay=prefix_replay,
                    cold_point=cold_point,
                    shadow_rate=shadow_rate,
                    retention_rate=retention_rate,
                    arm=_ab.arm,
                ),
                host=host,
                stderr=session_log.fileno() if session_log is not None else None,
            )
            supervisor.start()
            # The first worker's startup notices are meant to be read, and the
            # agent has not started yet: show them now.
            session_log_pos = _replay_session_log(session_log, session_log_pos, session_log_seen)
        except Exception:  # noqa: BLE001 — fall back rather than lose the session
            log.warning("hot-swap supervisor failed; using in-thread proxy", exc_info=True)
            supervisor = None

    savings = None
    handler = None
    server = None
    if supervisor is not None:
        base = f"http://{host}:{supervisor.port}"
    else:
        if record:
            from .runtime import RuntimeSavings

            savings = RuntimeSavings(model=pricing_model)
        handler = build_handler(
            upstream,
            lossless_only=lossless_only,
            verbatim=verbatim,
            shape_output=shape_output,
            savings=savings,
            expand=expand,
            session_delta=session_delta,
            prefix_replay=prefix_replay,
            cold_point=cold_point,
            shadow_rate=shadow_rate,
            retention_rate=retention_rate,
            arm=_ab.arm,
        )
        server = QuietHTTPServer((host, 0), handler)  # port 0 → OS picks a free port
        base = f"http://{host}:{server.server_address[1]}"

    if server is not None:

        def _serve_resilient() -> None:
            # Self-heal: if serve_forever ever dies, the wrapped agent would get
            # connection-refused for the rest of the session with no signal. Log
            # loudly and re-enter the accept loop; the socket stays bound.
            # (The hot-swap path has the same contract: the supervisor respawns
            # a worker that dies underneath the session.)
            import sys as _sys

            while True:
                try:
                    server.serve_forever()
                    return  # clean shutdown()
                except Exception:  # noqa: BLE001 — keep the session alive
                    log.warning("wrap proxy accept loop crashed; restarting", exc_info=True)
                    print("distil: proxy accept loop crashed — restarting", file=_sys.stderr)

        threading.Thread(target=_serve_resilient, daemon=True).start()

    child_env = dict(os.environ)
    # Most presets' variable takes the proxy URL verbatim. A few take a document
    # that CONTAINS it — Mistral Vibe's VIBE_PROVIDERS is a JSON provider array —
    # so a template (``$BASE`` anywhere inside it) renders the value instead.
    # Exporting a bare URL where the agent expects JSON routes nothing while
    # reporting success, which is the one failure `wrap` must never ship.
    env_value = _render_base_template(env_value_template, base) if env_value_template else base
    child_env[env_var] = env_value
    print(f"distil wrap → proxy {base} (upstream {upstream})")
    print(f"  → {env_var}={env_value if len(env_value) <= 120 else env_value[:117] + '…'}")
    # Some presets need more than one env var wired (e.g. goose reads a
    # separate Anthropic-flavoured host var; Copilot CLI needs a provider
    # type alongside its base URL). "$BASE" mirrors this wrap's proxy URL,
    # "$BASE"/"${BASE}" ANYWHERE in the value interpolates this wrap's proxy
    # URL, "$VARNAME" alone passes an existing environment value through
    # (skipped if unset/empty — never invent a credential), anything else is
    # literal. setdefault so a user's own exported override always wins.
    #
    # The BASE check has to come FIRST. Ordered after the "$VARNAME" branch, a
    # template like "$BASE/v1" matched `startswith("$")`, was looked up as an
    # environment variable literally named "BASE/v1", came back empty, and hit
    # the `continue` — so the variable was not merely un-interpolated, it was
    # dropped entirely and the preset exported nothing at all.
    for name, template in (extra_env or {}).items():
        if _BASE_TOKEN.search(template):
            value = _render_base_template(template, base)
        elif template.startswith("$"):
            value = os.environ.get(template[1:], "")
            if not value:
                continue
        else:
            value = template
        child_env.setdefault(name, value)
        shown = "••••••" if "KEY" in name else value
        print(f"  → {name}={shown}")
    if _ab.arm == _abtest.HOLDOUT:
        # Disclosed every time it happens, not only at setup: the user is owed knowing
        # that THIS session is the uncompressed control, and how to stop it.
        print(f"  → A/B holdout: this session runs uncompressed. {_abtest.disclosure(_ab.rate)}")
    if lossless_only:
        print("  → lossless-only (no shaping / no tool injection)")
    if verbatim:
        print("  → verbatim (Tier-0 only, no digest)")
    if record:  # savings recorder lives in-process or in the worker, same meaning
        print("  → recording genuine savings → distil leaderboard")
    if supervisor is not None:
        print(
            f"  → hot-swap: upgrades apply live (worker v{supervisor.worker_version}, "
            "kill -USR1 to force)"
        )
    if shadow_rate and shadow_rate > 0:
        print(
            f"  → shadow-mode live decision-equivalence: sampling "
            f"{shadow_rate * 100:.0f}% (distil shadow-stats)"
        )

    # Save the controlling terminal's mode before handing the tty to the child: an
    # agent that dies in raw mode (TUI, readline, password prompt) would otherwise
    # leave the user's shell wedged (no echo / no line editing). POSIX-only — the
    # import is guarded so this is a no-op on Windows.
    _saved_tty: tuple[int, Any] | None = None
    try:
        import termios

        if sys.stdin.isatty():
            _tty_fd = sys.stdin.fileno()
            _saved_tty = (_tty_fd, termios.tcgetattr(_tty_fd))
    except Exception:  # noqa: BLE001 — never fail wrap over terminal bookkeeping
        _saved_tty = None

    config_argv: list[str] = []
    _config_cm: contextlib.AbstractContextManager[list[str]] | None = None

    code = 0
    _child_fds: tuple[int, int] | None = None
    proc_holder: list = []
    _install_sigterm_flush(proc_holder)
    # Ctrl+C belongs to the child. The terminal delivers SIGINT to the whole
    # foreground group, and agents like Claude Code use the first press to
    # cancel the turn, not exit — a KeyboardInterrupt raised in the parent at
    # ANY point (catching it only around proc.wait() loses the race when a
    # rapid second press lands inside the except clause) tears the proxy down
    # under a live agent: dead port on its next API call, session killed.
    # Ignore SIGINT here instead. A Python-level handler (unlike SIG_IGN) is
    # reset to default across exec, so the child still receives its Ctrl+C
    # and decides its own fate. SIGTERM keeps terminate+flush+exit semantics.
    import signal

    try:
        signal.signal(signal.SIGINT, lambda *_: None)
    except ValueError:
        pass  # not the main thread (embedded use) — finally-block still covers teardown
    # main() set SIGPIPE to SIG_DFL (right for CLI filters). The in-thread proxy
    # server runs in THIS process; a write to a client socket that hung up must
    # raise a catchable BrokenPipeError, not kill the whole wrap with exit=-13.
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    except (ValueError, AttributeError):
        pass  # not main thread, or no SIGPIPE (Windows) — harmless to skip
    if supervisor is not None:
        try:
            # Manual hot-swap: `kill -USR1 <wrap pid>` — handler only sets an
            # event; the supervisor's watch thread does the actual work.
            signal.signal(signal.SIGUSR1, lambda *_: supervisor.request_handover())
        except (ValueError, AttributeError):
            pass  # not the main thread, or platform without SIGUSR1
    try:
        # Config-file wrap targets (tools with no env-var contract, e.g.
        # Continue, Factory Droid, Oh My Pi — see distil/config_wrap.py).
        # Entered INSIDE this try so both halves ride the same finally that
        # SIGTERM/SIGHUP already funnel into: its cleanup on the way out, and —
        # the reason it moved here — the proxy/supervisor teardown if entering
        # it raises. A ConfigTargetBusy escaping from further up would
        # otherwise leave a listening proxy, and in hot-swap mode an orphaned
        # worker process, behind it.
        if config_ctx is not None:
            _config_cm = config_ctx(upstream, base, command)
            try:
                config_argv = _config_cm.__enter__()
            except config_wrap.ConfigWrapRefused:
                # NOT swallowed, unlike every other injection failure below.
                # Both refusals say the agent would read a DIFFERENT config
                # than the one distil can write — another live session's, or a
                # path the child's own flags moved — so carrying on means
                # running unrouted, or worse, through someone else's proxy and
                # into their ledger. `_own_config`'s in-lock recheck exists for
                # the race cmd_wrap's pre-check cannot close, so it has to be
                # able to stop the wrap.
                _config_cm = None  # never entered; the finally must not exit it
                raise
            except Exception:  # noqa: BLE001 — a config-injection bug must never block the wrap
                log.warning("config-file injection failed; running without it", exc_info=True)
                config_argv, _config_cm = [], None
        # Reserve the slot before Popen so a SIGTERM in the spawn window still
        # finds the child: the handler no-ops on the None placeholder, then the
        # single-statement store binds the real proc as tightly as possible.
        proc_holder.append(None)
        if session_log is not None:
            # Hand the child the real stdout/stderr, then point this process's
            # own at the session log until the child is gone.
            try:
                sys.stdout.flush()
                sys.stderr.flush()
                _held = (os.dup(1), os.dup(2))
                os.dup2(session_log.fileno(), 1)
                os.dup2(session_log.fileno(), 2)
                _child_fds = _held
            except (OSError, ValueError):
                _child_fds = None  # a closed stdout/stderr: run as before, never lose the session
        _child_launched = True
        proc_holder[0] = proc = subprocess.Popen(
            [*command[:1], *config_argv, *command[1:]]
            if isinstance(config_argv, config_wrap.LeadingArgs)
            else [*command, *config_argv],
            env=child_env,
            stdout=_child_fds[0] if _child_fds else None,
            stderr=_child_fds[1] if _child_fds else None,
        )
        code = proc.wait()
    except FileNotFoundError:
        print(f"distil wrap: command not found: {command[0]}", file=sys.stderr)
        code = 127
    except OSError as exc:
        # On PATH and executable a moment ago, yet the OS refuses to run it: a
        # truncated or wrong-architecture binary, or a permission lost since the
        # pre-check. The shell's own code for "found but cannot execute" is 126.
        print(f"distil wrap: cannot start `{command[0]}`: {exc}", file=sys.stderr)
        code = 126
    except KeyboardInterrupt:
        code = 130  # SIGTERM, translated by _install_sigterm_flush (child already terminated)
    finally:
        if _config_cm is not None:
            _config_cm.__exit__(None, None, None)
        if supervisor is not None:
            # Worker owns the flushes: its SIGTERM drain finishes in-flight
            # requests, drains shadow, and flushes savings before exiting.
            supervisor.shutdown()
            if supervisor.left_serving:
                # Lands in the session log, replayed once the terminal is back.
                print(
                    f"distil: proxy kept running for {len(supervisor.left_serving)} "
                    "process(es) that still use it (Claude Code background sessions "
                    "start from a wrapped claude); it exits on its own when they do",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            assert server is not None and handler is not None  # in-thread mode
            server.shutdown()
            _drain_shadow(handler)
            if savings is not None:
                savings.flush()  # SIGTERM lands here too — no savings are ever dropped
            server.server_close()
        if _child_fds is not None:
            # The child is gone (and the workers with it): take the terminal back.
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(_child_fds[0], 1)
            os.dup2(_child_fds[1], 2)
            os.close(_child_fds[0])
            os.close(_child_fds[1])
        if _saved_tty is not None:
            # Restore the terminal even if the child died mid-raw-mode. TCSADRAIN
            # waits for pending output to flush first.
            try:
                import termios

                termios.tcsetattr(_saved_tty[0], termios.TCSADRAIN, _saved_tty[1])
                # tcsetattr can't undo xterm private modes a crashed TUI leaves
                # on: mouse reporting (shows as "65;76;9M" junk on click),
                # bracketed paste, the alternate screen, a hidden cursor. Reset
                # them explicitly — all idempotent on a clean exit.
                os.write(
                    _saved_tty[0],
                    b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l"  # mouse off
                    b"\x1b[?2004l"  # bracketed paste off
                    b"\x1b[?1049l"  # leave alternate screen
                    b"\x1b[?25h",  # cursor visible
                )
            except Exception:  # noqa: BLE001 — best-effort; child may have closed the tty
                pass
        # Whatever distil had to say during the session, now that it is safe to say.
        _replay_session_log(session_log, session_log_pos, session_log_seen)
        if session_log is not None:
            session_log.close()

    # Post-mortem breadcrumb: how the child ended. A silent agent quit (e.g. a
    # runtime OOM abort) is undiagnosable after the fact — the wrap is the only
    # witness to the exit status. scripts/soak-report.sh surfaces this file.
    try:
        mp = session_marker_path()
        if mp is not None and mp.parent.is_dir():
            if code < 0:
                import signal as _signal

                try:
                    desc = f"signal {_signal.Signals(-code).name}"
                except ValueError:
                    desc = f"signal {-code}"
            else:
                desc = f"exit code {code}"
            # Append — a signal breadcrumb may already be in the file, and both
            # lines together tell the story (e.g. SIGTERM → child exit 143).
            from .hotswap import memory_evidence

            # Memory context rides along: on the 2026-07-07 soak day agents
            # died under swap exhaustion and bare exit codes couldn't say why.
            with open(mp.with_name(mp.name + ".exit"), "a", encoding="utf-8") as f:
                f.write(
                    f"child {desc} at {time.strftime('%Y-%m-%d %H:%M:%S')} | {memory_evidence()}\n"
                )
    except OSError:
        pass
    # Fold this session's A/B outcome now that its exit breadcrumb exists. Never raises.
    if _ab.arm:
        _ab_outcomes.harvest(only=os.environ.get("DISTIL_SESSION"))
    # Proof Ledger — printed on clean exit and Ctrl-C; fail-open (must not alter exit code).
    try:
        from .proof_ledger import print_proof_ledger as _print_proof_ledger

        _print_proof_ledger(os.environ.get("DISTIL_SESSION", ""), _start_ts)
    except Exception:  # noqa: BLE001 — ledger print must never affect exit code
        pass
    # Persist any pending integration-surface counts before the census reads them.
    try:
        from . import surfaces as _surfaces

        _surfaces.flush()
    except Exception:  # noqa: BLE001 — counters must never affect exit code
        pass
    # Adoption census — opt-in only, ≤1/day, content-free; fail-open like the
    # ledger print (see distil/census.py and TELEMETRY.md).
    try:
        from . import census as _census

        # Ask for consent BEFORE the ping, so a first-time yes takes effect in the
        # same session the user granted it — otherwise their first census would be
        # a day late, and the number they just agreed to share is the number on
        # screen. Self-gating: no-ops unless never asked, a TTY, and something was
        # actually saved. `distil onboard` was the only consent surface, which
        # meant anyone who installed and went straight to `wrap` was never asked.
        _census.maybe_ask_consent()
        _census.maybe_ping()
        _census.maybe_heartbeat()  # near-real-time community pulse (≤1/5min, only-if-grew)
    except Exception:  # noqa: BLE001 — census must never affect exit code
        pass
    return code


if __name__ == "__main__":
    serve()
