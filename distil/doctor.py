"""``distil doctor`` — diagnose a distil setup end-to-end.

Answers the questions that otherwise turn into a dead-end: is the proxy machinery
healthy, is traffic being recorded, is outcome-validation running, and (for Claude
Code) is the status line wired and is this a flat-rate subscription. Every check is
cheap, never hangs, and degrades gracefully — a check that errors reports ``fail``
with the reason rather than taking the whole command down.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

# Status glyphs (ANSI applied by the renderer in cli.py, not here).
OK, WARN, INFO, FAIL = "ok", "warn", "info", "fail"


@dataclass
class Check:
    name: str
    status: str  # OK | WARN | INFO | FAIL
    detail: str
    hint: str = ""


def subscription_mode() -> bool:
    """True when the dollar figures are notional (flat-rate) AND compression must stay
    subscription-safe (lossless-only, no lossy digest).

    Explicit ``DISTIL_SUBSCRIPTION`` wins (on/off). Otherwise a Claude Pro/Max OAuth
    login (``~/.claude.json`` has ``oauthAccount``) classifies as subscription — even
    when an ``ANTHROPIC_API_KEY`` is also present in the environment. Claude Code
    authenticates that traffic with the OAuth token, not the key, so it is flat-rate.

    Keying off the OAuth login (a stable per-machine fact) rather than the volatile
    ``ANTHROPIC_API_KEY`` env var is what stops the compression mode flipping
    digest↔lossless-only between launches (the reported symptom). It also fails safe:
    misreading subscription traffic as metered would apply lossy digest to it — the
    exact harm the mode gate exists to prevent — whereas the reverse only leaves
    savings on the table. A bare API key with no OAuth login is a genuine metered
    setup. Force metered even under an OAuth login with ``DISTIL_SUBSCRIPTION=0``.
    """
    env = os.environ.get("DISTIL_SUBSCRIPTION", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    # OAuth login wins over a stray ANTHROPIC_API_KEY: no key short-circuit here — a
    # non-OAuth machine falls through to False (metered), a bare key stays metered.
    return _claude_oauth_present()


def _claude_oauth_present() -> bool:
    # A content-free presence check: scan for the key string only (never parse or
    # read any token). The file is local and the user's own; we extract nothing.
    p = Path.home() / ".claude.json"
    try:
        return '"oauthAccount"' in p.read_text(encoding="utf-8")
    except OSError:
        return False


def _check_tls_trust() -> Check:
    """Whether upstream TLS will verify, and against which CA bundle.

    Behind an SSL-inspecting corporate proxy this is the difference between
    distil working and distil looking broken, and it is invisible from the
    outside: curl and the browser read the OS trust store, Python does not.
    Doctor is where someone looks after the first failure, so the answer needs
    to be here rather than only in a 502 body.
    """
    from .proxy import _which_ca_var, ca_bundle_path

    bundle = ca_bundle_path()
    if bundle is not None:
        return Check(
            "TLS trust",
            OK,
            f"using the CA bundle at {bundle}",
            f"from {_which_ca_var()} — upstream TLS verifies against this, not the system store",
        )
    # No override is the normal, healthy case; only say something is wrong when a
    # variable is exported but points nowhere, which is silently ignored.
    stale = [
        v
        for v in ("DISTIL_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE")
        if (os.environ.get(v) or "").strip() and not os.path.isfile(os.environ[v].strip())
    ]
    if stale:
        return Check(
            "TLS trust",
            WARN,
            f"{', '.join(stale)} names a file that does not exist — ignored",
            "distil falls back to the system trust store; fix or unset it to avoid confusion",
        )
    return Check(
        "TLS trust", OK, "system trust store", "set REQUESTS_CA_BUNDLE if behind SSL inspection"
    )


def _check_version() -> Check:
    import sys

    from . import __version__

    py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = sys.version_info >= (3, 9)  # must match pyproject requires-python
    return Check(
        "distil",
        OK if ok else FAIL,
        f"{__version__} (Python {py})",
        "" if ok else "distil needs Python 3.9+",
    )


def _find_all_distil() -> list[str]:
    """Every `distil` on PATH, in resolution order (like `which -a`)."""
    import os

    seen: list[str] = []
    for d in os.environ.get("PATH", "").split(os.pathsep):
        cand = os.path.join(d, "distil")
        if cand not in seen and os.path.isfile(cand) and os.access(cand, os.X_OK):
            seen.append(cand)
    return seen


def _check_shadowed_install() -> Check:
    """The single most confusing distil failure: two installs (brew + pipx),
    where an upgrade lands on a copy the shell never reaches, so `doctor` keeps
    reporting the old version. Catch it explicitly."""
    paths = _find_all_distil()
    if len(paths) <= 1:
        return Check("install", OK, f"one distil on PATH{f' ({paths[0]})' if paths else ''}")
    active = paths[0]

    def _mgr(p: str) -> str:
        return (
            "homebrew"
            if "/Cellar/" in p or "/homebrew/" in p or p.startswith("/usr/local/")
            else "pipx"
            if "/pipx/" in p or "/.local/bin/" in p
            else "uv"
            if "/uv/" in p
            else "pip/other"
        )

    others = ", ".join(f"{p} ({_mgr(p)})" for p in paths[1:])
    return Check(
        "install",
        WARN,
        f"{len(paths)} distil installs — ACTIVE: {active} ({_mgr(active)}); shadowed: {others}",
        "an upgrade to a shadowed copy won't take effect. Keep one: upgrade the "
        f"active install ({_mgr(active)}), or remove it so another wins.",
    )


_NOT_SET_UP = "not set up yet — no request has reached distil on this machine"


def _never_used() -> bool:
    """True on a machine where no request has ever reached distil: no savings rows and
    no receipt chain. Doctor reports "not set up yet" once on such a machine instead of
    a page of warnings about routing, sessions and shadow it was never asked to do."""
    from . import ledger, receipts

    try:
        return ledger.summary().runs == 0 and not receipts.receipts_path().exists()
    except Exception:  # noqa: BLE001 — unreadable is not "never used"
        return False


def _check_ledger() -> Check:
    from . import ledger

    try:
        s = ledger.summary()
    except Exception as exc:  # noqa: BLE001
        return Check("savings ledger", FAIL, f"could not read ledger — {exc}")
    if s.runs == 0 and _never_used():
        return Check(
            "savings ledger",
            INFO,
            _NOT_SET_UP,
            "run:  distil setup",
        )
    if s.runs == 0:
        return Check(
            "savings ledger",
            INFO,
            "no runs recorded yet",
            "route an agent through distil:  distil wrap -- claude",
        )
    live = "live-proxy" in s.by_trajectory
    saved_tok = (
        f"{s.total_tokens_saved / 1e6:.1f}M"
        if s.total_tokens_saved >= 1e6
        else str(s.total_tokens_saved)
    )
    detail = f"{s.runs} runs, {saved_tok} tokens saved"
    if not subscription_mode():
        detail += f" / ${s.total_dollars_saved:,.2f}"
    detail += " (genuine live traffic)" if live else " (corpus only — no live proxy yet)"
    return Check("savings ledger", OK, detail)


def _check_session() -> Check:
    """Explain what the status line's 'session' segment is showing — especially
    the 'watching' state, so a user doesn't have to wonder why ▼ is empty."""
    import time

    from . import ledger

    try:
        sid, last_ts = ledger.latest_session()
        if not sid or (time.time() - last_ts) > 4 * 3600:
            return Check(
                "this session", INFO, "no recent session — start one: distil wrap -- claude"
            )
        s = ledger.summary(session=sid)
    except Exception as exc:  # noqa: BLE001
        return Check("this session", INFO, f"session slice unavailable — {exc}")
    if not s.runs or not s.total_baseline_tokens:
        return Check("this session", INFO, "no traffic recorded yet")
    reqs = f"{s.runs} request{'s' if s.runs != 1 else ''}"
    if s.total_tokens_saved > 0:
        pct = (1 - s.total_distil_tokens / s.total_baseline_tokens) * 100
        if pct < 1:
            # "▼413 tokens saved (0% smaller)" reads as broken — a real number next
            # to a zero. Say the small-but-real thing instead, with the reason, so a
            # first-run user doesn't conclude distil is doing nothing and uninstall.
            return Check(
                "this session",
                OK,
                f"▼{s.total_tokens_saved:,} tokens saved (<1% so far) over {reqs}",
                "savings come from LARGE tool output (file reads, logs). This traffic "
                "is mostly system prompt + short outputs, which has little to trim — "
                "▼ climbs once your agent reads big content.",
            )
        return Check(
            "this session",
            OK,
            f"▼{s.total_tokens_saved:,} tokens saved ({pct:.0f}% smaller) over {reqs}",
        )
    seen = (
        f"{s.total_baseline_tokens / 1000:.1f}K tokens"
        if s.total_baseline_tokens >= 1000
        else f"{s.total_baseline_tokens} token{'s' if s.total_baseline_tokens != 1 else ''}"
    )
    return Check(
        "this session",
        INFO,
        f"watching — {reqs}, {seen} seen, 0 saved yet",
        "normal early in a session: savings come from LARGE tool output (file reads, "
        "logs). A small request that's mostly the system prompt has nothing to trim — "
        "▼ climbs once your agent reads big content.",
    )


def _check_live_routing() -> Check:
    """Catch the silent failure that reads as 'watching forever': a `distil
    wrap`/`proxy` process is running, but the agent's traffic isn't reaching it
    (terminal opened before the alias was sourced, or a raw agent), so nothing
    gets recorded and savings never move."""
    import re
    import subprocess
    import time

    from . import ledger

    try:
        out = subprocess.run(["ps", "axww"], capture_output=True, text=True, timeout=3)
    except Exception:  # noqa: BLE001 — no `ps` (e.g. Windows): can't tell, skip
        return Check("live routing", INFO, "process check not available on this platform")
    running = bool(re.search(r"distil\s+(wrap|proxy|gateway)\b", out.stdout))
    if not running:
        return Check("live routing", INFO, "no distil wrap/proxy running (nothing to route)")
    # Traffic is "did a request reach us", NOT "did we save anything on it".
    # The savings ledger deliberately skips zero-saving windows (runtime.py: "a
    # 0-row is noise"), so on traffic that legitimately compresses to ~nothing —
    # a mostly-system-prompt request, a freshly compacted session — savings.jsonl
    # never moves and this check used to report the proxy as bypassed while it was
    # demonstrably serving requests. Every request writes a receipt regardless of
    # savings, so the receipt log is the honest signal; the ledger stays in the
    # max() because a wrap session that saved something is equally proof of life.
    last_ts = 0.0
    try:
        _sid, last_ts = ledger.latest_session()
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import receipts

        p = receipts.receipts_path()
        if p.exists():
            last_ts = max(last_ts, p.stat().st_mtime)
    except Exception:  # noqa: BLE001 — diagnosis must never crash the doctor
        pass
    if not last_ts:
        # Never one request, ever. Not "N minutes ago" — there is no N, and printing a
        # sentinel for it ("1000000000 min") read as a broken tool.
        return Check(
            "live routing",
            WARN,
            "a distil wrap/proxy is running but NO traffic has ever reached it",
            "your agent is probably bypassing distil. In its terminal run "
            "`echo $ANTHROPIC_BASE_URL` — empty means that shell was opened before the "
            "alias; open a fresh terminal, or launch it with `distil wrap -- <agent>`.",
        )
    age_min = (time.time() - last_ts) / 60
    if age_min <= 5:
        return Check(
            "live routing", OK, f"wrapped agent live · traffic recorded {age_min:.0f}m ago"
        )
    return Check(
        "live routing",
        WARN,
        f"a distil wrap/proxy is running but NO traffic recorded in {age_min:.0f} min",
        "your agent is probably bypassing distil. In its terminal run "
        "`echo $ANTHROPIC_BASE_URL` — empty means that shell was opened before the "
        "alias; open a fresh terminal, or launch it with `distil wrap -- <agent>`.",
    )


def _check_shadow() -> Check:
    try:
        from .shadow import ShadowLedger

        # `current_only=True` like every other reporting surface: this check ends by
        # printing `eq.line()`, a verdict, so rows from a retired signature algorithm
        # must not be pooled into it.
        led = ShadowLedger.load(current_only=True)
    except Exception as exc:  # noqa: BLE001
        return Check("shadow validation", FAIL, f"could not read shadow ledger — {exc}")
    if led.samples == 0:
        # Shadow is opt-in. Never turned on is information, not a warning; a ledger
        # that exists but holds no current samples (retired signature, or the run that
        # wrote it was the last one) is a set-up thing that stopped — that warns.
        from .shadow import _state_dir

        was_on = (_state_dir() / "shadow.jsonl").exists()
        return Check(
            "shadow validation",
            WARN if was_on else INFO,
            "not running — no decision-equivalence samples",
            "start it in one command:  distil wrap --shadow 0.1 -- claude",
        )
    from .shadow import VERDICT_MIN_AA, VERDICT_MIN_AB, floor_note

    smp = f"{led.samples} sample{'s' if led.samples != 1 else ''}"
    eq = led.equivalence()
    if eq.below_floor:
        # ONE floor across every surface (status line, shadow-stats, census feed,
        # dashboard, proof ledger). This check used a private 25 and the census feed
        # used none at all, so the same ledger could be "collecting" here and a
        # published percentage there.
        return Check(
            "shadow validation",
            INFO,
            f"collecting — {smp}; {floor_note(eq.n_ab, eq.n_aa)}",
            f"a decision-equivalence rate needs {VERDICT_MIN_AB} A/B "
            f"and {VERDICT_MIN_AA} A/A samples",
        )
    return Check("shadow validation", OK, f"{eq.line()} decision-equivalence")


def _check_expand_recovery() -> Check:
    """Are the recovery handles the digest tier mints actually resolvable?

    The digest tier books its saving the moment a block is folded, but the saving is
    only honest if the original comes back when the agent asks. A handle evicted past
    DISTIL_RESTORE_CAP or aged past the TTL fails open — the agent gets a placeholder,
    the request still returns 200, and nothing else in the pipeline notices. That is
    the one failure class this architecture is uniquely exposed to, so it gets its own
    check rather than being inferred from a savings number that already looks fine.

    Last 7 days only: the file is append-only and never trimmed, so an all-time count
    kept warning about one bad day months after the store had stopped missing.
    """
    import json as _json
    import os as _os
    import time as _time
    from pathlib import Path as _Path

    sig = _Path(_os.environ.get("DISTIL_HOME", str(_Path.home() / ".distil")))
    sig = sig / "expand-signals.jsonl"
    if not sig.exists():
        return Check("expand recovery", INFO, "no expand activity yet — nothing to verify")
    since = _time.time() - 7 * 86400
    hits = misses = 0
    try:
        for line in sig.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = _json.loads(line)
                if float(rec.get("ts") or 0) < since:
                    continue
            except (ValueError, TypeError, AttributeError):
                continue  # a torn final line must not fail the check
            if rec.get("miss"):
                misses += 1
            elif rec.get("handle"):
                hits += 1
    except OSError as exc:
        return Check("expand recovery", WARN, f"could not read expand signals — {exc}")
    total = hits + misses
    if total == 0:
        return Check("expand recovery", INFO, "no expand activity in the last 7 days")
    if misses == 0:
        return Check("expand recovery", OK, f"{hits} recovered, 0 unrecoverable (7d)")
    pct = 100.0 * misses / total
    return Check(
        "expand recovery",
        # A miss is fail-open, not a crash, so a rare one is tolerable weather —
        # a sustained rate means the store is too small for the workload and the
        # digest tier is quietly lossy.
        FAIL if pct >= 25 else WARN,
        f"{misses} of {total} expand requests could not be recovered ({pct:.0f}%, 7d)",
        "raise DISTIL_RESTORE_CAP (default 5000) or DISTIL_RESTORE_TTL_DAYS (default 14) — "
        "the saving was booked but the original was gone when the agent asked for it",
    )


def _check_prefix_integrity() -> Check:
    """Has the provider reported a thinking block produced over a different prefix?

    On preserved-thinking models an edit before a thinking block is a 400, or billed
    garbage where the check is not enforced. thinkguard exists so distil never sends one;
    this is the provider's own word on whether it worked. The API only reports it when
    the client sends the thinking-binding-controls beta, so silence is "no report", not
    proof, and a report does not say whether distil or the client made the edit.
    """
    import json as _json
    import os as _os
    import time as _time
    from pathlib import Path as _Path

    home = _Path(_os.environ.get("DISTIL_HOME", str(_Path.home() / ".distil")))
    since = _time.time() - 7 * 86400
    blocks = reqs = 0
    try:
        for f in (home / "sessions").glob("*.requests.jsonl"):
            if f.stat().st_mtime < since:
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                if '"prefix_mismatches"' not in line:
                    continue
                try:
                    rec = _json.loads(line)
                    n = int(rec.get("prefix_mismatches") or 0)
                    if float(rec.get("ts") or 0) < since:
                        continue  # an old row in a session file that is still being appended
                except (ValueError, TypeError, AttributeError):
                    continue  # a torn final line must not fail the check
                blocks += n
                reqs += n > 0
    except OSError as exc:
        return Check("prefix integrity", WARN, f"could not read request records — {exc}")
    if not reqs:
        return Check("prefix integrity", INFO, "no prefix mismatch reported by the provider (7d)")
    return Check(
        "prefix integrity",
        WARN,
        f"provider reported {blocks} thinking block(s) over a changed prefix in {reqs} request(s) (7d)",
        "something rewrote an earlier message, system or tools mid-conversation. Run once with "
        "`distil wrap --verbatim` (lossless only): if the reports stop, it was distil — please "
        "file it; if not, it is the client's own edit",
    )


def _check_proxy_selftest() -> Check:
    """End-to-end proxy round-trip with an in-process fake upstream — no network.

    Proves the proxy machinery (forwarding, compression, response relay) works on
    this machine, which is the thing users can't otherwise verify."""
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from .proxy import build_handler

    class _Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", 0) or 0)
            self.rfile.read(n)
            body = json.dumps(
                {"id": "msg_selftest", "content": [{"type": "text", "text": "ok"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: object) -> None:  # silence
            pass

    up = px = None
    try:
        up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        up_url = f"http://127.0.0.1:{up.server_address[1]}"

        px = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(up_url, diagnostic=True))
        threading.Thread(target=px.serve_forever, daemon=True).start()
        px_url = f"http://127.0.0.1:{px.server_address[1]}"

        payload = json.dumps(
            {
                "model": "claude-haiku-4-5",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hello from doctor"}],
            }
        ).encode()
        req = urllib.request.Request(
            px_url + "/v1/messages", data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            ok = resp.status == 200 and b"msg_selftest" in resp.read()
        if ok:
            return Check("proxy self-test", OK, "request routed through distil and back (local)")
        return Check("proxy self-test", FAIL, "round-trip returned an unexpected response")
    except Exception as exc:  # noqa: BLE001
        return Check("proxy self-test", FAIL, f"round-trip failed — {exc}")
    finally:
        for srv in (px, up):
            if srv is not None:
                srv.shutdown()


def _check_anthropic_extra() -> Check:
    import importlib.util

    has = importlib.util.find_spec("anthropic") is not None
    if has:
        return Check(
            "anthropic extra", OK, "installed (live grading / billing-grade tokenizer available)"
        )
    return Check(
        "anthropic extra",
        INFO,
        "not installed",
        "only needed for --runner/--tokenizer anthropic:  pipx inject distil-llm anthropic",
    )


def _check_api_key() -> Check:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return Check("ANTHROPIC_API_KEY", OK, "set (live Anthropic paths available)")
    return Check(
        "ANTHROPIC_API_KEY",
        INFO,
        "not set",
        "offline compression/cert needs no key; set it only for --runner/--tokenizer anthropic",
    )


def _port_listening(host: str, port: int, timeout: float = 0.35) -> bool:
    """True if a TCP connect to host:port succeeds quickly. Loopback probes only."""
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _base_url_checks() -> list[Check]:
    """Run the base-URL guard over every settings file Claude Code merges.

    Reading only ``~/.claude/settings.json`` let a dead base URL in a project's
    ``.claude/settings.local.json`` — which takes *precedence* over the home file —
    sit invisible to doctor while it broke every session started in that directory.
    Only the winning entry is probed; the ones it shadows are reported as shadowed,
    because fixing a loser changes nothing and sends the user in circles.
    """
    from .setup import claude_settings_files

    out: list[Check] = []
    winner: Path | None = None
    for path in claude_settings_files():
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, json.JSONDecodeError):
            continue
        env = data.get("env") if isinstance(data, dict) else None
        if not (isinstance(env, dict) and env.get("ANTHROPIC_BASE_URL")):
            continue
        where = _short_path(path)
        if winner is not None:
            out.append(
                Check(
                    f"base URL ({where})",
                    INFO,
                    f"ANTHROPIC_BASE_URL → {env['ANTHROPIC_BASE_URL']} "
                    f"(shadowed by {_short_path(winner)}, which wins)",
                )
            )
            continue
        winner = path
        chk = _check_base_url(data)
        if chk is not None:
            out.append(Check(f"{chk.name} ({where})", chk.status, chk.detail, chk.hint))
    return out


def _short_path(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def _check_base_url(data: object) -> Check | None:
    """Guard against a dead ANTHROPIC_BASE_URL in settings.json.

    Claude Code applies settings.json ``env`` on top of the process environment, so a
    static base URL here overrides the dynamic port that ``distil wrap`` injects. If it
    points at a port nothing is listening on, ALL Claude Code fails with ConnectionRefused
    — silently, everywhere. Fail loud so this never masquerades as a distil bug again."""
    env = data.get("env") if isinstance(data, dict) else None
    base = (env or {}).get("ANTHROPIC_BASE_URL", "") if isinstance(env, dict) else ""
    if not base:
        return None
    from urllib.parse import urlparse

    u = urlparse(base)
    host, port = (u.hostname or ""), (u.port or 0)
    if host not in ("127.0.0.1", "localhost", "::1") or not port:
        # distil only ever writes a loopback proxy; never probe foreign hosts.
        return Check("base URL", INFO, f"ANTHROPIC_BASE_URL → {base} (not a local distil proxy)")
    if _port_listening(host, port):
        # "Listening" was the old bar, and it is too low: a proxy aimed at a wrong
        # upstream binds the port and 404s every request. Claude Code skips model-name
        # validation whenever ANTHROPIC_BASE_URL is set, so that surfaces as "there's an
        # issue with the selected model" — a message that sends the user hunting the
        # model. Probe the route, so doctor names the real fault.
        from .setup import probe_routing

        routed, detail = probe_routing(host, port, deadline=4.0)
        if routed:
            return Check("base URL", OK, f"ANTHROPIC_BASE_URL → {detail}")
        return Check(
            "base URL",
            FAIL,
            f"ANTHROPIC_BASE_URL → {detail}",
            "every Claude Code session fails while this stands (often reported as "
            "'an issue with the selected model'). Undo: distil default --always-on --undo",
        )
    return Check(
        "base URL",
        FAIL,
        f"ANTHROPIC_BASE_URL → {host}:{port} but nothing is listening — "
        "Claude Code will fail with ConnectionRefused",
        "undo it: distil default --always-on --undo   (or start the proxy on that port)",
    )


def _check_claude_code() -> list[Check]:
    """Claude Code-specific checks: status-line wiring + subscription detection."""
    out: list[Check] = []
    settings = Path.home() / ".claude" / "settings.json"
    try:
        data = json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
    except (OSError, json.JSONDecodeError):
        data = {}
    out.extend(_base_url_checks())
    sl = (data.get("statusLine") or {}).get("command", "") if isinstance(data, dict) else ""
    if "distil" in sl or "statusline.sh" in sl:
        out.append(Check("status line", OK, "wired into ~/.claude/settings.json"))
    else:
        out.append(
            Check(
                "status line",
                INFO,
                "not wired (or uses another script)",
                "see the distil plugin README to add the savings status line",
            )
        )
    if subscription_mode():
        out.append(
            Check(
                "billing mode",
                INFO,
                "flat-rate subscription detected — dollar figures are notional",
                "set DISTIL_SUBSCRIPTION=1 to show tokens-only everywhere",
            )
        )
    return out


def _check_pricing_catalog() -> Check:
    """Warn when the ledger contains models the pricing catalog can't price —
    their dollar savings are recorded as $0 (honest floor), which understates
    the headline number until the catalog is updated."""
    from . import ledger, pricing

    path = ledger.default_path()
    unknown: set[str] = set()
    tiered: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            model = json.loads(line).get("model", "")
            base = model.replace(" (unpriced)", "")
            if pricing.resolve(base) is None:
                # ponytail: substring match on the dated id; a real resolver if TIERED grows
                (tiered if any(k in base for k in pricing.TIERED) else unknown).add(base)
    except OSError:
        return Check("pricing", OK, f"catalog covers {len(pricing.CATALOG)} model ids")
    if unknown:
        return Check(
            "pricing",
            WARN,
            f"ledger contains unpriced models: {', '.join(sorted(unknown)[:4])}",
            "their savings show as $0 — update distil (or the catalog) to price them",
        )
    if tiered:
        # Known, and left at $0 on purpose: not something an update fixes, so not a warning.
        return Check(
            "pricing",
            INFO,
            f"savings on {', '.join(sorted(tiered)[:4])} are counted in tokens, not dollars",
            "its long-prompt price tier applies per request and a ledger row spans a whole "
            "run, so distil records $0 rather than guess",
        )
    return Check("pricing", OK, f"all recorded models priced ({len(pricing.CATALOG)} in catalog)")


def _check_mode() -> Check:
    """Surface the compression mode of the managed always-on proxy service, if
    one is installed — because a `verbatim` service silently caps savings near
    zero (Tier-1 digest off), which otherwise looks like a broken statusline."""
    import platform

    home = Path.home()
    sysname = platform.system()
    if sysname == "Darwin":
        svc = home / "Library" / "LaunchAgents" / "com.distil.proxy.plist"
    elif sysname == "Linux":
        svc = home / ".config" / "systemd" / "user" / "distil-proxy.service"
    else:
        svc = None
    if svc is None or not svc.exists():
        return Check(
            "compression mode",
            INFO,
            "no always-on service — mode is set per `distil wrap`/`proxy` run",
            "digest (default) and lossless-only compress; verbatim only trims "
            "whitespace/JSON (near-zero savings on code/prose)",
        )
    try:
        text = svc.read_text(encoding="utf-8")
    except OSError:
        return Check("compression mode", INFO, "service present (mode unreadable)")
    mode = (
        "verbatim"
        if "--verbatim" in text
        else ("lossless-only" if "--lossless-only" in text else "digest")
    )
    if mode == "verbatim":
        return Check(
            "compression mode",
            WARN,
            "always-on proxy runs in VERBATIM mode — the reversible digest is off, "
            "so savings are near-zero by design (this is why ▼ can read 0)",
            "switch to reversible savings:  distil default --mode lossless-only "
            "(the subscription-safe default) or --mode expand (max recoverable "
            "compression — the default on metered keys, and an explicit opt-in on "
            "a subscription)",
        )
    return Check("compression mode", OK, f"always-on proxy: {mode} (reversible digest active)")


def _check_tokenizer_grade() -> Check:
    """Say out loud which tokenizer produced the numbers users see daily."""
    from . import ledger

    try:
        s = ledger.summary()
    except Exception:  # noqa: BLE001
        return Check("tokenizer", INFO, "no ledger yet — counts will use the heuristic tokenizer")
    if s.runs and s.tokenizers <= {"heuristic"}:
        return Check(
            "tokenizer",
            INFO,
            "savings measured with the heuristic tokenizer (≈, directionally accurate)",
            "billing-grade counts: distil savings --tokenizer anthropic (needs API key)",
        )
    return Check("tokenizer", OK, f"tokenizers in ledger: {', '.join(sorted(s.tokenizers)) or '—'}")


def _check_outcome_policy() -> Check:
    """The outcome-guided policy runs on every request and can never fire. Say so.

    ``proxy.py`` loads ``OutcomeStats.keep_predicate()`` unconditionally, and the docs
    call the policy "always on". Both are true of the READ side. The write side —
    ``record_trajectory_outcome`` — has no callers anywhere in the codebase, so
    ``outcome-stats.json`` is empty on every real install and the predicate is
    byte-identical to a no-op. A learned feature with no way to learn should not be
    reported as running.
    """
    from .compress.guideline import OutcomeStats

    stats = OutcomeStats.load()
    seen = len(set(stats.degraded) | set(stats.ok))
    if seen == 0:
        return Check(
            "outcome-guided policy",
            INFO,
            "0 samples — a no-op today: nothing in distil writes trajectory outcomes, "
            "so the always-on predicate can never fire",
            "the evidence it wants comes from matched full/compressed runs: "
            "distil certify-trajectories outcomes.jsonl",
        )
    return Check(
        "outcome-guided policy",
        OK,
        f"{seen} content class(es) with outcome evidence; "
        f"{len(stats.protect_prone())} protected byte-exact",
    )


def diagnose() -> list[Check]:
    """Run every check; each is isolated so one failure can't abort the rest."""
    checks: list[Check] = []
    for fn in (
        _check_version,
        _check_tls_trust,
        _check_shadowed_install,
        _check_ledger,
        _check_session,  # dropped below on a never-used machine: the ledger line says it once
        _check_live_routing,
        _check_shadow,
        _check_expand_recovery,
        _check_prefix_integrity,
        _check_proxy_selftest,
        _check_anthropic_extra,
        _check_api_key,
        _check_pricing_catalog,
        _check_tokenizer_grade,
        _check_mode,
        _check_outcome_policy,
    ):
        try:
            checks.append(fn())
        except Exception as exc:  # noqa: BLE001 — a check must never crash doctor
            checks.append(Check(fn.__name__.replace("_check_", ""), FAIL, f"check errored — {exc}"))
    try:
        checks.extend(_check_claude_code())
    except Exception as exc:  # noqa: BLE001 — a check must never crash doctor
        checks.append(Check("claude_code", FAIL, f"check errored — {exc}"))
    if any(c.detail == _NOT_SET_UP for c in checks):
        checks = [c for c in checks if c.name != "this session"]
    return checks
