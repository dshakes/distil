"""Config-file wrap targets (distil/config_wrap.py).

Covers: family inference, the three injection strategies (flag / overlay /
patch) each round-tripping a real backup/restore, refusing to invent a
credential, crash recovery via ``restore_stale_backups``, and one end-to-end
proof (a fake ``cn`` binary that actually reads the generated ``--config``
file and reaches a real upstream through the proxy) — the same "a request
provably arrived" bar tests/test_wrap_presets.py holds every env-var preset
to.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import pytest

from distil import _filelock, config_wrap


# ---------------------------------------------------------------------------
# _family
# ---------------------------------------------------------------------------


def test_family_infers_from_upstream_host():
    assert config_wrap._family("https://api.anthropic.com") == "anthropic"
    assert config_wrap._family("https://api.openai.com") == "openai"
    assert config_wrap._family("http://127.0.0.1:9999") == "openai"  # unknown → openai default


# ---------------------------------------------------------------------------
# _pid_is_alive — the Windows branch only actually runs on Windows CI, so
# fake os.name + ctypes.windll here to exercise its real logic everywhere
# else. Regression coverage for a real bug: a non-null OpenProcess handle
# does NOT mean alive (Windows can still hand one back for an exited pid) —
# only GetExitCodeProcess() == STILL_ACTIVE does.
# ---------------------------------------------------------------------------


def test_pid_is_alive_windows_branch_checks_exit_code_not_just_the_handle(monkeypatch):
    import ctypes
    import types

    monkeypatch.setattr(config_wrap.os, "name", "nt")
    state = {"handle": 1234, "exit_code": 259, "last_error": 0}  # STILL_ACTIVE = 259

    def fake_open_process(access, inherit, pid):
        return state["handle"]

    def fake_get_exit_code_process(handle, out_ptr):
        out_ptr._obj.value = state["exit_code"]
        return 1  # non-zero == WinAPI success

    fake_kernel32 = types.SimpleNamespace(
        OpenProcess=fake_open_process,
        GetExitCodeProcess=fake_get_exit_code_process,
        CloseHandle=lambda h: 1,
        GetLastError=lambda: state["last_error"],
    )
    monkeypatch.setattr(
        ctypes, "windll", types.SimpleNamespace(kernel32=fake_kernel32), raising=False
    )

    # A handle whose exit code is STILL_ACTIVE → alive.
    assert config_wrap._pid_is_alive(999) is True

    # The bug this guards against: same non-null handle, but the process has
    # actually exited.
    state["exit_code"] = 0
    assert config_wrap._pid_is_alive(999) is False

    # OpenProcess itself fails because the pid never existed → confirmed dead.
    state["handle"] = 0
    state["last_error"] = 87  # ERROR_INVALID_PARAMETER
    assert config_wrap._pid_is_alive(999) is False

    # OpenProcess fails for any other reason (e.g. access denied) → fail-safe alive.
    state["last_error"] = 5  # ERROR_ACCESS_DENIED
    assert config_wrap._pid_is_alive(999) is True


def test_kernel32_signatures_are_pinned_so_a_win64_handle_is_not_truncated():
    """ctypes defaults a foreign function's restype to c_int, which TRUNCATES
    the 64-bit HANDLE OpenProcess returns on Win64 — GetExitCodeProcess and
    CloseHandle then fail with ERROR_INVALID_HANDLE, the fail-safe fires, and
    every pid reads alive: crash recovery silently dead on the one platform
    this registry exists for.

    This asserts the configuration rather than the behaviour, because the
    fake kernel32 in the test above CANNOT catch this class of bug — a Python
    stand-in has no ABI, so its "handle" round-trips through any restype at
    all. Only a real Windows runner can prove the ABI; what is provable
    everywhere is that the signatures are still being pinned."""
    import ctypes
    import types

    kernel32 = types.SimpleNamespace(
        # SimpleNamespace stands in for a ctypes _FuncPtr: all that matters
        # here is that restype/argtypes assignment lands somewhere readable.
        OpenProcess=types.SimpleNamespace(),
        GetExitCodeProcess=types.SimpleNamespace(),
        CloseHandle=types.SimpleNamespace(),
    )
    assert config_wrap._configure_kernel32(kernel32) is kernel32

    # A pointer-width return type, never ctypes' default c_int.
    assert kernel32.OpenProcess.restype is ctypes.c_void_p
    assert kernel32.OpenProcess.argtypes == (ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32)
    # ...and the handle goes back IN as a pointer too, not as a truncated int.
    assert kernel32.GetExitCodeProcess.argtypes[0] is ctypes.c_void_p
    assert kernel32.CloseHandle.argtypes == (ctypes.c_void_p,)


def test_pid_is_alive_is_fail_safe_when_the_windows_api_cannot_be_reached(monkeypatch):
    """`restore_stale_backups()` runs at the top of every `distil wrap`, so an
    exception out of the liveness check doesn't degrade crash recovery — it
    stops the CLI from starting at all. ctypes raises AttributeError, not
    OSError, when `windll` is missing on a platform that is neither posix nor
    real Windows, so the catch has to be wider than OSError."""
    import ctypes
    import types

    monkeypatch.setattr(config_wrap.os, "name", "nt")

    def _boom(*a, **kw):
        raise AttributeError("no windll here")

    monkeypatch.setattr(
        ctypes,
        "windll",
        types.SimpleNamespace(kernel32=types.SimpleNamespace(OpenProcess=_boom)),
        raising=False,
    )
    assert config_wrap._pid_is_alive(999) is True


# ---------------------------------------------------------------------------
# Continue (`cn`) — flag strategy: nothing on disk but a throwaway temp file.
# ---------------------------------------------------------------------------


def test_continue_apply_writes_temp_config_and_cleans_up(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with config_wrap._continue_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv[0] == "--config"
        tmp_path = argv[1]
        text = open(tmp_path, encoding="utf-8").read()
        assert "apiBase: http://127.0.0.1:1234" in text
        assert "apiKey: sk-ant-test" in text
        assert "provider: anthropic" in text
    assert not __import__("os").path.exists(tmp_path), "temp config outlived the wrap"


def test_continue_apply_skips_without_a_credential(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with config_wrap._continue_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
    assert "never inventing a credential" in capsys.readouterr().out


def test_a_config_flag_preset_actually_carries_a_request_to_the_provider(tmp_path, monkeypatch):
    """Same end-to-end bar as the env-var presets: a fake `cn` that reads the
    generated --config file's apiBase and makes a real request through it."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from distil import proxy

    seen: list[str] = []

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(self.path)
            body = json.dumps(
                {"id": "m", "content": [{"type": "text", "text": "ok"}], "model": "m"}
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # noqa: ANN002
            pass

    monkeypatch.setenv("DISTIL_HOME", str(tmp_path))
    # upstream below is a local http:// test server, not api.anthropic.com, so
    # _family() falls back to "openai" — set the key that family actually reads.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    up_url = f"http://127.0.0.1:{server.server_address[1]}"

    # Stands in for `cn --config <path>`: reads the generated YAML's apiBase
    # line with plain string parsing (no yaml dependency needed here either —
    # the fixture only needs to prove the value distil wrote is the value the
    # child actually used).
    child = (
        "import json, sys, urllib.request\n"
        "cfg = open(sys.argv[sys.argv.index('--config') + 1]).read()\n"
        "base = next(l for l in cfg.splitlines() if 'apiBase:' in l).split('apiBase:')[1].strip()\n"
        "body = json.dumps({'model':'m','max_tokens':4,"
        "'messages':[{'role':'user','content':'hi'}]}).encode()\n"
        "req = urllib.request.Request(base + '/v1/messages', data=body,\n"
        "    headers={'content-type':'application/json'})\n"
        "urllib.request.urlopen(req, timeout=10).read()\n"
        "sys.exit(0)\n"
    )
    try:
        code = proxy.wrap_run(
            [sys.executable, "-c", child],
            upstream=up_url,
            env_var="ANTHROPIC_BASE_URL",  # unused by the fake `cn`; config_ctx does the routing
            record=False,
            config_ctx=config_wrap.CONFIG_PRESETS["cn"].apply,
        )
    finally:
        server.shutdown()

    assert code == 0, "the fake cn could not reach the proxy through the generated --config"
    assert seen, "the request never arrived upstream — config injection routed nothing"


# ---------------------------------------------------------------------------
# Factory Droid (`droid`) — overlay strategy: settings.local.json.
# ---------------------------------------------------------------------------


def test_droid_apply_creates_and_deletes_overlay_when_absent(tmp_path, monkeypatch):
    path = tmp_path / "settings.local.json"
    monkeypatch.setattr(config_wrap, "_factory_settings_path", lambda: path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    with config_wrap._droid_apply("https://api.openai.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
        doc = json.loads(path.read_text())
        [entry] = doc["customModels"]
        assert entry["baseUrl"] == "http://127.0.0.1:1234"
        assert entry["apiKey"] == "sk-oai-test"
        assert entry["provider"] == "generic-chat-completion-api"

    assert not path.exists(), "an overlay we created must not survive the wrap"
    assert not config_wrap._created_marker(path).exists()
    assert not config_wrap._backup_path(path).exists()


def test_droid_apply_merges_and_restores_when_present(tmp_path, monkeypatch):
    path = tmp_path / "settings.local.json"
    original = json.dumps(
        {"customModels": [{"model": "their-own", "baseUrl": "https://elsewhere"}]}
    )
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_factory_settings_path", lambda: path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    with config_wrap._droid_apply("https://api.openai.com", "http://127.0.0.1:1234"):
        doc = json.loads(path.read_text())
        ids = {m["model"] for m in doc["customModels"]}
        assert ids == {"their-own", "distil"}, "must ADD, not replace, the user's existing models"

    assert path.read_text() == original, "restore must be byte-for-byte, not a re-serialization"
    assert not config_wrap._backup_path(path).exists()


def test_droid_apply_skips_anthropic_family(tmp_path, monkeypatch, capsys):
    path = tmp_path / "settings.local.json"
    monkeypatch.setattr(config_wrap, "_factory_settings_path", lambda: path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    with config_wrap._droid_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
    assert not path.exists()
    assert "only the OpenAI-compatible provider type" in capsys.readouterr().out


def test_droid_apply_skips_without_a_credential(tmp_path, monkeypatch):
    path = tmp_path / "settings.local.json"
    monkeypatch.setattr(config_wrap, "_factory_settings_path", lambda: path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with config_wrap._droid_apply("https://api.openai.com", "http://127.0.0.1:1234"):
        pass
    assert not path.exists()


# ---------------------------------------------------------------------------
# Oh My Pi (`omp`) — patch strategy: models.yml, no flag, no overlay layer.
# ---------------------------------------------------------------------------


def test_omp_patch_creates_providers_section_when_file_absent():
    text = config_wrap._omp_patch(None, "  distil:\n    baseUrl: X\n")
    assert text.startswith("providers:\n  distil:\n")


def test_omp_patch_inserts_after_existing_providers_key():
    original = "providers:\n  spark:\n    baseUrl: http://elsewhere\n"
    fenced = "  distil:\n    baseUrl: X\n"
    text = config_wrap._omp_patch(original, fenced)
    assert (
        text == "providers:\n  distil:\n    baseUrl: X\n  spark:\n    baseUrl: http://elsewhere\n"
    )


def test_omp_patch_appends_providers_section_when_key_missing():
    original = "modelRoles:\n  default: spark/x\n"
    fenced = "  distil:\n    baseUrl: X\n"
    text = config_wrap._omp_patch(original, fenced)
    assert text == "modelRoles:\n  default: spark/x\nproviders:\n  distil:\n    baseUrl: X\n"


def test_omp_patch_replaces_its_own_block_instead_of_stacking_a_second():
    """Patching an already-patched models.yml must REPLACE distil's fenced
    block, not append another one: two blocks mean duplicate `distil:` keys
    under `providers:`, and one block too many for a single restore to undo."""
    original = "providers:\n  spark:\n    baseUrl: http://elsewhere\n"
    once = config_wrap._omp_patch(
        original, config_wrap._omp_fenced_block("anthropic", "http://a", "k")
    )
    twice = config_wrap._omp_patch(
        once, config_wrap._omp_fenced_block("anthropic", "http://b", "k")
    )

    assert twice.count(config_wrap._MARKER_BEGIN) == 1
    assert twice.count(config_wrap._MARKER_END) == 1
    assert "baseUrl: http://b" in twice and "baseUrl: http://a" not in twice
    assert "spark:" in twice, "the user's own provider must survive the re-patch"


def test_omp_apply_restores_exact_bytes_when_file_existed(tmp_path, monkeypatch):
    path = tmp_path / "models.yml"
    original = "providers:\n  spark:\n    baseUrl: http://elsewhere\n"
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._omp_apply("https://api.anthropic.com", "http://127.0.0.1:1234"):
        text = path.read_text()
        assert "distil:" in text and "spark:" in text
        assert config_wrap._MARKER_BEGIN in text

    assert path.read_text() == original
    assert not config_wrap._backup_path(path).exists()


def test_omp_apply_deletes_when_file_absent(tmp_path, monkeypatch):
    path = tmp_path / "models.yml"
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    with config_wrap._omp_apply("https://api.openai.com", "http://127.0.0.1:1234"):
        assert path.exists()
        assert "api: openai-completions" in path.read_text()

    assert not path.exists()
    assert not config_wrap._created_marker(path).exists()


def test_omp_apply_skips_without_a_credential(tmp_path, monkeypatch):
    path = tmp_path / "models.yml"
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with config_wrap._omp_apply("https://api.anthropic.com", "http://127.0.0.1:1234"):
        pass
    assert not path.exists()


# ---------------------------------------------------------------------------
# Crush (`crush`) — patch strategy: the legacy crush.json, no override layer.
# ---------------------------------------------------------------------------


def test_crush_apply_creates_and_deletes_when_absent(tmp_path, monkeypatch):
    path = tmp_path / "crush.json"
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
        doc = json.loads(path.read_text())
        entry = doc["providers"]["distil"]
        assert entry["base_url"] == "http://127.0.0.1:1234"
        assert entry["api_key"] == "sk-ant-test"
        assert entry["type"] == "anthropic"
        assert "models" not in entry, "no models array — discover_models defaults to true"

    assert not path.exists(), "a crush.json we created must not survive the wrap"
    assert not config_wrap._created_marker(path).exists()
    assert not config_wrap._backup_path(path).exists()


def test_crush_apply_merges_and_restores_when_present(tmp_path, monkeypatch):
    path = tmp_path / "crush.json"
    original = json.dumps({"providers": {"openai": {"id": "openai", "api_key": "$OPENAI_API_KEY"}}})
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    with config_wrap._crush_apply("https://api.openai.com", "http://127.0.0.1:1234"):
        doc = json.loads(path.read_text())
        assert set(doc["providers"]) == {"openai", "distil"}, "must ADD, not replace"
        assert doc["providers"]["distil"]["type"] == "openai"

    assert path.read_text() == original, "restore must be byte-for-byte, not a re-serialization"
    assert not config_wrap._backup_path(path).exists()


def test_crush_apply_skips_without_a_credential(tmp_path, monkeypatch):
    path = tmp_path / "crush.json"
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
    assert not path.exists()


def test_crush_apply_treats_unparseable_json_as_empty(tmp_path, monkeypatch):
    path = tmp_path / "crush.json"
    path.write_text("not json")
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1234"):
        doc = json.loads(path.read_text())
        assert list(doc["providers"]) == ["distil"]

    assert path.read_text() == "not json", "original garbage bytes are still restored exactly"


# ---------------------------------------------------------------------------
# 0600 + atomic writes — every write that can carry a credential.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
@pytest.mark.parametrize(
    ("preset_name", "path_attr", "upstream", "key_var"),
    [
        ("droid", "_factory_settings_path", "https://api.openai.com", "OPENAI_API_KEY"),
        ("omp", "_omp_models_path", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
        ("crush", "_crush_config_path", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    ],
)
def test_apply_creates_config_file_owner_only(
    tmp_path, monkeypatch, preset_name, path_attr, upstream, key_var
):
    path = tmp_path / "cfg"
    monkeypatch.setattr(config_wrap, path_attr, lambda: path)
    monkeypatch.setenv(key_var, "sk-test")

    with config_wrap.CONFIG_PRESETS[preset_name].apply(upstream, "http://127.0.0.1:1234"):
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode == 0o600, f"{preset_name} wrote {path} with a credential at mode {oct(mode)}"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
def test_apply_backup_of_a_preexisting_file_is_also_owner_only(tmp_path, monkeypatch):
    path = tmp_path / "models.yml"
    path.write_text("providers:\n  spark:\n    baseUrl: http://elsewhere\n")
    path.chmod(0o644)  # the user's own file, at the ordinary umask default
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._omp_apply("https://api.anthropic.com", "http://127.0.0.1:1234"):
        backup = config_wrap._backup_path(path)
        mode = stat.S_IMODE(backup.stat().st_mode)
        assert mode == 0o600, "the backup is a copy of the user's config and may carry its own keys"


def test_atomic_write_secure_leaves_original_untouched_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "target"
    path.write_bytes(b"original bytes")

    def _boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(config_wrap.os, "replace", _boom)
    with pytest.raises(OSError):
        config_wrap._atomic_write_secure(path, b"new bytes")

    assert path.read_bytes() == b"original bytes", "a failed replace must not touch the target"
    leftovers = list(tmp_path.iterdir())
    assert leftovers == [path], f"a temp file survived the failed write: {leftovers}"


def test_atomic_write_secure_round_trips_new_content(tmp_path):
    path = tmp_path / "target"
    config_wrap._atomic_write_secure(path, b"hello")
    assert path.read_bytes() == b"hello"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_write_secure_concurrent_writers_never_produce_a_mixed_file(tmp_path):
    """Regression: a STATIC temp name (``<name>.distil-tmp``) let two
    concurrent writers open/truncate the SAME temp file, so one's
    ``os.replace`` could publish the other's half-written bytes, or a stale
    temp could survive. A unique temp name per call (``tempfile.mkstemp``)
    makes that structurally impossible — the final file must be byte-exact
    to exactly one writer's payload, never a mix, and no temp survives
    either writer."""
    path = tmp_path / "target"
    payload_a = b"A" * 500_000
    payload_b = b"B" * 500_000
    start = threading.Barrier(2)
    errors: list[BaseException] = []

    def _write(data: bytes) -> None:
        start.wait()
        try:
            for _ in range(10):
                config_wrap._atomic_write_secure(path, data)
        except BaseException as exc:  # noqa: BLE001 — a collision must fail the test, not just warn
            errors.append(exc)

    t1 = threading.Thread(target=_write, args=(payload_a,))
    t2 = threading.Thread(target=_write, args=(payload_b,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"concurrent writers collided: {errors!r}"
    final = path.read_bytes()
    assert final in (payload_a, payload_b), (
        "the file must be one writer's whole payload, never a mix"
    )
    leftovers = [p for p in tmp_path.iterdir() if p != path]
    assert leftovers == [], f"a temp file survived concurrent writes: {leftovers}"


def test_atomic_write_secure_swaps_through_the_shared_retrying_replace(tmp_path, monkeypatch):
    """The Windows retry lives in `_filelock.replace_retrying`, not here.

    Behaviour is covered once, in tests/test_filelock.py. What this call site owes is that
    it routes through the shared helper rather than calling `os.replace` itself — the
    whole point of moving it was that a fix in one atomic writer left the other two
    broken."""
    seen: list[tuple] = []
    real = _filelock.replace_retrying

    def spy(src, dst):
        seen.append((Path(src).name, Path(dst).name))
        return real(src, dst)

    monkeypatch.setattr(_filelock, "replace_retrying", spy)
    path = tmp_path / "target"
    config_wrap._atomic_write_secure(path, b"hello")

    assert path.read_bytes() == b"hello"
    assert [d for _s, d in seen] == ["target"], "the swap bypassed _filelock.replace_retrying"


def test_config_survives_the_wrapped_child_being_killed(tmp_path, monkeypatch):
    """The wrap process itself keeps running when the CHILD dies by signal —
    proxy.wrap_run's finally block (which __exit__s the config context
    manager) must still run, restoring the config exactly as apply/restore
    do on a clean exit. Runs on Windows too, not skipped: SIGKILL doesn't
    exist there, and os.kill(pid, SIGTERM) maps to TerminateProcess(handle,
    SIGTERM) — a positive exit code, not POSIX's negative-signal convention
    — so the assertion branches on platform instead of assuming one."""
    import signal

    from distil import proxy

    path = tmp_path / "models.yml"
    original = "providers:\n  spark:\n    baseUrl: http://elsewhere\n"
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    code = proxy.wrap_run(
        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"],
        record=False,
        config_ctx=config_wrap.CONFIG_PRESETS["omp"].apply,
    )
    if sys.platform == "win32":
        assert code != 0, "a terminated child must not report a clean exit"
    else:
        assert code == -signal.SIGTERM
    assert path.read_text() == original, "child crash left the injected provider block behind"
    assert not config_wrap._backup_path(path).exists()


# ---------------------------------------------------------------------------
# Idempotence — every strategy that touches a real config file. `cn` is absent
# on purpose: it renders a fresh self-contained temp config per invocation and
# never re-patches anything, so there is nothing to be idempotent about.
# ---------------------------------------------------------------------------


class _PatchTarget(NamedTuple):
    path_attr: str  # the module attribute naming the real config path
    filename: str
    upstream: str
    key_var: str
    original: str
    theirs: str  # a substring of the user's own config that must survive
    ours: str  # the substring that marks exactly ONE distil entry


_PATCH_TARGETS = {
    "droid": _PatchTarget(
        "_factory_settings_path",
        "settings.local.json",
        "https://api.openai.com",
        "OPENAI_API_KEY",
        '{"customModels": [{"model": "their-own"}]}',
        "their-own",
        '"model": "distil"',
    ),
    "omp": _PatchTarget(
        "_omp_models_path",
        "models.yml",
        "https://api.anthropic.com",
        "ANTHROPIC_API_KEY",
        "providers:\n  spark:\n    baseUrl: http://elsewhere\n",
        "spark:",
        config_wrap._MARKER_BEGIN,
    ),
    "crush": _PatchTarget(
        "_crush_config_path",
        "crush.json",
        "https://api.anthropic.com",
        "ANTHROPIC_API_KEY",
        '{"providers": {"spark": {"id": "spark"}}}',
        '"spark"',
        '"id": "distil"',
    ),
}


def test_two_sessions_in_one_process_never_share_a_registry_entry(tmp_path, monkeypatch):
    """Registry entries used to be named `<pid>.<time.monotonic_ns()>`, which
    assumes the clock advances between two claims. It does not on Windows:
    3.12's monotonic clock there ticks about every 15.6ms, so two sessions
    starting inside one tick got the SAME filename — the second's `touch()`
    landed on the first's entry, and whichever exited first unlinked the only
    entry, concluded it was the last session, and restored the config out from
    under its live sibling. Windows CI saw it as a *missing* distil entry after
    the inner session exited; on a fast clock it never reproduces at all.

    The name now comes from the filesystem, so the clock installed here — one
    that never moves — cannot collide.

    Exercised against `_claim_session` directly rather than through two nested
    `preset.apply` blocks, because a second LIVE wrap of one config is refused
    outright now (see ConfigTargetBusy). The naming property still has to hold:
    `_release_session` and `restore_stale_backups` both decide who is left by
    enumerating these entries, and a claim that silently lands on someone
    else's filename would corrupt that count wherever two claims do coexist."""
    monkeypatch.setattr(time, "monotonic_ns", lambda: 1_000)
    path = tmp_path / "crush.json"
    path.write_text('{"providers": {"spark": {"id": "spark"}}}')

    registry_a, id_a = config_wrap._claim_session(path)
    registry_b, id_b = config_wrap._claim_session(path)
    assert registry_a == registry_b
    assert id_a != id_b, "two claims inside one clock tick collided on a single entry"
    assert len(list(config_wrap._registry_dir(path).iterdir())) == 2

    assert config_wrap._release_session(registry_a, id_a) is False, "b is still registered"
    assert config_wrap._release_session(registry_b, id_b) is True, "b is the last one out"
    assert not config_wrap._registry_dir(path).exists()


@pytest.mark.parametrize("tool", sorted(_PATCH_TARGETS))
def test_patching_an_already_patched_config_never_appends_a_second_entry(
    tool, tmp_path, monkeypatch
):
    """A config can legitimately arrive already carrying a `distil` entry — a
    crash killed the session that wrote it before its restore ran — and the
    next patch must REPLACE it. Appending a second entry survives the restore
    (only one can be undone) and, for the YAML splice, writes a duplicate key.
    droid drops-and-re-appends its customModels entry and crush assigns a dict
    key, so both were already safe; omp appended.

    Sequential rather than nested: two live wraps of one config are refused
    now, so the surviving way to meet an already-patched file is the crash,
    reproduced here by writing the patched bytes back after the session that
    produced them has exited."""
    target = _PATCH_TARGETS[tool]
    path = tmp_path / target.filename
    # write_bytes, not write_text: text mode translates "\n" into "\r\n" on
    # Windows, so the fixture this test reasons about would differ by platform.
    path.write_bytes(target.original.encode())
    monkeypatch.setattr(config_wrap, target.path_attr, lambda: path)
    monkeypatch.setenv(target.key_var, "sk-test")
    preset = config_wrap.CONFIG_PRESETS[tool]

    with preset.apply(target.upstream, "http://a"):
        leftover = path.read_bytes()
    path.write_bytes(leftover)  # what a `kill -9` before the restore leaves behind

    with preset.apply(target.upstream, "http://b"):  # patches over that leftover
        text = path.read_text()
        assert text.count(target.ours) == 1, f"a second distil entry was appended:\n{text}"
        assert target.theirs in text, "the user's own entry must survive the re-patch"

    # Bytes on BOTH sides. `read_text()` decodes with universal newlines, so it
    # silently folds CRLF to LF; comparing that against raw bytes fails on any
    # file with Windows line endings, which is how this surfaced as a
    # whitespace-only diff on the Windows gate and nowhere else. The contract
    # being asserted is byte-exact restore, so the assertion must be in bytes.
    assert path.read_bytes() == leftover, (
        "this session's backup was the file as it found it — leftover and all"
    )
    assert not config_wrap._backup_path(path).exists()
    assert not config_wrap._registry_dir(path).exists()


@pytest.mark.parametrize("tool", sorted(_PATCH_TARGETS))
def test_a_crlf_config_is_restored_byte_for_byte(tool, tmp_path, monkeypatch):
    """Line endings are part of "byte-exact", and only Windows CI ever noticed.

    Restore copies the backup's bytes verbatim, so what this really pins is
    that the BACKUP captured the file as it was — CRLF and all — rather than a
    re-serialization of it. Exercised on whatever platform this is, instead of
    waiting for the Windows runner to report it in whitespace markers.

    What a patched file looks like mid-session is a separate question with a
    per-renderer answer, and is covered for the text splice below; the two JSON
    renderers legitimately reformat, since they rebuild the document."""
    target = _PATCH_TARGETS[tool]
    path = tmp_path / target.filename
    crlf = target.original.replace("\n", "\r\n").encode()
    path.write_bytes(crlf)
    monkeypatch.setattr(config_wrap, target.path_attr, lambda: path)
    monkeypatch.setenv(target.key_var, "sk-test")

    with config_wrap.CONFIG_PRESETS[tool].apply(target.upstream, "http://a"):
        assert target.ours.encode() in path.read_bytes(), "the patch did not land"
        assert config_wrap._backup_path(path).read_bytes() == crlf, (
            "the backup must hold the file's original bytes, line endings included"
        )

    assert path.read_bytes() == crlf, "restore converted the user's line endings"


def test_the_yaml_splice_keeps_the_users_crlf_lines_while_patched(tmp_path, monkeypatch):
    """Oh My Pi's renderer is a text splice, not a re-serialization: it decodes
    the file, inserts a marker-fenced block, and re-encodes. So unlike the JSON
    renderers it must hand the user's own lines back unchanged — a normalizing
    pass (or a rebuild from `splitlines()`) would rewrite every line in a CRLF
    file, and Oh My Pi would be reading a wholly rewritten config for the
    length of the session even though the restore afterwards looked clean.

    Restore alone cannot catch that, because restore copies the backup verbatim
    whatever the renderer did in between — which is why this asserts on the
    patched bytes rather than the restored ones."""
    target = _PATCH_TARGETS["omp"]
    path = tmp_path / target.filename
    crlf = target.original.replace("\n", "\r\n").encode()
    path.write_bytes(crlf)
    monkeypatch.setattr(config_wrap, target.path_attr, lambda: path)
    monkeypatch.setenv(target.key_var, "sk-test")

    with config_wrap.CONFIG_PRESETS["omp"].apply(target.upstream, "http://a"):
        patched = path.read_bytes()
        for line in crlf.split(b"\r\n"):
            if line:
                assert line + b"\r\n" in patched, (
                    f"the splice rewrote the user's line ending on {line!r}"
                )


def test_wrapping_leaves_only_the_lock_sidecar_beside_the_config(tmp_path, monkeypatch):
    """Undo is byte-exact and the registry directory is gone; the lock sidecar stays.

    It has to. A `_filelock` sidecar cannot be unlinked — deleting the file a waiter has
    already opened lets a third process create a fresh one and hold the "same" lock at
    the same time — so "clean it up when the registry empties" would trade a cosmetic
    problem for a correctness one. One empty file per wrapped config, reused forever.
    """
    home = tmp_path / "distil-home"
    cfg_dir = tmp_path / "agent-config"
    cfg_dir.mkdir()
    monkeypatch.setenv("DISTIL_HOME", str(home))
    path = cfg_dir / "crush.json"
    original = '{"providers": {"spark": {"id": "spark"}}}'
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap.CONFIG_PRESETS["crush"].apply("https://api.anthropic.com", "http://a"):
        assert '"id": "distil"' in path.read_text(), "the wrap did not take — fixture is stale"

    assert path.read_text() == original
    assert not config_wrap._registry_dir(path).exists(), "the registry dir must be removed"
    leftovers = sorted(p.name for p in cfg_dir.iterdir())
    assert leftovers == ["crush.json", "crush.json.distil-sessions.lock"], (
        f"distil left unexpected files behind: {leftovers}"
    )


def test_the_session_lock_does_not_depend_on_distil_home(tmp_path, monkeypatch):
    """The lock must be a pure function of the config path.

    It was keyed under DISTIL_HOME for one commit, which meant two `distil wrap`
    processes started with different DISTIL_HOME values — different installs, a test
    harness, a user who moved it — took two DIFFERENT locks over the SAME config. The
    lock then serialised nothing, and the release-vs-claim race it exists to close
    reopened: one session restores the original while the other has already claimed and
    written its own config over it.
    """
    path = tmp_path / "agent" / "crush.json"
    path.parent.mkdir()
    path.write_text("{}")

    monkeypatch.setenv("DISTIL_HOME", str(tmp_path / "home-a"))
    first = config_wrap._lock_anchor(path)
    monkeypatch.setenv("DISTIL_HOME", str(tmp_path / "home-b"))
    second = config_wrap._lock_anchor(path)
    monkeypatch.delenv("DISTIL_HOME", raising=False)
    third = config_wrap._lock_anchor(path)

    assert first == second == third, "two DISTIL_HOMEs chose two locks for one config"
    assert tmp_path / "home-a" not in first.parents
    # A sibling of the registry directory, never inside it: removing the registry on the
    # last release must not remove the lock out from under a waiter.
    assert first.parent == config_wrap._registry_dir(path).parent
    assert config_wrap._registry_dir(path) not in first.parents


def test_the_session_lock_actually_excludes_a_second_holder(tmp_path, monkeypatch):
    """The property the anchor exists for, exercised rather than asserted about.

    Paired with the anchor test above — that one proves two DISTIL_HOMEs pick the same
    lock file, this one proves that lock file excludes. `flock` is per open file
    description, so two separate `open()` calls contend whether they are in one process
    or two."""
    path = tmp_path / "agent" / "crush.json"
    path.parent.mkdir()
    path.write_text("{}")
    monkeypatch.setenv("DISTIL_HOME", str(tmp_path / "home-a"))

    inside = 0
    overlaps = 0
    counter = threading.Lock()
    start = threading.Barrier(2)

    def _hold() -> None:
        nonlocal inside, overlaps
        start.wait()
        for _ in range(20):
            with config_wrap._session_lock(path):
                with counter:
                    inside += 1
                    if inside > 1:
                        overlaps += 1
                time.sleep(0.001)
                with counter:
                    inside -= 1

    threads = [threading.Thread(target=_hold) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert overlaps == 0, "two holders were inside one config's session lock at once"


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------


def _dead_pid() -> int:
    """A pid that provably isn't in use: spawned, exited, and reaped."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_a_crash_between_the_claim_and_the_backup_does_not_strand_the_injection(
    tmp_path, monkeypatch
):
    """The blocking defect. "Do I create the backup?" used to be answered by
    "was the session registry empty?", and the backup was written after the
    claim. A SIGKILL in that window left a registry holding one dead entry, so
    the NEXT `distil wrap` computed is_first=False, wrote no backup, and
    patched the real config anyway — the injected block was then permanent,
    with nothing on disk able to undo it. That crash is reproduced exactly
    here: a dead pid registered against the path, no backup, no sentinel."""
    path = tmp_path / "models.yml"
    original = "providers:\n  spark:\n    baseUrl: http://elsewhere\n"
    path.write_text(original)
    registry_dir = config_wrap._registry_dir(path)
    registry_dir.mkdir()
    (registry_dir / f"{_dead_pid()}.1").touch()  # claimed, then killed before backing up
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._omp_apply("https://api.anthropic.com", "http://127.0.0.1:1234"):
        assert config_wrap._MARKER_BEGIN in path.read_text(), "nothing was injected at all"
        assert config_wrap._backup_path(path).read_text() == original, (
            "a dead session's claim must not stand in for a backup that was never written"
        )

    assert path.read_text() == original, "the injected block outlived the session"
    assert not config_wrap._backup_path(path).exists()
    assert not registry_dir.exists()


def test_restore_stale_backups_restores_a_leftover_backup(tmp_path, monkeypatch):
    path = tmp_path / "models.yml"
    path.write_text(
        "providers:\n  distil:\n    baseUrl: X\n"
    )  # what a crash mid-session left behind
    config_wrap._backup_path(path).write_text("providers:\n  spark: {}\n")  # the real original
    monkeypatch.setattr(config_wrap, "CONFIG_PRESETS", {"omp": config_wrap.CONFIG_PRESETS["omp"]})
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)

    config_wrap.restore_stale_backups()

    assert path.read_text() == "providers:\n  spark: {}\n"
    assert not config_wrap._backup_path(path).exists()


def test_restore_stale_backups_deletes_a_leftover_created_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.local.json"
    path.write_text('{"customModels": [{"model": "distil"}]}')  # a crash left this behind
    config_wrap._created_marker(path).touch()
    monkeypatch.setattr(
        config_wrap, "CONFIG_PRESETS", {"droid": config_wrap.CONFIG_PRESETS["droid"]}
    )
    monkeypatch.setattr(config_wrap, "_factory_settings_path", lambda: path)

    config_wrap.restore_stale_backups()

    assert not path.exists()
    assert not config_wrap._created_marker(path).exists()


def test_restore_stale_backups_is_a_silent_no_op_when_nothing_is_stale(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: tmp_path / "models.yml")
    monkeypatch.setattr(
        config_wrap, "_factory_settings_path", lambda: tmp_path / "settings.local.json"
    )
    config_wrap.restore_stale_backups()
    assert capsys.readouterr().out == ""


def test_restore_stale_backups_reclaims_a_registrant_from_a_dead_pid(tmp_path, monkeypatch):
    """A sentinel isn't proof of a crash by itself — but one whose recorded
    owner is verifiably dead is exactly the crash-leftover case restore_stale
    _backups exists for."""
    path = tmp_path / "models.yml"
    path.write_text("providers:\n  distil:\n    baseUrl: X\n")  # what the dead session left
    config_wrap._backup_path(path).write_text("providers:\n  spark: {}\n")  # the real original
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()  # reaped: this pid is now provably not in use
    registry_dir = config_wrap._registry_dir(path)
    registry_dir.mkdir()
    (registry_dir / f"{proc.pid}.1").touch()
    monkeypatch.setattr(config_wrap, "CONFIG_PRESETS", {"omp": config_wrap.CONFIG_PRESETS["omp"]})
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)

    config_wrap.restore_stale_backups()

    assert path.read_text() == "providers:\n  spark: {}\n"
    assert not config_wrap._backup_path(path).exists()
    assert not registry_dir.exists()


def test_restore_stale_backups_clears_a_registry_a_crash_left_without_a_backup(
    tmp_path, monkeypatch, capsys
):
    """Every registrant dead and NO backup or sentinel beside the config: the
    backup is written before the patch, so nothing was ever patched and there
    is nothing to restore — but the registry directory is a dead session's
    bookkeeping and must not be left behind claiming the path. The config
    itself is not touched, and nothing is reported (nothing was repaired)."""
    path = tmp_path / "models.yml"
    original = "providers:\n  spark: {}\n"
    path.write_text(original)
    registry_dir = config_wrap._registry_dir(path)
    registry_dir.mkdir()
    (registry_dir / f"{_dead_pid()}.1").touch()
    monkeypatch.setattr(config_wrap, "CONFIG_PRESETS", {"omp": config_wrap.CONFIG_PRESETS["omp"]})
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)

    config_wrap.restore_stale_backups()

    assert not registry_dir.exists(), "a dead session's registry kept the path claimed forever"
    assert path.read_text() == original, "there was nothing to restore — leave the config alone"
    assert capsys.readouterr().out == "", "nothing was repaired, so nothing to report"

    # ...and the same sweep must still leave a LIVE registrant's claim alone.
    registry_dir.mkdir()
    mine = registry_dir / f"{os.getpid()}.1"
    mine.touch()
    config_wrap.restore_stale_backups()
    assert mine.exists(), "a live session's claim was swept"


def test_restore_stale_backups_never_blocks_a_wrap_over_old_cleanup(tmp_path, monkeypatch):
    """This is the first thing `distil wrap` does. A registry left in a shape
    the sweep can't handle — by an older distil, a half-finished manual
    cleanup, a filesystem answering something unexpected — must degrade to
    "no crash recovery this run", never to a CLI that won't start."""
    path = tmp_path / "models.yml"
    path.write_text("providers:\n  spark: {}\n")
    config_wrap._registry_dir(path).mkdir()
    monkeypatch.setattr(config_wrap, "CONFIG_PRESETS", {"omp": config_wrap.CONFIG_PRESETS["omp"]})
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)

    def _boom(_registry_dir):
        raise RuntimeError("registry is in a shape we've never seen")

    monkeypatch.setattr(config_wrap, "_prune_dead_registrants", _boom)

    config_wrap.restore_stale_backups()  # must not raise


def test_restore_stale_backups_does_not_reclaim_a_live_pid(tmp_path, monkeypatch):
    """The exact scenario the fix targets: a second, unrelated `distil wrap`
    invocation must not restore a config a LIVE sibling session still owns,
    even though a backup/sentinel is sitting right there."""
    path = tmp_path / "models.yml"
    injected = "providers:\n  distil:\n    baseUrl: X\n"
    path.write_text(injected)
    config_wrap._backup_path(path).write_text("providers:\n  spark: {}\n")
    registry_dir = config_wrap._registry_dir(path)
    registry_dir.mkdir()
    my_entry = registry_dir / f"{os.getpid()}.1"  # this test process — definitely alive
    my_entry.touch()
    monkeypatch.setattr(config_wrap, "CONFIG_PRESETS", {"omp": config_wrap.CONFIG_PRESETS["omp"]})
    monkeypatch.setattr(config_wrap, "_omp_models_path", lambda: path)

    config_wrap.restore_stale_backups()

    assert path.read_text() == injected, "a live session's config must not be touched"
    assert config_wrap._backup_path(path).exists()
    assert my_entry.exists()


def test_overlapping_sessions_on_the_same_config_restore_to_the_true_original(
    tmp_path, monkeypatch
):
    """Two `distil wrap` sessions can no longer overlap on one config at all —
    B is refused — and A must be completely undisturbed by the attempt.

    This used to assert that both sessions restored the true pre-either-session
    bytes whichever exited first, and the ownership registry does still deliver
    that. What it could never deliver is a config that names two proxies: B's
    patch repointed A's agent at B's port, so A's traffic ran through B's
    session and whichever survived the other was left aimed at a dead one. The
    property worth keeping is the one below: the refusal costs A nothing, and
    A's own restore is still byte-exact."""
    path = tmp_path / "crush.json"
    true_original = '{"providers": {"spark": {"id": "spark"}}}'
    path.write_text(true_original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    gen_a = config_wrap.CONFIG_PRESETS["crush"].apply("https://api.anthropic.com", "http://a")
    gen_a.__enter__()
    patched_by_a = path.read_bytes()
    assert json.loads(patched_by_a)["providers"]["distil"]["base_url"] == "http://a"

    gen_b = config_wrap.CONFIG_PRESETS["crush"].apply("https://api.anthropic.com", "http://b")
    with pytest.raises(config_wrap.ConfigTargetBusy):
        gen_b.__enter__()
    assert path.read_bytes() == patched_by_a, "the refused session repointed A's config"
    assert config_wrap._backup_path(path).read_text() == true_original, (
        "the refused session must not have touched the shared backup either"
    )

    gen_a.__exit__(None, None, None)
    assert path.read_text() == true_original
    assert not config_wrap._backup_path(path).exists()
    assert not config_wrap._registry_dir(path).exists()


def test_session_lock_serializes_a_release_against_a_concurrent_claim(tmp_path):
    """Regression for the exact race `_session_lock` exists to close: A is the
    last live session and has already decided it must restore; B claims fresh
    before A's restore actually lands, and that restore then silently clobbers
    B's brand-new config. A is parked in exactly that window on purpose while
    B races to claim.

    Both threads are JOINED before anything is asserted, and what's asserted
    is the property rather than a fixed event ordering measured at a fixed
    instant: an earlier version pinned `order` while B was still legitimately
    blocked, which on Windows recorded only A's two events and failed — the
    lock doing its job, scored as a bug (msvcrt's LK_LOCK retries on a ~1s
    cadence, so B lands about a second later, not microseconds). Remove the
    lock and both assertions below still fail: B writes its config inside A's
    window, and A's restore overwrites it."""
    path = tmp_path / "crush.json"
    path.write_text("true original")
    config_wrap._backup_path(path).write_text("true original")
    registry_dir = config_wrap._registry_dir(path)
    registry_dir.mkdir()
    (registry_dir / "111.1").touch()  # A is the sole, about-to-release registrant

    order: list[str] = []
    a_in_the_restore_window = threading.Event()
    let_a_continue = threading.Event()
    errors: list[BaseException] = []

    def _release_a() -> None:
        # The caller-side shape of every preset's `finally`: release, then (if
        # last) restore — with the pause in the window between the two.
        try:
            with config_wrap._session_lock(path):
                last = config_wrap._release_session(registry_dir, "111.1")
                a_in_the_restore_window.set()
                let_a_continue.wait(timeout=30)
                if last:
                    path.write_text(config_wrap._backup_path(path).read_text())
                    order.append("a_restored")
        except BaseException as exc:  # noqa: BLE001 — a thread failure must fail the test
            errors.append(exc)

    def _claim_b() -> None:
        try:
            assert a_in_the_restore_window.wait(timeout=30), "A never reached the race window"
            with config_wrap._session_lock(path):
                order.append("b_claimed")
                config_wrap._claim_session(path)
                path.write_text("b's fresh config")
        except BaseException as exc:  # noqa: BLE001 — a thread failure must fail the test
            errors.append(exc)

    t_a = threading.Thread(target=_release_a)
    t_b = threading.Thread(target=_claim_b)
    t_a.start()
    t_b.start()
    assert a_in_the_restore_window.wait(timeout=30), "A never reached the race window"
    time.sleep(0.05)  # give B a real chance to try (and correctly fail) to jump the lock
    let_a_continue.set()
    t_a.join(timeout=60)
    t_b.join(timeout=60)

    assert not t_a.is_alive() and not t_b.is_alive(), "a thread never finished — lock deadlock?"
    assert not errors, f"a thread raised: {errors!r}"
    assert order == ["a_restored", "b_claimed"], (
        "B's claim must not straddle A's release-and-restore — it must fully follow it"
    )
    assert path.read_text() == "b's fresh config", "A's restore must not clobber B's fresh config"


# ---------------------------------------------------------------------------
# cmd_wrap wiring: a config-file command resolves a preset and passes it through.
# ---------------------------------------------------------------------------


def test_cmd_wrap_resolves_config_preset_for_droid(monkeypatch, capsys):
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    captured: dict = {}

    def fake(cmd, *, config_ctx=None, **kw):
        captured["config_ctx"] = config_ctx
        captured["cmd"] = cmd
        return 0

    monkeypatch.setattr("distil.proxy.wrap_run", fake)
    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    rc = cmd_wrap(_ns(command=["droid"]))
    assert rc == 0
    assert captured["config_ctx"] is config_wrap.CONFIG_PRESETS["droid"].apply
    assert "Factory Droid" in capsys.readouterr().out


def test_cmd_wrap_gives_droid_its_own_default_upstream_and_it_actually_writes(
    tmp_path, monkeypatch
):
    """A bare `distil wrap -- droid` used to inherit cmd_wrap's hardcoded
    Anthropic default upstream — which _droid_apply silently no-ops against,
    since it only fires for an OpenAI-shaped upstream — so the one-word
    preset injected nothing. Exercises the FULL cmd_wrap path, not a direct
    _droid_apply call, and proves the config actually gets written."""
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    captured: dict = {}

    def fake(cmd, *, config_ctx=None, upstream=None, **kw):
        captured["config_ctx"] = config_ctx
        captured["upstream"] = upstream
        return 0

    monkeypatch.setattr("distil.proxy.wrap_run", fake)
    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    path = tmp_path / "settings.local.json"
    monkeypatch.setattr(config_wrap, "_factory_settings_path", lambda: path)

    rc = cmd_wrap(_ns(command=["droid"]))
    assert rc == 0
    assert captured["upstream"] == "https://api.openai.com"

    with captured["config_ctx"](captured["upstream"], "http://127.0.0.1:9"):
        assert path.exists(), "droid's own default upstream must let _droid_apply actually write"
        doc = json.loads(path.read_text())
        assert any(m.get("model") == "distil" for m in doc["customModels"])
    assert not path.exists()  # restored (created-from-nothing) on exit


def test_cmd_wrap_leaves_config_ctx_none_for_a_normal_preset(monkeypatch):
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    captured: dict = {}

    def fake(cmd, *, config_ctx=None, **kw):
        captured["config_ctx"] = config_ctx
        return 0

    monkeypatch.setattr("distil.proxy.wrap_run", fake)
    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    rc = cmd_wrap(_ns(command=["claude"]))
    assert rc == 0
    assert captured["config_ctx"] is None


# ---------------------------------------------------------------------------
# Cline CLI (`cline`) — patch strategy: ~/.cline/data/settings/providers.json.
#
# Cline was declined as a target on the grounds that its schema was not
# published. It is — in cline/cline's own zod types and a committed fixture of
# this exact file — so these hold the preset to the same bar every other one
# meets: the entry Cline would actually load, and byte-exact restore.
# ---------------------------------------------------------------------------


def test_cline_apply_creates_and_deletes_when_absent(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "providers.json"
    path.parent.mkdir()
    monkeypatch.setattr(config_wrap, "_cline_providers_path", lambda *a: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._cline_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
        doc = json.loads(path.read_text())
        assert doc["version"] == 1, "the schema pins version to the literal 1"
        entry = doc["providers"]["distil"]
        assert entry["settings"]["baseUrl"] == "http://127.0.0.1:1234"
        assert entry["settings"]["apiKey"] == "sk-ant-test"
        assert entry["settings"]["protocol"] == "anthropic"
        assert entry["tokenSource"] == "manual"
        # Required by StoredProviderSettingsEntrySchema (z.string().datetime()).
        # Omitting it would make Cline reject the whole file, the user's own
        # providers included.
        assert entry["updatedAt"].endswith("Z") and "T" in entry["updatedAt"]
        assert doc["lastUsedProvider"] == "distil", "present but unselected routes nothing"

    assert not path.exists(), "a providers.json we created must not survive the wrap"
    assert not config_wrap._created_marker(path).exists()
    assert not config_wrap._backup_path(path).exists()


def test_cline_apply_merges_and_restores_when_present(tmp_path, monkeypatch):
    path = tmp_path / "providers.json"
    original = json.dumps(
        {
            "version": 1,
            "lastUsedProvider": "cline",
            "providers": {"cline": {"settings": {"provider": "cline"}}},
        }
    )
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_cline_providers_path", lambda *a: path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")

    with config_wrap._cline_apply("https://api.openai.com", "http://127.0.0.1:1234"):
        doc = json.loads(path.read_text())
        assert set(doc["providers"]) == {"cline", "distil"}, "must ADD, not replace"
        assert doc["providers"]["distil"]["settings"]["client"] == "openai-compatible"

    assert path.read_text() == original, "restore must be byte-for-byte, not a re-serialization"
    assert not config_wrap._backup_path(path).exists()


def test_cline_apply_is_idempotent(tmp_path, monkeypatch):
    """A `distil` entry left behind by a killed session is replaced, not stacked.

    Sequential, not nested: two live sessions on one config are refused now (see
    the ConfigTargetBusy tests below), so the case idempotency actually has to
    survive is a wrap starting against a config that still carries the previous
    session's entry."""
    path = tmp_path / "providers.json"
    monkeypatch.setattr(config_wrap, "_cline_providers_path", lambda *a: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._cline_apply("https://api.anthropic.com", "http://127.0.0.1:1"):
        leftover = path.read_bytes()
    path.write_bytes(leftover)  # as a `kill -9` before the restore would leave it

    with config_wrap._cline_apply("https://api.anthropic.com", "http://127.0.0.1:2"):
        doc = json.loads(path.read_text())
        assert list(doc["providers"]) == ["distil"], "must replace, not stack"
        assert doc["providers"]["distil"]["settings"]["baseUrl"] == "http://127.0.0.1:2"


def test_cline_apply_skips_without_a_credential(tmp_path, monkeypatch):
    path = tmp_path / "providers.json"
    monkeypatch.setattr(config_wrap, "_cline_providers_path", lambda *a: path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with config_wrap._cline_apply("https://api.anthropic.com", "http://127.0.0.1:1234") as argv:
        assert argv == []
    assert not path.exists()


def test_cline_path_follows_its_documented_data_dir_override(tmp_path, monkeypatch):
    """CLINE_DATA_DIR replaces ~/.cline/data wholesale. Ignoring it would write
    a patch to a file that user's CLI never reads — a wrap reporting success
    while routing nothing, which is the failure this module exists to avoid."""
    monkeypatch.setenv("CLINE_DATA_DIR", str(tmp_path / "elsewhere"))
    assert (
        config_wrap._cline_providers_path()
        == tmp_path / "elsewhere" / "settings" / "providers.json"
    )
    monkeypatch.delenv("CLINE_DATA_DIR")
    assert config_wrap._cline_providers_path().parts[-4:] == (
        ".cline",
        "data",
        "settings",
        "providers.json",
    )


def test_cmd_wrap_resolves_the_cline_config_preset(monkeypatch):
    """Reaches cmd_wrap by argv[0], the same path droid/crush take."""
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    for cmd in ("cline",):
        captured: dict = {}

        def fake(command, *, config_ctx=None, **kw):
            captured["config_ctx"] = config_ctx
            return 0

        monkeypatch.setattr("distil.proxy.wrap_run", fake)
        assert cmd_wrap(_ns(command=[cmd])) == 0
        assert captured["config_ctx"] is config_wrap.CONFIG_PRESETS[cmd].apply


def test_cline_apply_treats_unparseable_json_as_empty(tmp_path, monkeypatch):
    """Cline would reject a providers.json it cannot parse too, so the patch
    starts from empty rather than aborting the wrap — and the original bytes
    still come back untouched."""
    path = tmp_path / "providers.json"
    path.write_text("not json")
    monkeypatch.setattr(config_wrap, "_cline_providers_path", lambda *a: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._cline_apply("https://api.anthropic.com", "http://127.0.0.1:1234"):
        assert list(json.loads(path.read_text())["providers"]) == ["distil"]

    assert path.read_text() == "not json", "original garbage bytes are still restored exactly"


# ---------------------------------------------------------------------------
# A second LIVE wrap of the same config target is refused.
#
# The registry made the shared backup safe; it never made the patch safe. Every
# preset writes the same active provider entry pointing at its OWN proxy port,
# and one file cannot name two ports — so the second session used to silently
# repoint the first session's agent at its proxy, and whichever outlived the
# other was left aimed at a dead port. These hold the refusal to the three
# things that matter: sequential wraps still work, a live one blocks, and a
# dead one does not.
# ---------------------------------------------------------------------------


def test_two_sequential_wraps_of_one_config_both_work(tmp_path, monkeypatch):
    """The refusal must not turn into 'you may only ever wrap this once'."""
    path = tmp_path / "crush.json"
    original = json.dumps({"providers": {"openai": {"id": "openai"}}})
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    for port in ("1", "2"):
        with config_wrap._crush_apply("https://api.anthropic.com", f"http://127.0.0.1:{port}"):
            doc = json.loads(path.read_text())
            assert doc["providers"]["distil"]["base_url"] == f"http://127.0.0.1:{port}"
        assert path.read_text() == original, "each session restores before the next starts"


def test_a_second_live_wrap_is_refused_and_changes_nothing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "crush.json"
    original = json.dumps({"providers": {"openai": {"id": "openai"}}})
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1"):
        first = path.read_bytes()
        with pytest.raises(config_wrap.ConfigTargetBusy) as excinfo:
            with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:2"):
                pass
        assert excinfo.value.pid == os.getpid(), "must carry who holds it"
        assert excinfo.value.path == path, "...and which file"
        assert path.read_bytes() == first, (
            "the refused session must not have touched the live session's config"
        )
        # This module never prints the refusal; it raises and lets the caller
        # render it, so that the CLI's pre-check and its except handler cannot
        # both put the same seven-line message on screen.
        captured = capsys.readouterr()
        assert "distil default" not in captured.err + captured.out

    assert path.read_text() == original, "the holder still restores cleanly afterwards"


def test_busy_message_names_the_holder_and_the_way_out():
    """The refusal's content, asserted where it is now produced rather than
    where it used to be printed."""
    rendered = config_wrap.busy_message(Path("/tmp/crush.json"), 4242)
    assert str(Path("/tmp/crush.json")) in rendered  # the OS's separator, not a literal "/"
    assert "pid 4242" in rendered, "must name who holds it"
    assert "distil default" in rendered, "must name the way to run several agents at once"


def test_a_dead_registrant_does_not_block_a_new_wrap(tmp_path, monkeypatch):
    """A SIGKILLed session leaves its registry entry behind. Treating that as a
    live holder would make the config unwrappable until someone deleted a
    directory by hand — a worse failure than the one this guard prevents."""
    path = tmp_path / "crush.json"
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    registry = config_wrap._registry_dir(path)
    registry.mkdir(parents=True)
    (registry / "999999.deadbeef").touch()
    monkeypatch.setattr(config_wrap, "_pid_is_alive", lambda pid: False)

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1") as argv:
        assert argv == []
        assert json.loads(path.read_text())["providers"]["distil"]
    assert not path.exists()


def test_busy_holder_reports_the_live_pid_and_reaps_the_dead(tmp_path, monkeypatch):
    path = tmp_path / "crush.json"
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    preset = config_wrap.CONFIG_PRESETS["crush"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    assert config_wrap.busy_holder(preset) is None
    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1"):
        held = config_wrap.busy_holder(preset)
        assert held is not None and held[0] == path and held[1] == os.getpid()
    assert config_wrap.busy_holder(preset) is None, "released on exit"


def test_busy_holder_ignores_a_flag_strategy_preset(monkeypatch):
    """`cn` writes only a temp file, so it declares no stable paths and can
    never be busy — several Continue sessions at once are genuinely fine."""
    assert config_wrap.busy_holder(config_wrap.CONFIG_PRESETS["cn"]) is None


def test_cmd_wrap_refuses_a_busy_target_before_starting_a_proxy(tmp_path, monkeypatch, capsys):
    """The user-facing half: exit non-zero, say who holds it, and never reach
    wrap_run — no proxy started, nothing written."""
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    path = tmp_path / "crush.json"
    original = "{}"
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    def boom(*a, **kw):
        raise AssertionError("wrap_run must not be reached for a busy target")

    monkeypatch.setattr("distil.proxy.wrap_run", boom)

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1"):
        held = path.read_bytes()
        assert cmd_wrap(_ns(command=["crush"])) == 1
        captured = capsys.readouterr()
        err = captured.err
        assert f"pid {os.getpid()}" in err
        assert "distil default" in err
        assert (err + captured.out).count("distil default --always-on") == 1, (
            "the refusal was rendered more than once"
        )
        assert path.read_bytes() == held

    assert path.read_text() == original


def test_cmd_wrap_still_runs_when_the_target_is_free(tmp_path, monkeypatch):
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: tmp_path / "crush.json")
    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    captured: dict = {}

    def fake(command, *, config_ctx=None, **kw):
        captured["config_ctx"] = config_ctx
        return 0

    monkeypatch.setattr("distil.proxy.wrap_run", fake)
    assert cmd_wrap(_ns(command=["crush"])) == 0
    assert captured["config_ctx"] is config_wrap.CONFIG_PRESETS["crush"].apply


def test_the_in_lock_recheck_can_actually_stop_the_wrap(tmp_path, monkeypatch, capsys):
    """The race `busy_holder()` cannot close, driven through the real path.

    `cmd_wrap`'s pre-check is advisory: a sibling can claim the config in the
    gap between it and the claim inside `_own_config`. That recheck runs under
    the lock and raises — but `wrap_run` wrapped its `__enter__` in a broad
    `except Exception` that swallowed everything, so the second wrap carried on
    running against the config the FIRST session had patched. Its agent would
    have talked to the first session's proxy and its tokens landed in the first
    session's ledger, which is the very corruption the recheck exists to stop.

    Simulated exactly as it happens: a live session A really holds the config,
    and `busy_holder` is stubbed to miss it (as it would when A claims a
    microsecond later). Nothing else is faked — the raise comes from
    `_own_config` itself."""
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    path = tmp_path / "crush.json"
    original = '{"providers": {"spark": {"id": "spark"}}}'
    path.write_text(original)
    monkeypatch.setattr(config_wrap, "_crush_config_path", lambda: path)
    monkeypatch.setattr("distil.config_wrap.restore_stale_backups", lambda *a: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("DISTIL_HOME", str(tmp_path / "home"))
    # `crush` is not installed on a test machine; the pre-launch check would stop the
    # wrap with 127 before it ever reached the lock this test is about.
    monkeypatch.setattr("distil.proxy._missing_command", lambda command: None)

    def never(*a, **kw):
        raise AssertionError("the refused wrap launched a child anyway")

    with config_wrap._crush_apply("https://api.anthropic.com", "http://127.0.0.1:1"):
        patched_by_a = path.read_bytes()
        # The pre-check misses it — the exact race.
        monkeypatch.setattr(config_wrap, "busy_holder", lambda preset, argv=(): None)
        monkeypatch.setattr(subprocess, "Popen", never)

        assert cmd_wrap(_ns(command=["crush"])) == 1, "swallowed the refusal and ran on"
        captured = capsys.readouterr()
        err = captured.err
        assert f"pid {os.getpid()}" in err
        assert "distil default" in err
        # On THIS path the refusal travels as an exception through wrap_run, so
        # it is the one most at risk of being rendered twice — once where it is
        # raised and once where it is caught.
        assert (err + captured.out).count("distil default --always-on") == 1, (
            "the refusal was rendered more than once"
        )
        assert path.read_bytes() == patched_by_a, "B disturbed A's config"

    assert path.read_text() == original, "A still restores its own bytes afterwards"
    assert not config_wrap._backup_path(path).exists()


def test_an_ordinary_injection_failure_is_still_swallowed(tmp_path, monkeypatch):
    """The narrowing must not turn every config bug into a dead wrap. Anything
    that is NOT ConfigTargetBusy still degrades to running without injection —
    the long-standing contract — because a preset bug should cost savings, not
    the user's session."""
    import contextlib as _contextlib

    from distil import proxy

    @_contextlib.contextmanager
    def exploding(upstream, base, argv=()):
        raise RuntimeError("preset bug")
        yield []  # pragma: no cover - unreachable, satisfies the generator shape

    monkeypatch.setenv("DISTIL_HOME", str(tmp_path))
    code = proxy.wrap_run(
        [sys.executable, "-c", "import sys; sys.exit(7)"],
        upstream="http://127.0.0.1:9",
        record=False,
        config_ctx=exploding,
    )
    assert code == 7, "the child must still have run"


# ---------------------------------------------------------------------------
# The child was told another path.
#
# Cline publishes THREE ways to move its providers.json, each rooted at a
# different depth. Patching the default while the child reads elsewhere is the
# Kilo shadowing bug in another costume: a wrap that reports success and routes
# nothing. cmd_wrap now hands the command's argv to the target.
# ---------------------------------------------------------------------------


def test_cline_path_follows_the_config_flag(monkeypatch):
    """`--config <path>` IS the settings directory (default
    ~/.cline/data/settings), so providers.json sits directly inside it."""
    monkeypatch.delenv("CLINE_DATA_DIR", raising=False)
    resolved = config_wrap._cline_providers_path(["cline", "--config", "/tmp/cfg"])
    assert resolved == Path("/tmp/cfg/providers.json")
    # The `--flag=value` spelling is the same flag.
    assert config_wrap._cline_providers_path(["cline", "--config=/tmp/cfg"]) == resolved


def test_cline_path_follows_the_data_dir_flag(monkeypatch):
    """`--data-dir <path>` replaces ~/.cline, which is two levels further up
    than --config — getting the depth wrong writes a real file that the child
    still never reads."""
    monkeypatch.delenv("CLINE_DATA_DIR", raising=False)
    assert config_wrap._cline_providers_path(["cline", "--data-dir", "/tmp/state"]) == Path(
        "/tmp/state/data/settings/providers.json"
    )


def test_cline_path_falls_back_to_the_env_then_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv("CLINE_DATA_DIR", "/tmp/envdir")
    assert config_wrap._cline_providers_path(["cline"]) == Path(
        "/tmp/envdir/settings/providers.json"
    )
    monkeypatch.delenv("CLINE_DATA_DIR")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows ~
    assert config_wrap._cline_providers_path(["cline"]).parts[-4:] == (
        ".cline",
        "data",
        "settings",
        "providers.json",
    )


def test_cline_refuses_when_two_location_knobs_disagree(monkeypatch):
    """Cline's reference documents all three knobs and NO precedence between
    them. Picking a winner would be a guess, and a wrong guess is the silent
    failure this module exists to prevent — so the combination is named and
    refused."""
    monkeypatch.setenv("CLINE_DATA_DIR", "/tmp/envdir")
    with pytest.raises(config_wrap.ConfigPathUnresolved) as excinfo:
        config_wrap._cline_providers_path(["cline", "--data-dir", "/tmp/state"])
    rendered = excinfo.value.render()
    assert "--data-dir /tmp/state" in rendered and "CLINE_DATA_DIR=/tmp/envdir" in rendered
    assert "distil default" in rendered, "must name the path that always works"

    monkeypatch.delenv("CLINE_DATA_DIR")
    with pytest.raises(config_wrap.ConfigPathUnresolved):
        config_wrap._cline_providers_path(["cline", "--config", "/a", "--data-dir", "/b"])


def test_cline_ignores_flags_after_a_bare_separator(monkeypatch):
    """Everything past `--` is the agent's own payload. Reading a prompt that
    happens to contain `--config` as a location knob would send the patch
    somewhere arbitrary."""
    monkeypatch.delenv("CLINE_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", "/tmp/home")
    monkeypatch.setenv("USERPROFILE", "/tmp/home")  # Windows resolves ~ from USERPROFILE
    resolved = config_wrap._cline_providers_path(["cline", "--", "explain", "--config", "/nope"])
    assert resolved == Path("/tmp/home/.cline/data/settings/providers.json")


def test_cline_patches_the_flagged_file_and_leaves_the_default_alone(tmp_path, monkeypatch):
    """The whole point, end to end through cmd_wrap: the file the child was
    told to read is the one patched, and restored."""
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    home = tmp_path / "home"
    default = home / ".cline" / "data" / "settings" / "providers.json"
    default.parent.mkdir(parents=True)
    default.write_text('{"version": 1, "providers": {}}')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows ~
    monkeypatch.delenv("CLINE_DATA_DIR", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    flagged_dir = tmp_path / "elsewhere"
    flagged_dir.mkdir()

    captured: dict = {}

    def fake(command, *, config_ctx=None, upstream=None, **kw):
        captured["config_ctx"] = config_ctx
        captured["upstream"] = upstream
        return 0

    monkeypatch.setattr("distil.proxy.wrap_run", fake)
    assert cmd_wrap(_ns(command=["cline", "--config", str(flagged_dir)])) == 0

    flagged = flagged_dir / "providers.json"
    with captured["config_ctx"](
        "https://api.anthropic.com", "http://127.0.0.1:9", ["cline", "--config", str(flagged_dir)]
    ):
        assert flagged.exists(), "patched the default while the child reads elsewhere"
        assert json.loads(flagged.read_text())["providers"]["distil"]
        assert json.loads(default.read_text())["providers"] == {}, "default must be untouched"
    assert not flagged.exists(), "created-from-nothing, so removed on exit"
    assert json.loads(default.read_text())["providers"] == {}


def test_cmd_wrap_refuses_a_cline_command_it_cannot_resolve(tmp_path, monkeypatch, capsys):
    """Exit 1 before a proxy starts, naming both knobs."""
    from distil.cli import cmd_wrap
    from tests.test_wrap_presets import _ns

    monkeypatch.setenv("CLINE_DATA_DIR", str(tmp_path / "envdir"))

    def boom(*a, **kw):
        raise AssertionError("wrap_run must not be reached")

    monkeypatch.setattr("distil.proxy.wrap_run", boom)
    rc = cmd_wrap(_ns(command=["cline", "--data-dir", str(tmp_path / "flag")]))
    assert rc == 1
    err = capsys.readouterr().err
    assert "--data-dir" in err and "CLINE_DATA_DIR" in err
    assert err.count("distil default --always-on") == 1


def test_continue_refuses_to_fight_the_users_own_config_flag(monkeypatch):
    """`cn`'s preset works by APPENDING its own --config. If the user passed
    one, distil would either override the configuration they chose or lose to
    it silently — and which is not documented. Refuse instead."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with pytest.raises(config_wrap.ConfigPathUnresolved):
        with config_wrap._continue_apply(
            "https://api.anthropic.com", "http://127.0.0.1:1", ["cn", "--config", "mine.yaml"]
        ):
            pass
    # ...and without one it still works.
    with config_wrap._continue_apply(
        "https://api.anthropic.com", "http://127.0.0.1:1", ["cn"]
    ) as argv:
        assert argv[0] == "--config"


def test_crush_path_follows_xdg_config_home(monkeypatch, tmp_path):
    """Crush's README says it respects the XDG Base Directory Specification,
    so a user with XDG_CONFIG_HOME set reads somewhere else entirely."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert config_wrap._crush_config_path() == tmp_path / "xdg" / "crush" / "crush.json"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Windows ~
    assert config_wrap._crush_config_path().parts[-3:] == (".config", "crush", "crush.json")


def test_restore_sweeps_the_flagged_path_too(tmp_path, monkeypatch):
    """A crash under `--data-dir` leaves its backup beside THAT file. Re-running
    the same command has to clean it up; sweeping only the default would leave
    the user's real config patched forever."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Windows ~
    monkeypatch.delenv("CLINE_DATA_DIR", raising=False)
    settings = tmp_path / "state" / "data" / "settings"
    settings.mkdir(parents=True)
    target = settings / "providers.json"
    target.write_text("patched-by-a-dead-session")
    config_wrap._backup_path(target).write_text("the true original")

    config_wrap.restore_stale_backups(["cline", "--data-dir", str(tmp_path / "state")])

    assert target.read_text() == "the true original"
    assert not config_wrap._backup_path(target).exists()
