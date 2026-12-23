"""The fish and PowerShell agent functions, EXECUTED rather than string-matched.

``tests/test_uninstall_safety.py`` runs the sh/bash/zsh function in real shells. These
two bodies had only ever been checked for containing ``function claude`` — nothing had
run them. The property is the same one, for every shell distil writes into: **distil
must never be the reason the agent does not start**, and an agent that ran is never
run a second time.

Skipped where the shell is not installed. CI installs fish on one Linux job; ``pwsh``
ships on every GitHub runner, and Windows adds Windows PowerShell 5.1.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

from distil.setup import alias_body

WIN = sys.platform.startswith("win")
FISH = [] if WIN else [p for p in (shutil.which("fish"),) if p]
PWSH = [p for p in (shutil.which("pwsh"), shutil.which("powershell")) if p]


def _stub(tmp_path, name: str, label: str, code: int, *, dead: bool = False) -> None:
    """A stand-in executable: prints *label* and its argv, exits *code*.

    ``--version`` exits 0 quietly (the health check). ``dead`` is a distil whose
    interpreter is gone: a bad shebang on POSIX; on Windows a launcher that exits 1,
    which is what pip's ``distil.exe`` does when its python has been removed.
    """
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    if WIN:
        body = (
            "@exit /b 1\r\n"
            if dead
            else f'@echo off\r\nif "%~1"=="--version" exit /b 0\r\necho {label} %*\r\nexit /b {code}\r\n'
        )
        (d / f"{name}.cmd").write_text(body)
        return
    p = d / name
    p.write_text(
        "#!/nonexistent/python3\n"
        if dead
        else f'#!/bin/sh\n[ "$1" = "--version" ] && exit 0\necho "{label} $*"\nexit {code}\n'
    )
    p.chmod(0o755)


def _env(tmp_path) -> dict[str, str]:
    """Only the stubs (plus the system dirs) on PATH, and a throwaway HOME."""
    if WIN:
        env = dict(os.environ)
        env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    else:
        env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path)}
    env["POWERSHELL_TELEMETRY_OPTOUT"] = "1"
    return env


def _run(shell: str, kind: str, cmd: str, tmp_path) -> subprocess.CompletedProcess[str]:
    body = alias_body("claude", "expand", shell=kind)
    argv = (
        [shell, "--no-config", "-c", f"{body}\n{cmd}"]
        if kind == "fish"
        else [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            f"{body}\n{cmd}\nexit $LASTEXITCODE",
        ]
    )
    return subprocess.run(argv, capture_output=True, text=True, timeout=120, env=_env(tmp_path))


SHELLS = [(p, "fish") for p in FISH] + [(p, "powershell") for p in PWSH]
each_shell = pytest.mark.parametrize(
    ("shell", "kind"), SHELLS, ids=[os.path.basename(p) for p, _ in SHELLS]
)


@pytest.mark.skipif(not WIN, reason="only Windows is guaranteed to ship a PowerShell")
def test_windows_never_skips_the_powershell_cases() -> None:
    """An empty shell list skips every case below; on Windows that must be a failure."""
    assert PWSH, "no PowerShell found on Windows: the wiring tests would all skip"


@each_shell
def test_routes_through_distil_when_it_works(shell, kind, tmp_path) -> None:
    _stub(tmp_path, "claude", "REAL-CLAUDE", 7)
    _stub(tmp_path, "distil", "DISTIL", 3)
    r = _run(shell, kind, "claude --continue", tmp_path)
    assert "DISTIL wrap --expand -- claude --continue" in r.stdout, (r.stdout, r.stderr)
    assert "REAL-CLAUDE" not in r.stdout
    assert r.returncode == 3, "the agent's exit code must come back through the function"


@each_shell
def test_runs_the_real_agent_when_distil_cannot_start(shell, kind, tmp_path) -> None:
    """distil is on PATH but dead (its interpreter was upgraded away)."""
    _stub(tmp_path, "claude", "REAL-CLAUDE", 7)
    _stub(tmp_path, "distil", "DISTIL", 0, dead=True)
    r = _run(shell, kind, "claude --continue", tmp_path)
    assert "REAL-CLAUDE --continue" in r.stdout, f"agent did not run: {r.stdout!r} {r.stderr!r}"
    assert r.returncode == 7


@pytest.mark.skipif(WIN, reason="a Windows CI venv puts a real distil on PATH")
@each_shell
def test_runs_the_real_agent_when_distil_is_uninstalled(shell, kind, tmp_path) -> None:
    _stub(tmp_path, "claude", "REAL-CLAUDE", 7)
    r = _run(shell, kind, "claude --continue", tmp_path)
    assert "REAL-CLAUDE --continue" in r.stdout, f"agent did not run: {r.stdout!r} {r.stderr!r}"
    assert r.returncode == 7


@each_shell
def test_never_reruns_an_agent_that_ran_under_a_healthy_distil(shell, kind, tmp_path) -> None:
    """Exit 127 from a session that DID run is the agent's own code, not a dead distil."""
    _stub(tmp_path, "claude", "REAL-CLAUDE", 0)
    _stub(tmp_path, "distil", "DISTIL", 127)
    r = _run(shell, kind, "claude", tmp_path)
    assert r.stdout.count("DISTIL") == 1
    assert "REAL-CLAUDE" not in r.stdout, "the agent was run twice"
    assert r.returncode == 127
