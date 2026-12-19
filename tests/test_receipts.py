"""Receipts — the artifact must be verifiable by someone who doesn't trust us.

A receipt says what distil did to one request. Its value depends entirely on two
properties: it cannot be altered without detection, and it cannot leak content. Both
are asserted here rather than documented.
"""

from __future__ import annotations

import json
from dataclasses import asdict
import os
import stat
import sys
from pathlib import Path

import pytest

from distil import receipts as R


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTIL_HOME", str(tmp_path))
    return tmp_path


def _mk(i: int) -> R.Receipt:
    return R.Receipt(
        ts=1000.0 + i,
        request_id=f"req{i}",
        session="s1",
        model="claude-opus-4-8",
        mode="digest",
        tokens_original=1000,
        tokens_compressed=400,
        reversible=False,
        handles=[f"aaaaaaa{i}"],
        certificate="ltt@digest",
    )


def test_clean_chain_verifies(home):
    for i in range(3):
        R.append(_mk(i))
    v = R.verify()
    assert v.ok and v.total == 3, v.statement
    assert "VERIFIED" in v.statement


def test_receipt_is_content_free(home):
    """Only declared fields ever reach disk — that is what makes the artifact shareable."""
    R.append(_mk(0))
    line = json.loads((home / "receipts.jsonl").read_text().splitlines()[0])
    assert set(line) - set(R.Receipt.FIELDS) == set(), "undeclared field written to disk"
    # nothing resembling prompt/completion text
    for key in ("text", "prompt", "completion", "content", "messages", "body"):
        assert key not in line


def test_edited_receipt_is_detected(home):
    for i in range(3):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    lines = p.read_text().splitlines()
    d = json.loads(lines[1])
    d["tokens_compressed"] = 1  # claim a far bigger saving
    lines[1] = json.dumps(d, sort_keys=True, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    v = R.verify()
    assert not v.ok and v.first_bad_index == 1
    assert "does not match its hash" in v.reason


def test_removed_receipt_is_detected(home):
    for i in range(3):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")  # drop the middle one
    v = R.verify()
    assert not v.ok, "deleting a receipt must break the chain"
    assert "prev-hash" in v.reason


def _fork(home, n: int = 4) -> list[str]:
    """A chain as two racing writers (pre-lock distil) left it: receipt 2 and receipt 3
    both read head = receipt 1, so receipt 3 links past its neighbour."""
    for i in range(2):
        R.append(_mk(i))
    head = R.head_hash()
    lines = (home / "receipts.jsonl").read_text().splitlines()
    for i in range(2, n):
        r = _mk(i)
        r.prev = head if i < 4 else json.loads(lines[-1])["hash"]
        lines.append(json.dumps(asdict(r.sealed()), sort_keys=True, separators=(",", ":")))
    (home / "receipts.jsonl").write_text("\n".join(lines) + "\n")
    return lines


def test_a_fork_from_racing_writers_is_counted_not_called_broken(home):
    _fork(home, n=6)
    v = R.verify()
    assert v.ok and v.forks == 1 and v.total == 6, v.statement
    assert "VERIFIED WITH FORKS" in v.statement and "BROKEN" not in v.statement.split(":")[0]
    assert R.verify(full=False).forks == 1, "the resumed pass must not forget the forks"


def test_a_removed_receipt_still_breaks_a_chain_that_has_forks(home):
    lines = _fork(home, n=6)
    p = home / "receipts.jsonl"
    p.write_text("\n".join(lines[:4] + lines[5:]) + "\n")  # drop receipt 4
    v = R.verify()
    assert not v.ok and "prev-hash" in v.reason, v.statement


def test_reordered_receipts_are_detected(home):
    for i in range(3):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    assert not R.verify().ok


def test_handle_order_does_not_change_the_hash():
    """Handles are a set; serialisation order must not affect verification."""
    a = R.Receipt(1.0, "r", "s", "m", "digest", 10, 5, False, handles=["bbbbbbbb", "aaaaaaaa"])
    b = R.Receipt(1.0, "r", "s", "m", "digest", 10, 5, False, handles=["aaaaaaaa", "bbbbbbbb"])
    assert a.compute_hash() == b.compute_hash()


def test_empty_chain_is_not_an_error(home):
    v = R.verify()
    assert v.ok and v.total == 0
    assert "No receipts" in v.statement


def test_malformed_line_does_not_crash_the_reader(home):
    R.append(_mk(0))
    p = home / "receipts.jsonl"
    p.write_text(p.read_text() + "{not json\n")
    assert R.verify().ok, "a corrupt trailing line must not invalidate real receipts"


def test_proxy_emits_a_verifiable_receipt_per_served_request(home, monkeypatch):
    """The wiring, not just the module: a real request through a real proxy must leave
    a receipt, and the chain must verify.

    Gated on 2xx only — deliberately NOT on `booked` (a savings ledger being attached)
    nor on being inside a `wrap` session. A compliance record that vanishes depending on
    how the proxy was launched is not a compliance record.
    """
    import json as _json
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from distil.proxy import build_handler

    class _Up(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            b = b'{"id":"m","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":10}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):  # noqa: D102
            pass

    up = ThreadingHTTPServer(("127.0.0.1", 0), _Up)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    px = ThreadingHTTPServer(
        ("127.0.0.1", 0), build_handler(f"http://127.0.0.1:{up.server_address[1]}")
    )
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        payload = {
            "model": "claude-opus-4-8",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
        }
        for _ in range(2):
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{px.server_address[1]}/v1/messages",
                    data=_json.dumps(payload).encode(),
                    headers={"content-type": "application/json"},
                ),
                timeout=30,
            ).read()
    finally:
        px.shutdown()
        up.shutdown()

    got = list(R.read())
    assert len(got) == 2, f"expected one receipt per served request, got {len(got)}"
    assert R.verify().ok
    assert all(r.model == "claude-opus-4-8" for r in got)
    # content-free holds through the real path too
    on_disk = (home / "receipts.jsonl").read_text()
    assert "hello" not in on_disk


def test_tokens_saved_is_derived_and_never_negative():
    r = R.Receipt(1.0, "r", "s", "m", "digest", 1000, 400, False)
    assert r.tokens_saved == 600
    # a compressed count above the original (shouldn't happen) must not read as a gain
    grew = R.Receipt(1.0, "r", "s", "m", "verbatim", 100, 140, True)
    assert grew.tokens_saved == 0


def test_append_is_fail_open_when_the_path_is_unwritable(home, monkeypatch):
    """A receipt must never break a request. An unwritable store is a gap you can see,
    not an exception the caller has to handle."""

    def _boom(*a, **k):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(R.Path, "mkdir", _boom)
    r = R.append(R.Receipt(1.0, "r0", "s", "m", "digest", 10, 5, False))
    assert r is not None, "append must return the receipt even when it cannot persist"


def test_reader_skips_non_dict_and_unparseable_lines(home):
    R.append(_mk(0))
    p = home / "receipts.jsonl"
    # a bare JSON scalar (parses, but is not a receipt) and an unparseable line
    p.write_text(p.read_text() + "42\n" + "{oops\n")
    got = list(R.read())
    assert len(got) == 1, "only the real receipt should survive"
    assert R.verify().ok


def test_broken_chain_statement_names_the_failure(home):
    for i in range(2):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    lines = p.read_text().splitlines()
    d = json.loads(lines[0])
    d["model"] = "tampered"
    lines[0] = json.dumps(d, sort_keys=True, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    v = R.verify()
    assert not v.ok
    assert "BROKEN" in v.statement and "edited, reordered, or removed" in v.statement


# ---------------------------------------------------------------------------
# head_hash reads backward from the end, not the whole chain
# ---------------------------------------------------------------------------


def _old_head_hash() -> str:
    """The pre-fix implementation: forward scan, keep the last receipt. The O(1)
    backward reader must agree with this on every fixture below."""
    last = None
    for last in R.read():  # noqa: B007 — we want the final element
        pass
    return last.hash if last is not None else R.GENESIS


def test_head_hash_matches_full_scan_on_multi_row_chain(home):
    for i in range(5):
        R.append(_mk(i))
    assert R.head_hash() == _old_head_hash()


def test_head_hash_falls_back_past_a_torn_last_line(home):
    for i in range(3):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    torn = p.read_text() + '{"v": 1, "ts": 9, "hash": "deadbeef"'  # cut mid-write, no \n
    p.write_text(torn)
    assert R.head_hash() == _old_head_hash()
    real_last = list(R.read())[-1]  # read() also skips the torn tail
    assert R.head_hash() == real_last.hash


def test_head_hash_on_empty_file(home):
    p = home / "receipts.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("")
    assert R.head_hash() == R.GENESIS == _old_head_hash()


def test_head_hash_on_missing_file(home):
    assert not (home / "receipts.jsonl").exists()
    assert R.head_hash() == R.GENESIS == _old_head_hash()


def test_head_hash_handles_a_line_longer_than_one_read_block(home):
    """A single receipt line bigger than ``_TAIL_BLOCK_SIZE`` must still be found —
    the backward reader has to pull more than one block before it hits the line's
    start."""
    p = home / "receipts.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    huge_handles = [f"{i:08x}" for i in range(10_000)]
    payload = {
        "ts": 1.0,
        "request_id": "r",
        "session": "s",
        "model": "m",
        "mode": "digest",
        "tokens_original": 10,
        "tokens_compressed": 5,
        "reversible": False,
        "handles": huge_handles,
        "restorable": True,
        "certificate": "",
        "v": 1,
        "prev": R.GENESIS,
        "hash": "deadbeefcafe",
    }
    line = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert len(line) > R._TAIL_BLOCK_SIZE, "fixture must exceed one read block"
    p.write_text(line + "\n")
    assert R.head_hash() == "deadbeefcafe" == _old_head_hash()


def test_head_hash_does_not_read_the_file_in_full(home, monkeypatch):
    """The guard this fix exists for: a lookup on a large chain must touch a small,
    bounded slice of it, not the whole file. Measured in bytes read, not wall clock."""
    for i in range(2_000):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    size = p.stat().st_size
    assert size > R._TAIL_BLOCK_SIZE * 4, "fixture must be well over one tail block"

    real_open = Path.open
    bytes_read = 0

    def counting_open(self: Path, *a: object, **k: object):
        fh = real_open(self, *a, **k)
        if self != p:
            return fh
        orig_read = fh.read

        def counted_read(n: int = -1) -> bytes:
            nonlocal bytes_read
            data = orig_read(n)
            bytes_read += len(data)
            return data

        fh.read = counted_read  # type: ignore[method-assign]
        return fh

    monkeypatch.setattr(Path, "open", counting_open)
    h = R.head_hash()
    read_for_lookup = bytes_read
    monkeypatch.setattr(Path, "open", real_open)  # unpatch before the reference scan
    assert h == list(R.read())[-1].hash
    assert read_for_lookup < size // 4, f"read {read_for_lookup} of {size} bytes for a lookup"


# ---------------------------------------------------------------------------
# Owner-only at creation, not by a chmod afterwards
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX modes only; Windows reads back 0o666 whatever we ask for",
)
def test_chain_file_is_created_owner_only(home, monkeypatch):
    """A receipt names a session, a model and its handles, so the chain file is
    owner-only — and the mode has to come from the open, not from a chmod a
    moment later. Neuter chmod: what is left is the creation mode."""
    monkeypatch.setattr(Path, "chmod", lambda *a, **k: None)
    old = os.umask(0o022)
    try:
        R.append(_mk(0))
    finally:
        os.umask(old)
    assert stat.S_IMODE(R.receipts_path().stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# One writer at a time — the chain is a read-modify-write
# ---------------------------------------------------------------------------


def test_concurrent_appends_do_not_fork_the_chain(home):
    """Reading the head and appending is a read-modify-write. Unserialized, two in-flight
    requests both read head H, both write ``prev == H``, and the chain forks — which the
    proof ledger now surfaces as "chain BROKEN" on entirely healthy concurrent traffic.

    Threads are the real shape of this: the proxy appends from its request handlers, so
    the writers share a process. ``flock`` is held per open file description and
    ``_filelock.locked`` opens a fresh one per call, so it serializes them too.
    """
    import threading

    n = 16
    start = threading.Barrier(n, timeout=60)  # generous: a 2-core CI runner is not fast
    errors: list[BaseException] = []

    def write(i: int) -> None:
        try:
            start.wait()  # release together, so the appends genuinely overlap
            R.append(_mk(i))
        except BaseException as exc:  # noqa: BLE001 — reported below, never swallowed
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads), "an appender deadlocked"
    assert not errors, f"appenders raised: {errors!r}"

    v = R.verify()
    assert v.ok, v.statement
    assert v.total == n, f"expected {n} receipts, chain holds {v.total}"
    # Every receipt is distinct and every link is used exactly once — a fork would
    # repeat a prev-hash, which is the failure a verify pass alone can still miss.
    chain = list(R.read())
    assert len({r.hash for r in chain}) == n
    assert len({r.prev for r in chain}) == n


def test_head_hash_is_linear_in_a_long_garbage_tail(home, monkeypatch):
    # A crash can leave megabytes with no newline. Each block must be searched once:
    # re-splitting the growing buffer per block was quadratic (3.3 s at 32 MB, inside
    # the append lock). A 1 KiB block over 8 MB makes quadratic unmistakable (~32 GB
    # copied) while linear stays well under the bound.
    import time

    for i in range(3):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    with p.open("ab") as fh:
        fh.write(b"\0" * (8 * 1024 * 1024))
    monkeypatch.setattr(R, "_TAIL_BLOCK_SIZE", 1024)
    t0 = time.perf_counter()
    got = R.head_hash()
    assert time.perf_counter() - t0 < 2.0
    assert got == _old_head_hash() == list(R.read())[-1].hash


def test_head_hash_agrees_with_full_scan_on_crlf_and_non_receipt_tails(home):
    for i in range(3):
        R.append(_mk(i))
    p = home / "receipts.jsonl"
    base = p.read_bytes()
    for tail in (b'{"foo": 1}\r\n', b"[1]\n", b"\r\n\r\n", b'{"foo": 1}'):
        p.write_bytes(base + tail)
        assert R.head_hash() == _old_head_hash()
