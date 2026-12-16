"""The provider's own prefix-mismatch report (thinking-binding-controls beta)."""

from __future__ import annotations


def test_the_providers_prefix_mismatch_entries_are_counted() -> None:
    """thinking-binding-controls beta: the API names each thinking block whose prefix had
    changed. Counted from a JSON body and from a stream's message_start; model text that
    only mentions the name (escaped inside a JSON string) is not an entry."""
    import json

    from distil.streamrelay import scan_usage

    entry = {"type": "thinking_mismatch_allowed", "path": "messages.1.content.0"}
    msg = {"usage": {"input_tokens": 7, "output_tokens": 1}, "input_transformations": [entry] * 2}
    assert scan_usage(json.dumps(msg).encode())["prefix_mismatches"] == 2
    sse = (
        b"event: message_start\ndata: "
        + json.dumps({"type": "message_start", "message": msg}).encode()
    )
    assert scan_usage(sse)["prefix_mismatches"] == 2

    clean = {"usage": {"input_tokens": 7}, "input_transformations": []}
    assert "prefix_mismatches" not in scan_usage(json.dumps(clean).encode())
    said = {"usage": {"input_tokens": 7}, "content": [{"type": "text", "text": json.dumps(entry)}]}
    assert "prefix_mismatches" not in scan_usage(json.dumps(said).encode())


def test_doctor_reports_what_the_provider_reported(tmp_path, monkeypatch) -> None:
    import json

    from distil import doctor

    monkeypatch.setenv("DISTIL_HOME", str(tmp_path))
    assert doctor._check_prefix_integrity().status == doctor.INFO
    (tmp_path / "sessions").mkdir()
    now = __import__("time").time()
    rows = [
        {"ts": now, "prefix_mismatches": None},
        {"ts": now, "prefix_mismatches": 3},
        {"ts": now - 30 * 86400, "prefix_mismatches": 9},  # old row, file still appended
    ]
    (tmp_path / "sessions" / "s1.requests.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + '{"torn'
    )
    check = doctor._check_prefix_integrity()
    assert check.status == doctor.WARN and "3 thinking block(s)" in check.detail
    assert "1 request(s)" in check.detail


def test_requeries_add_to_the_request_total_only() -> None:
    from distil.streamrelay import add_usage

    total: dict[str, int] = {"prefix_mismatches": 1}
    part = {"input_tokens": 5, "prefix_mismatches": 2}
    add_usage(total, part)
    add_usage(total, part, prefix="requery_")
    assert total["prefix_mismatches"] == 3 and "requery_prefix_mismatches" not in total
