"""Message threads (anthropic-beta message-threads-2026-08-12): the API keeps the
conversation, a continue request carries only the new messages, and it must not carry
`system` or `tools`. Rules from platform.claude.com/docs/en/build-with-claude/message-threads
(read 2026-12-15). No API: the checks below are that page's documented 400s."""

from __future__ import annotations

from typing import Any

from distil import serve_core
from distil.expand import EXPAND_TOOL_NAME

# Large and repetitive: the digest tier would fold this behind a distil_expand handle.
BIG = "\n".join(
    f"2026-12-15T10:00:{i % 60:02d}Z INFO worker={i % 7} processed batch {i}" for i in range(900)
)
TOOL_RESULT = {
    "role": "user",
    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": BIG}],
}
CREATE = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 1024,
    "thread": {"type": "create"},
    "system": "You are a build agent.",
    "tools": [{"name": "bash", "description": "run", "input_schema": {"type": "object"}}],
    "messages": [
        {"role": "user", "content": "why is the build slow?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}}],
        },
        TOOL_RESULT,
        # Later turns, so the big result is history rather than the turn in progress.
        {"role": "assistant", "content": "The worker loop dominates. Checking the cache."},
        {"role": "user", "content": "go on"},
    ],
}
CONTINUE = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 1024,
    "thread": {"type": "continue", "previous_message_id": "msg_01"},
    "messages": [TOOL_RESULT],
}


def _forward(body: dict[str, Any]) -> dict[str, Any]:
    out = serve_core.compress_or_forward(
        body,
        "/v1/messages",
        count=lambda m: len(str(m)) // 4,
        verbatim=False,
        expand=True,
        mode="digest",
        session_delta=True,
        cold=True,
        scope="t",
        shape_output="light",
        replay_scope="t",
    )
    assert out is not None
    return out.body


def test_a_continue_request_gains_no_system_or_tools() -> None:
    """Either field on a continue request, even as null, is a 400. distil used to add its
    distil_expand tool (a `tools` list) and the output directive (a `system` string)."""
    sent = _forward(CONTINUE)
    assert "tools" not in sent and "system" not in sent
    assert sent["thread"] == CONTINUE["thread"]


def test_a_thread_is_lossless_only_with_no_expand_tool(monkeypatch) -> None:
    """A digest needs distil_expand, and answering it needs a hidden follow-up request.
    On a thread that follow-up re-sends stored messages against a response id that was
    already continued (400 thread_already_continued), and on a stream the client has
    already been handed the first response's id. So a thread gets no handle to expand."""
    seen: list[bool] = []
    real = serve_core.compress_messages

    def spy(messages, **kw):
        seen.append(kw["verbatim"])
        return real(messages, **kw)

    monkeypatch.setattr(serve_core, "compress_messages", spy)
    for body in (CREATE, CONTINUE):
        sent = _forward(body)
        assert not any(t.get("name") == EXPAND_TOOL_NAME for t in sent.get("tools") or [])
        assert not serve_core._has_recoverable_stub(sent)
    assert seen == [True, True]

    # The guard keys on `thread`: the same request without it keeps the lossy tier.
    sent = _forward({k: v for k, v in CREATE.items() if k != "thread"})
    assert any(t.get("name") == EXPAND_TOOL_NAME for t in sent["tools"])
    assert seen[-1] is False
