"""Tests for the real-trace adapters + the prove.py proof harness.

These lock in the de-circularization work: τ-/SWE-bench traces load into the
trajectory model with NO planted DECISION markers, the smoke runner distinguishes
recoverable (safe) from irrecoverable (unsafe) compression, and the
frontier/coverage machinery produces a sound out-of-sample certificate.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from distil.compress.adaptive import byte_exact
from distil.conformal import default_ladder
from distil.replay import realtrace
from distil.replay.smoke_runner import SmokeRunner
from distil.trajectory import Stability

FIX = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures"


def _load_prove():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "prove.py"
    spec = importlib.util.spec_from_file_location("prove", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# adapters
# --------------------------------------------------------------------------- #


def test_tau_adapter_loads_no_markers():
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    assert len(entries) >= 6
    for e in entries:
        assert e.domain == "tau-bench"
        assert e.trajectory.turns
        # no planted DECISION: oracle anywhere — that is the whole point
        for t in e.trajectory.turns:
            assert all("DECISION:" not in b.text for b in t.blocks)
            # cacheable prefix invariant: volatile blocks come last
            kinds = [b.stability is Stability.VOLATILE for b in t.blocks]
            assert kinds == sorted(kinds, key=lambda v: v)  # all False then all True
            assert any(b.stability is Stability.VOLATILE for b in t.blocks)


def test_swe_adapter_loads_with_resolution():
    entries = realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    assert len(entries) >= 4
    assert all(e.domain == "swe-bench" for e in entries)
    # resolution status is carried for the downstream task-success metric
    statuses = [realtrace.resolved_status(e) for e in entries]
    assert any(s is True for s in statuses) and any(s is False for s in statuses)


def test_gold_actions_present_and_canonical():
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    gold = realtrace.gold_actions(entries)
    assert gold
    for g in gold.values():
        # fingerprint is the same {action,target} JSON the live runner emits
        assert g.fingerprint.startswith('{"action":')


def test_structural_validation_clean():
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    entries += realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    assert realtrace.validate_real(entries) == []


# --------------------------------------------------------------------------- #
# smoke runner — recoverable vs irrecoverable
# --------------------------------------------------------------------------- #


def test_smoke_runner_is_not_marker_based():
    # the smoke runner must NOT be the circular DECISION-marker oracle
    from distil.replay.runner import DeterministicRunner

    assert SmokeRunner().name != DeterministicRunner().name
    assert getattr(SmokeRunner(), "evidential", True) is False


def test_byte_exact_preserves_decision_truncation_can_flip():
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    runner = SmokeRunner()

    def truncate120(blocks, turn):
        return [
            b.copy_with(b.text[:120]) if b.stability is Stability.VOLATILE else b for b in blocks
        ]

    flips_byte = flips_trunc = record_turns = 0
    for e in entries:
        for t in e.trajectory.turns:
            base = runner.decide(t.blocks)
            if base == "<no-record>":
                continue
            record_turns += 1
            flips_byte += int(runner.decide(byte_exact(t.blocks, t.index)) != base)
            flips_trunc += int(runner.decide(truncate120(t.blocks, t.index)) != base)
    assert record_turns > 0
    assert flips_byte == 0  # byte-exact never changes a decision
    assert flips_trunc > 0  # aggressive truncation drops the load-bearing record


# --------------------------------------------------------------------------- #
# harness end-to-end
# --------------------------------------------------------------------------- #


def _matrix():
    prove = _load_prove()
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    entries += realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    gold = realtrace.gold_actions(entries)
    ladder = default_ladder()

    class _Cache:
        def __init__(self):
            self.r = SmokeRunner()

        def decide(self, blocks, restore=None):
            return self.r.decide(blocks)

        def prefetch(self, requests, workers=1):
            pass

    return prove, prove.build_matrix(entries, _Cache(), ladder, gold), ladder


def test_frontier_lossless_safe_aggressive_unsafe():
    prove, matrix, ladder = _matrix()
    rows = {r["level"]: r for r in prove.e1_frontier(matrix, ladder)}
    # the reversible digest saves tokens at ZERO decision change...
    assert rows["lossless"]["savings"] > 0.05
    assert rows["lossless"]["decision_change"] == 0.0
    assert rows["byte-exact"]["decision_change"] == 0.0
    # ...while blind aggressive truncation changes decisions
    assert rows["truncate@120"]["decision_change"] > 0.0
    assert rows["truncate@120"]["savings"] > rows["lossless"]["savings"]


def test_certificate_holds_out_of_sample():
    prove, matrix, ladder = _matrix()
    # at an α the sample can support, the held-out coverage must meet the 1-δ target
    cov = prove.e2_coverage(matrix, ladder, alpha=0.2, delta=0.05, method="ltt", reps=200, seed=0)
    assert cov["certified_frac"] > 0.5
    assert cov["empirical_coverage"] >= 0.95  # the guarantee, validated out-of-sample
    assert cov["mean_realized_risk"] <= 0.2
    assert cov["mean_test_savings"] > 0.05


def test_tiny_sample_refuses_tight_alpha():
    # honesty property: too few calibration turns ⇒ refuse to certify a tight α
    prove, matrix, ladder = _matrix()
    cov = prove.e2_coverage(matrix, ladder, alpha=0.01, delta=0.05, method="ltt", reps=50, seed=0)
    assert cov["certified_frac"] == 0.0


def test_task_success_metric_safe_levels_hold_baseline():
    prove, matrix, ladder = _matrix()
    e4 = prove.e4_task_success(matrix, ladder, seed=0, boot=200)
    assert e4 is not None and e4["n"] >= 6
    rows = {r["level"]: r for r in e4["levels"]}
    # safe levels keep the full baseline success-rate; aggressive truncation erodes it
    assert rows["lossless"]["retained_success"] == e4["baseline_success"]
    assert rows["byte-exact"]["retained_success"] == e4["baseline_success"]
    assert rows["truncate@120"]["retained_success"] < e4["baseline_success"]
    assert rows["lossless"]["savings"] > 0.05


# --------------------------------------------------------------------------- #
# runners — fingerprint rendering / parsing (no network)
# --------------------------------------------------------------------------- #


def test_parse_fingerprint_handles_fences_and_prose():
    from distil.replay.prompts import parse_fingerprint

    canon = '{"action":"refund","target":"a1"}'  # action normalized, target case-folded
    assert parse_fingerprint('{"action": "refund", "target": "A1"}') == canon
    assert parse_fingerprint('```json\n{"action":"Refund","target":"A1"}\n```') == canon
    assert parse_fingerprint('Sure! {"target":"A1","action":"refund"} done.') == canon
    assert parse_fingerprint("no json here") == "<no-decision>"
    # paraphrase of the same tool is NOT a decision change
    assert parse_fingerprint('{"action":"search_flights","target":"x"}') == parse_fingerprint(
        '{"action":"SearchFlights","target":"x"}'
    )


def test_render_keeps_system_prefix_separate():
    from distil.replay.prompts import render

    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    blocks = entries[0].trajectory.turns[-1].blocks
    system, user = render(blocks)
    assert "customer-support agent" in system  # stable system prompt
    assert "[tool_output]" in user or "[user]" in user  # observations go to the user turn


def test_claude_cli_result_extraction():
    from distil.replay.claude_cli_runner import ClaudeCliRunner

    envelope = (
        '{"type":"result","result":"```json\\n{\\"action\\":\\"x\\",\\"target\\":\\"y\\"}\\n```"}'
    )
    assert ClaudeCliRunner._result_text(envelope) == '```json\n{"action":"x","target":"y"}\n```'
    # non-envelope stdout falls through unchanged
    assert ClaudeCliRunner._result_text("plain text") == "plain text"


def test_openai_runner_parses_mocked_response(monkeypatch):
    from distil.replay.openai_runner import OpenAIRunner

    class _Resp:
        def __init__(self, payload):
            self._b = payload.encode()

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    payload = '{"choices":[{"message":{"content":"{\\"action\\":\\"edit\\",\\"target\\":\\"src/x.py\\"}"}}]}'
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Resp(payload))
    runner = OpenAIRunner("local-model", base_url="http://x/v1")
    entries = realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    blocks = entries[0].trajectory.turns[0].blocks
    assert runner.decide(blocks) == '{"action":"edit","target":"src/x.py"}'


# --------------------------------------------------------------------------- #
# fetch_real converters
# --------------------------------------------------------------------------- #


def _load_fetch():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "fetch_real.py"
    spec = importlib.util.spec_from_file_location("fetch_real", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tau_result_normalization():
    fr = _load_fetch()
    rec = {
        "task_id": "retail_7",
        "success": True,
        "traj": [
            {"role": "system", "content": "support agent"},
            {"role": "user", "content": "refund A1"},
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "credit", "arguments": {"id": "A1"}}}],
            },
        ],
    }
    ep = fr.normalize_tau_episode(rec, 0)
    assert ep["id"] == "retail_7" and ep["reward"] == 1 and len(ep["messages"]) == 3
    assert fr.normalize_tau_episode({"id": "x"}, 1) is None  # no messages → dropped


def test_swe_patch_target_parsing():
    fr = _load_fetch()
    patch = (
        "--- a/src/foo.py\n+++ b/src/foo.py\n@@\n-x\n+y\n--- a/t/bar.py\n+++ b/t/bar.py\n@@\n-a\n+b"
    )
    assert fr.parse_patch_targets(patch) == ["src/foo.py", "t/bar.py"]
    assert fr.parse_patch_targets("") == []


def test_swe_localization_episode_round_trips(tmp_path):
    import json

    fr = _load_fetch()
    patch = "--- a/src/foo.py\n+++ b/src/foo.py\n@@ -1,2 +1,2 @@\n-bad\n+good"
    inst = {"instance_id": "p__b1", "problem_statement": "foo is wrong", "patch": patch}
    ep = fr.build_swe_localization_episode(inst, ["src/zzz.py", "src/qqq.py"])
    p = tmp_path / "swe.json"
    p.write_text(json.dumps([ep]))
    entries = realtrace.load_swe_bench(p)
    assert len(entries) == 1
    gold = realtrace.gold_actions(entries)
    edit = [g for g in gold.values() if g.action == "edit"][0]
    assert edit.target == "src/foo.py"  # ground truth = the file the gold patch edits
    assert realtrace.validate_real(entries) == []


# --------------------------------------------------------------------------- #
# shuffled-position corpus variant (removes the recency/tail-truncation confound)
# --------------------------------------------------------------------------- #


def _search_hits(ep):
    """The list of 'FILE …' result blocks in the edit-step observation, in order."""
    obs = ep["trajectory"][1]["observation"]
    return obs.split("->\n", 1)[1].split("\n\n")


def _gold_index(ep):
    """Index of the gold hit (the one carrying a real hunk, not the distractor marker)
    among the search hits, plus the total number of hits."""
    hits = _search_hits(ep)
    for i, h in enumerate(hits):
        lines = h.split("\n")
        if len(lines) < 2 or lines[1].strip() != "(no obvious relation to the issue)":
            return i, len(hits)
    raise AssertionError("no gold hit found")


def _synthetic_instance(n):
    patch = f"--- a/src/mod{n}.py\n+++ b/src/mod{n}.py\n@@ -1,2 +1,2 @@\n-bad{n}\n+good{n}"
    return {
        "instance_id": f"proj__bug-{n}",
        "problem_statement": f"issue {n}",
        "patch": patch,
    }


_DISTRACTORS = [f"src/d{i}.py" for i in range(6)]  # 6 distractors → 7 hits total


def test_swe_localization_gold_last_by_default():
    fr = _load_fetch()
    ep = fr.build_swe_localization_episode(_synthetic_instance(0), _DISTRACTORS)
    idx, n = _gold_index(ep)
    assert n == 7 and idx == 6  # original construction: gold appended LAST


def test_swe_localization_shuffle_is_deterministic():
    fr = _load_fetch()
    inst = _synthetic_instance(0)
    a = fr.build_swe_localization_episode(inst, _DISTRACTORS, gold_seed=1729)
    b = fr.build_swe_localization_episode(inst, _DISTRACTORS, gold_seed=1729)
    assert a == b  # same seed + instance → byte-identical
    c = fr.build_swe_localization_episode(inst, _DISTRACTORS, gold_seed=42)
    # a different seed should generally move the needle (not a hard guarantee per
    # instance, but the constructions must not be the same object/text by accident)
    assert isinstance(c, dict)


def test_swe_localization_shuffle_preserves_content():
    """Shuffled corpus is identical to the gold-last build except the gold hit's
    position: same hit set, same gold target, same problem statement, same action."""
    fr = _load_fetch()
    for n in range(20):
        inst = _synthetic_instance(n)
        base = fr.build_swe_localization_episode(inst, _DISTRACTORS)
        shuf = fr.build_swe_localization_episode(inst, _DISTRACTORS, gold_seed=1729)
        assert set(_search_hits(shuf)) == set(_search_hits(base))  # same content
        assert shuf["trajectory"][1]["action"] == base["trajectory"][1]["action"]
        assert shuf["problem_statement"] == base["problem_statement"]
        assert shuf["system"] == base["system"] and shuf["info"] == base["info"]
        assert shuf["trajectory"][0] == base["trajectory"][0]  # search step untouched


def test_swe_localization_shuffle_position_roughly_uniform():
    """Across many instances the gold hit's position is spread over all slots, not
    biased toward last — the whole point of the variant. Deterministic (fixed seed)."""
    import collections

    fr = _load_fetch()
    positions = []
    for n in range(700):
        ep = fr.build_swe_localization_episode(_synthetic_instance(n), _DISTRACTORS, gold_seed=1729)
        idx, total = _gold_index(ep)
        assert total == 7
        positions.append(idx)
    counts = collections.Counter(positions)
    assert set(counts) == set(range(7))  # every slot used, including 0 (first)
    # last slot is not the mode; distribution is broadly flat (~100 expected per slot)
    assert counts[6] < len(positions) * 0.25
    assert min(counts.values()) > len(positions) * 0.07
    assert abs(sum(positions) / len(positions) - 3.0) < 0.6  # uniform mean over 0..6


# --------------------------------------------------------------------------- #
# expand-aware grading (the with-expand frontier)
# --------------------------------------------------------------------------- #


def test_build_restore_matches_digest_handles():
    from distil.compress.strategies import distil
    from distil.compress.tier1 import _handle
    from distil.replay.expand_runner import build_restore
    from distil.trajectory import Block, Kind, Stability

    # a verbose tool output whose load-bearing record sits in the MIDDLE → folded
    lines = [f"log line {i} status=ok lat={i}" for i in range(6)]
    lines.insert(3, "RECORD status=delivered condition=opened amount=88.50 days_since=11")
    obs = Block("obs", Kind.TOOL_OUTPUT, "\n".join(lines), Stability.VOLATILE)
    blocks = [Block("sys", Kind.SYSTEM, "policy", Stability.STABLE), obs]
    restore = build_restore(blocks)
    assert _handle(obs.text) in restore  # handle is content-addressed → reproducible
    compressed = distil(blocks, 0)
    folded = [b for b in compressed if "handle=" in b.text]
    assert folded, "the digest should have folded the verbose middle behind a handle"


def test_expand_loop_recovers_a_folded_decision():
    from distil.compress.strategies import distil
    from distil.replay import prompts
    from distil.replay.expand_runner import ExpandAwareRunner, build_restore
    from distil.replay.smoke_runner import SmokeRunner
    from distil.trajectory import Block, Kind, Stability

    # record buried in the middle so the reversible digest folds it out of view
    noise = [f"log {i} kind=heartbeat status=ok shard={i}" for i in range(8)]
    noise.insert(4, "RECORD status=delivered condition=opened amount=42.00 days_since=20")
    obs = Block("obs", Kind.TOOL_OUTPUT, "\n".join(noise), Stability.VOLATILE)
    blocks = [Block("sys", Kind.SYSTEM, "support policy", Stability.STABLE), obs]

    smoke = SmokeRunner()
    er = ExpandAwareRunner(smoke)
    restore = build_restore(blocks)
    compressed = distil(blocks, 0)
    assert any("handle=" in b.text for b in compressed)  # record is folded

    base = er.decide(blocks, restore)  # uncompressed (no handles → direct decide)
    # no-expand: decide on the folded text without recovery
    s, u = prompts.decision_prompt(compressed)
    no_expand = prompts.parse_fingerprint(smoke._raw(s, u))
    # with-expand: the loop recovers the folded record, then decides
    with_expand = er.decide(compressed, restore)

    assert no_expand != base  # folding hid the load-bearing record → decision flips
    assert with_expand == base  # recovery restores byte-exact content → decision preserved


# --------------------------------------------------------------------------- #
# structured forced-tool grading
# --------------------------------------------------------------------------- #


def test_fingerprint_from_args_canonicalizes():
    from distil.replay.prompts import canonical, fingerprint_from_args

    assert fingerprint_from_args({"action": "Search_Flights", "target": "NYC SEA"}) == canonical(
        "search_flights", "nyc sea"
    )
    assert fingerprint_from_args('{"action":"edit","target":"a.py"}') == canonical("edit", "a.py")
    assert fingerprint_from_args({"nope": 1}) == "<no-decision>"


def test_openai_forced_tool_path(monkeypatch):
    from distil.replay.openai_runner import OpenAIRunner
    from distil.replay.prompts import canonical

    runner = OpenAIRunner("local", base_url="http://x/v1")
    # server returns a forced function call with structured args (no prose)
    tool_body = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "record_decision",
                                "arguments": '{"action":"Issue_Refund","target":"A1"}',
                            }
                        }
                    ]
                }
            }
        ]
    }
    monkeypatch.setattr(OpenAIRunner, "_post", lambda self, payload: tool_body)
    entries = realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    blocks = entries[0].trajectory.turns[0].blocks
    assert runner.decide(blocks) == canonical("issue_refund", "A1")


def test_openai_tool_fallback_to_text(monkeypatch):
    import urllib.error

    from distil.replay.openai_runner import OpenAIRunner
    from distil.replay.prompts import canonical

    runner = OpenAIRunner("local", base_url="http://x/v1")
    text_body = {"choices": [{"message": {"content": '{"action":"edit","target":"f.py"}'}}]}

    def fake_post(self, payload):
        if "tools" in payload:  # server can't do tools
            raise urllib.error.URLError("no tools")
        return text_body

    monkeypatch.setattr(OpenAIRunner, "_post", fake_post)
    entries = realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    blocks = entries[0].trajectory.turns[0].blocks
    assert runner.decide(blocks) == canonical("edit", "f.py")  # fell back to free-text


def test_anthropic_runner_returns_canonical():
    from types import SimpleNamespace

    from distil.replay.anthropic_runner import AnthropicRunner
    from distil.replay.prompts import canonical

    class _FakeMessages:
        def create(self, **kw):
            blk = SimpleNamespace(
                type="tool_use", input={"action": "Search Flights", "target": "X"}
            )
            return SimpleNamespace(content=[blk])

    client = SimpleNamespace(messages=_FakeMessages())
    runner = AnthropicRunner(client=client)
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    blocks = entries[0].trajectory.turns[-1].blocks
    assert runner.decide(blocks) == canonical("searchflights", "x")  # normalized, not raw


def test_anthropic_runner_live_call_budget():
    """--max-live-calls is a hard ceiling: the run dies loudly, never spends past it."""
    from types import SimpleNamespace

    import pytest

    from distil.replay.anthropic_runner import AnthropicRunner

    class _FakeMessages:
        def create(self, **kw):
            blk = SimpleNamespace(type="tool_use", input={"action": "a", "target": "t"})
            return SimpleNamespace(content=[blk])

    client = SimpleNamespace(messages=_FakeMessages())
    runner = AnthropicRunner(client=client, max_calls=2)
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    blocks = entries[0].trajectory.turns[-1].blocks

    runner.decide(blocks)
    runner.decide(blocks)
    assert runner.calls_made == 2
    with pytest.raises(SystemExit, match="budget exhausted"):
        runner.decide(blocks)
    assert runner.calls_made == 2  # the over-budget call was never made


# --------------------------------------------------------------------------- #
# competitor / structural baselines (head-to-head)
# --------------------------------------------------------------------------- #


def _load_baselines_mod():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "baselines.py"
    spec = importlib.util.spec_from_file_location("baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_baselines_load_and_compress():
    bl = _load_baselines_mod()
    rungs = dict(bl.load_baselines(include_real=False))
    assert {
        "truncate@500",
        "recency-window@500",
        "keep-last-3-turns",
        "recomp-extractive",
        "selective-context",
    } <= set(rungs)
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    blocks = entries[1].trajectory.turns[-1].blocks  # verbose volatile obs + history
    tot0 = sum(len(b.text) for b in blocks)

    # volatile-only baselines: shrink the tail, leave the cacheable prefix byte-identical
    for name in (
        "truncate@500",
        "recency-window@500",
        "recomp-extractive",
        "selective-context",
    ):
        out = rungs[name](blocks, 0)
        pre_in = [b.text for b in blocks if b.stability is not Stability.VOLATILE]
        pre_out = [b.text for b in out if b.stability is not Stability.VOLATILE]
        assert pre_in == pre_out
        assert sum(len(b.text) for b in out) <= tot0

    # keep-last-k-turns is the cache-breaking memory baseline: it rewrites HISTORY,
    # keeping only the most recent k entries (test on a synthetic long history)
    from distil.trajectory import (
        Block,
        Kind,
    )  # Stability already imported at module level

    hist = Block(
        "h",
        Kind.HISTORY,
        "\n\n".join(f"[msg{i}] turn {i}" for i in range(10)),
        Stability.SETTLING,
    )
    synth = [
        Block("s", Kind.SYSTEM, "policy", Stability.STABLE),
        hist,
        Block("o", Kind.TOOL_OUTPUT, "obs", Stability.VOLATILE),
    ]
    out = rungs["keep-last-3-turns"](synth, 0)
    hist_out = next(b.text for b in out if b.kind is Kind.HISTORY)
    assert hist_out.count("[msg") == 3  # only the last 3 entries survive
    assert "earlier turns dropped" in hist_out


def test_longllmlingua_threads_question_through(monkeypatch):
    """Regression: the LongLLMLingua adapter must pass a non-empty ``question=`` to
    ``compress_prompt`` — its rank_method="longllmlingua" path asserts without one, and
    the bare ``except`` would silently swallow that into a misleading no-op (0% savings)
    row. We inject a fake ``llmlingua`` so the real Llama-2 backbone never loads, then
    assert the standing (non-volatile) context reaches the call as the question. Against
    the pre-fix code (no ``question=``) ``recorded["question"]`` is unset → this fails.
    """
    import sys
    import types

    from distil.trajectory import Block, Kind, Stability

    recorded: dict = {}

    class _Recorder:
        def __init__(self, *a, **k):
            pass

        def compress_prompt(self, *a, **k):
            recorded.update(k)
            recorded["pos_args"] = a
            return {"compressed_prompt": "x"}  # strictly shorter → _map_volatile keeps it

    fake = types.ModuleType("llmlingua")
    fake.PromptCompressor = _Recorder
    monkeypatch.setitem(sys.modules, "llmlingua", fake)

    bl = _load_baselines_mod()
    strat = bl.longllmlingua(rate=0.5)
    assert strat is not None  # fake loads → factory returns a strategy

    blocks = [
        Block(
            "sys",
            Kind.SYSTEM,
            "ISSUE: the refund flow double-charges customers",
            Stability.STABLE,
        ),
        Block("obs", Kind.TOOL_OUTPUT, "log line " * 200, Stability.VOLATILE),
    ]
    out = strat(blocks, 0)

    # the question was actually threaded through (this is what the bug dropped)…
    assert recorded.get("question"), "question= was not passed to compress_prompt"
    # …and it is the standing context (the SYSTEM issue), not the volatile tail compressed
    assert "refund flow double-charges" in recorded["question"]
    assert "log line" not in recorded["question"]
    # and the volatile block was compressed using it
    assert any(b.text == "x" for b in out)


def test_strip_question_recovers_compressed_context():
    """Unit: LLMLingua assembles ``compressed_prompt`` = compressed-context + the
    verbatim question; we must splice the question back out so the block can shrink."""
    bl = _load_baselines_mod()
    q = "SYSTEM POLICY\nISSUE: the bug report, quite long"
    assert bl._strip_question("kept ctx\n\n" + q, q) == "kept ctx"  # question after
    assert bl._strip_question(q + "\n\nkept ctx", q) == "kept ctx"  # question before
    assert bl._strip_question("no question here", q) == "no question here"  # absent → as-is


def test_longllmlingua_strips_question_so_block_shrinks(monkeypatch):
    """Regression for the silent no-op: ``compress_prompt`` returns the compressed
    context with the (uncompressed) question appended. The OLD code returned that whole
    string as the new volatile block, which — being the long question plus context —
    was bigger than the original, so reject-if-bigger discarded it every time (0%
    savings that read as 'no compression'). After the fix the question is spliced out,
    the block actually shrinks, and ``_map_volatile`` keeps it."""
    import sys
    import types

    from distil.trajectory import Block, Kind, Stability

    long_question = "SYSTEM POLICY " * 50  # non-volatile context, deliberately long

    class _Fake:
        def __init__(self, *a, **k):
            pass

        def compress_prompt(self, *a, **k):
            # mimic real output: a SHORT compressed context + the verbatim question
            return {"compressed_prompt": "tiny ctx\n\n" + k["question"]}

    fake = types.ModuleType("llmlingua")
    fake.PromptCompressor = _Fake
    monkeypatch.setitem(sys.modules, "llmlingua", fake)

    bl = _load_baselines_mod()
    strat = bl.longllmlingua(rate=0.5)
    blocks = [
        Block("s", Kind.SYSTEM, long_question, Stability.STABLE),
        Block("o", Kind.TOOL_OUTPUT, "X" * 400, Stability.VOLATILE),  # 400-char tail
    ]
    out = strat(blocks, 0)
    vol = next(b.text for b in out if b.id == "o")
    assert vol == "tiny ctx"  # question spliced out, compressed context kept
    assert len(vol) < 400  # the block actually shrank (the no-op bug is gone)
    assert long_question.strip() not in vol  # the question did not leak into the block


def test_head_to_head_distil_certifies_aggressive_baseline_does_not():
    prove = _load_prove()
    bl = _load_baselines_mod()
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    entries += realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    gold = realtrace.gold_actions(entries)
    ladder = default_ladder()
    baselines = bl.load_baselines(include_real=False)

    class _Cache:
        def __init__(self):
            self.r = SmokeRunner()

        def decide(self, blocks, restore=None):
            return self.r.decide(blocks)

        def prefetch(self, requests, workers=1):
            pass

    matrix = prove.build_matrix(entries, _Cache(), ladder, gold, baselines=baselines)
    rows = {r["method"]: r for r in prove.head_to_head(matrix, ladder, alpha=0.2, delta=0.05)}
    assert "recomp-extractive" in rows and "lossless" in rows  # both graded together
    assert rows["lossless"]["certifies"] is True  # reversible digest holds the decision
    # an aggressive lossy baseline saves more but flips decisions → cannot certify
    assert rows["recomp-extractive"]["savings"] > rows["lossless"]["savings"]
    assert rows["recomp-extractive"]["certifies"] is False


# --------------------------------------------------------------------------- #
# report → LaTeX filler
# --------------------------------------------------------------------------- #


def _load_r2l():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "report_to_latex.py"
    spec = importlib.util.spec_from_file_location("report_to_latex", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_to_latex_fragments():
    r2l = _load_r2l()
    rep = {
        "frontier": [
            {"level": "lossless", "n": 10, "decision_change": 0.0, "savings": 0.16},
            {"level": "truncate@120", "n": 10, "decision_change": 0.5, "savings": 0.30},
        ],
        "head_to_head": [
            {
                "method": "lossless",
                "kind": "distil",
                "savings": 0.16,
                "decision_change": 0.0,
                "certifies": True,
            },
            {
                "method": "llmlingua-2",
                "kind": "baseline",
                "savings": 0.40,
                "decision_change": 0.2,
                "certifies": False,
            },
        ],
        "coverage": {
            "alpha": 0.05,
            "delta": 0.05,
            "method": "ltt",
            "reps": 500,
            "certified_frac": 1.0,
            "empirical_coverage": 0.99,
            "target_coverage": 0.95,
            "mean_realized_risk": 0.01,
            "mean_test_savings": 0.16,
        },
        "task_success": {
            "n": 50,
            "baseline_success": 0.8,
            "levels": [
                {
                    "level": "lossless",
                    "savings": 0.16,
                    "retained_success": 0.8,
                    "ci_low": 0.7,
                    "ci_high": 0.9,
                }
            ],
        },
        "shift": [
            {
                "held_out_domain": "retail",
                "certified": "lossless",
                "realized_risk": 0.02,
                "savings": 0.15,
                "held_within_alpha": True,
            }
        ],
    }
    macros = r2l.macros(rep)
    assert "\\renewcommand{\\HLsavings}{16.0\\%}" in macros
    h2h = r2l.head_to_head(rep)
    assert "llmlingua-2" in h2h and "\\checkmark" in h2h and "$\\times$" in h2h
    assert "\\begin{tabular}" in h2h and "\\bottomrule" in h2h
    # underscores in method names must be LaTeX-escaped (\_)
    assert r2l._tex("truncate@500_x") == "truncate@500\\_x"
    for fn in (r2l.frontier, r2l.coverage, r2l.task_success, r2l.shift):
        out = fn(rep)
        assert out and "\\" in out  # produced LaTeX, didn't crash


def test_e5_macros_prefix_and_skips_absent_methods():
    r2l = _load_r2l()
    rep = {
        "head_to_head": [
            {
                "method": "recency-window@500",
                "kind": "baseline",
                "savings": 0.16,
                "decision_change": 0.085,
                "certifies": True,
            },
            {
                "method": "longllmlingua",
                "kind": "baseline",
                "savings": 0.057,
                "decision_change": 0.035,
                "certifies": True,
            },
            # llmlingua-2, recomp, lossless, truncate@120, byte-exact all ABSENT here
        ],
        "coverage": {"empirical_coverage": 0.993},
    }
    out = r2l.e5_macros(rep, prefix="Orig")
    # cited methods present in the report get prefixed DC + Sav macros
    assert "\\renewcommand{\\OrigRecencyDC}{8.5\\%}" in out
    assert "\\renewcommand{\\OrigRecencySav}{16.0\\%}" in out
    assert "\\renewcommand{\\OrigLongLLDC}{3.5\\%}" in out
    assert "\\renewcommand{\\OrigCoverage}{99.3\\%}" in out
    # methods absent from this report are silently skipped (no macro emitted)
    assert "LLMtwo" not in out and "TruncShort" not in out and "ByteExact" not in out
    # a different prefix renames every macro
    assert "\\ShufRecencyDC" in r2l.e5_macros(rep, prefix="Shuf")


# --- honest-denominator + guards (added with the real-run hardening) ---------- #


def test_frontier_reports_effective_and_trivial_fields():
    prove, matrix, ladder = _matrix()
    rows = {r["level"]: r for r in prove.e1_frontier(matrix, ladder)}
    for r in rows.values():
        # every row carries the honest denominator so no-op turns can't inflate equivalence
        assert "effective_n" in r and "trivial_frac" in r and "decision_change_effective" in r
        assert 0.0 <= r["trivial_frac"] <= 1.0
        assert r["effective_n"] <= r["n"]
    # byte-exact changes no text on any turn → 100% trivial, 0 effective turns
    assert rows["byte-exact"]["trivial_frac"] == 1.0
    assert rows["byte-exact"]["effective_n"] == 0


def test_aa_control_floor_is_zero_for_deterministic_grader():
    """--aa-control is a provable no-op under a deterministic grader: the second
    base draw is identical, so the A/A floor is 0 and each level's excess equals
    its raw decision_change (mirrors the shipped certify-gate control)."""
    prove = _load_prove()
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    gold = realtrace.gold_actions(entries)
    ladder = default_ladder()

    class _DetCache:  # deterministic: same answer regardless of the aa variant
        def __init__(self):
            self.r = SmokeRunner()

        def decide(self, blocks, restore=None, variant=""):
            return self.r.decide(blocks)

        def prefetch(self, requests, workers=1):
            pass

    matrix = prove.build_matrix(entries, _DetCache(), ladder, gold, aa_control=True)
    assert all("aa_loss" in tr for rec in matrix.values() for tr in rec["turns"])
    rows = prove.e1_frontier(matrix, ladder)
    assert all(r["aa_floor"] == 0.0 for r in rows)
    assert all(r["decision_change_vs_floor"] == r["decision_change"] for r in rows)


def test_aa_control_subtracts_a_real_self_disagreement_floor():
    """When the grader disagrees with ITSELF, that floor is subtracted from every
    level's decision_change — excess is clamped at 0, so a level that only tracks
    the grader's own noise reads 0% attributable to compression."""
    prove = _load_prove()
    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    gold = realtrace.gold_actions(entries)
    ladder = default_ladder()

    class _StochCache:
        # base and every compression grade to "a"; the aa variant flips to "b"
        # on every turn → a 100% self-disagreement floor. No level can then show
        # excess divergence (they all match base), so every vs-floor is 0.
        def decide(self, blocks, restore=None, variant=""):
            return "b" if variant == "aa" else "a"

        def prefetch(self, requests, workers=1):
            pass

    matrix = prove.build_matrix(entries, _StochCache(), ladder, gold, aa_control=True)
    rows = prove.e1_frontier(matrix, ladder)
    assert all(r["aa_floor"] == 1.0 for r in rows)  # total self-disagreement
    assert all(r["decision_change"] == 0.0 for r in rows)  # every level matches base
    assert all(r["decision_change_vs_floor"] == 0.0 for r in rows)  # clamped, no excess


def test_aa_control_absent_by_default():
    """Without aa_control the matrix and frontier carry no A/A fields — default
    behavior and cost are unchanged."""
    prove, matrix, ladder = _matrix()
    assert all("aa_loss" not in tr for rec in matrix.values() for tr in rec["turns"])
    assert all("aa_floor" not in r for r in prove.e1_frontier(matrix, ladder))


def test_e4_flags_nonevidential_degenerate_outcomes():
    prove, matrix, ladder = _matrix()
    # force a degenerate outcome label set (all True) — mirrors swe-hf resolved=True
    for rec in matrix.values():
        rec["success"] = True
    e4 = prove.e4_task_success(matrix, ladder, seed=0, boot=50)
    assert e4 is not None and e4["outcome_evidential"] is False


def test_report_to_latex_refuses_smoke_run(tmp_path):
    import json
    import subprocess
    import sys

    rep = tmp_path / "smoke.json"
    rep.write_text(json.dumps({"args": {"runner": "smoke", "samples": 1}, "frontier": []}))
    script = Path(__file__).resolve().parent.parent / "benchmarks" / "report_to_latex.py"
    out = subprocess.run([sys.executable, str(script), str(rep)], capture_output=True, text=True)
    assert out.returncode != 0
    assert "smoke" in (out.stderr + out.stdout).lower()


def test_available_actions_parses_tool_declarations():
    """The decision tool's action enum comes from the context's real tool menu."""
    from distil.replay.prompts import available_actions
    from distil.trajectory import Block, Kind, Stability

    tools = Block(
        "tools",
        Kind.TOOLS,
        "AVAILABLE TOOLS (json schema, abbreviated):\n"
        "- lookup_order(order_id): returns order status.\n"
        "- kb_search(query): searches the KB.\n"
        "- issue_refund(order_id, amount, method): posts a refund.\n"
        "- kb_search(query): duplicate declaration.\n",
        Stability.STABLE,
    )
    prose = Block("sys", Kind.SYSTEM, "- not_a_tool(x): wrong kind", Stability.STABLE)
    assert available_actions([tools, prose]) == ["lookup_order", "kb_search", "issue_refund"]
    assert available_actions([prose]) == []  # no TOOLS block -> free-string fallback


# --------------------------------------------------------------------------- #
# gate_check — pure-function unit tests (no network)
# --------------------------------------------------------------------------- #


def test_gate_check_passes():
    prove = _load_prove()
    cov = {
        "certified_frac": 0.8,
        "empirical_coverage": 0.96,
        "mean_realized_risk": 0.05,
    }
    ok, msg = prove.gate_check(cov, alpha=0.2, delta=0.05)
    assert ok
    assert "GATE PASS" in msg


def test_gate_check_fails_no_certification():
    prove = _load_prove()
    cov = {"certified_frac": 0.0, "empirical_coverage": 0.0, "mean_realized_risk": 1.0}
    ok, msg = prove.gate_check(cov, alpha=0.2, delta=0.05)
    assert not ok
    assert "certified_frac=0.0" in msg


def test_gate_check_fails_undercoverage():
    prove = _load_prove()
    cov = {
        "certified_frac": 0.8,
        "empirical_coverage": 0.80,
        "mean_realized_risk": 0.05,
    }
    ok, msg = prove.gate_check(cov, alpha=0.2, delta=0.05)
    assert not ok
    assert "empirical_coverage" in msg


def test_gate_check_fails_realized_risk():
    prove = _load_prove()
    cov = {
        "certified_frac": 0.8,
        "empirical_coverage": 0.97,
        "mean_realized_risk": 0.25,  # above alpha=0.20
    }
    ok, msg = prove.gate_check(cov, alpha=0.2, delta=0.05)
    assert not ok
    assert "mean_realized_risk" in msg


def test_gate_check_boundary_exactly_at_threshold():
    prove = _load_prove()
    # exactly at threshold (floating-point tolerance in gate_check)
    cov = {"certified_frac": 0.5, "empirical_coverage": 0.95, "mean_realized_risk": 0.20}
    ok, _ = prove.gate_check(cov, alpha=0.2, delta=0.05)
    assert ok  # at boundary should pass


def test_gate_mode_exits_zero_on_passing_smoke_run():
    """End-to-end: smoke runner at α=0.20 should satisfy the gate (fixture dataset)."""
    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "benchmarks" / "prove.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            "fixtures",
            "--runner",
            "smoke",
            "--alpha",
            "0.20",
            "--delta",
            "0.05",
            "--reps",
            "50",
            "--gate",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"expected 0, got {result.returncode}\n{result.stdout}\n{result.stderr}"
    )
    assert "GATE PASS" in result.stdout


def test_gate_mode_exits_nonzero_on_impossible_threshold():
    """End-to-end: α=0.0 is impossible on a finite dataset → gate must fail."""
    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "benchmarks" / "prove.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            "fixtures",
            "--runner",
            "smoke",
            "--alpha",
            "0.0",
            "--delta",
            "0.05",
            "--reps",
            "20",
            "--gate",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, f"expected non-zero exit\n{result.stdout}\n{result.stderr}"
    assert "GATE FAIL" in result.stdout


def test_anthropic_runner_constrains_action_to_available_tools():
    """The runner passes the parsed tool menu as the action enum; the module
    constant is never mutated (deepcopy)."""
    from types import SimpleNamespace

    from distil.replay import anthropic_runner as ar
    from distil.trajectory import Block, Kind, Stability

    seen = {}

    class _FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            blk = SimpleNamespace(type="tool_use", input={"action": "kb_search", "target": "t"})
            return SimpleNamespace(content=[blk])

    client = SimpleNamespace(messages=_FakeMessages())
    runner = ar.AnthropicRunner(client=client)
    blocks = [
        Block("tools", Kind.TOOLS, "- kb_search(q): x\n- issue_refund(o): y", Stability.STABLE),
        Block("obs", Kind.TOOL_OUTPUT, "output", Stability.VOLATILE),
    ]
    runner.decide(blocks)
    enum = seen["tools"][0]["input_schema"]["properties"]["action"].get("enum")
    assert enum == ["kb_search", "issue_refund"]
    assert "enum" not in ar._DECISION_TOOL["input_schema"]["properties"]["action"]


# --------------------------------------------------------------------------- #
# current SWE-agent .traj (top-level environment/trajectory/history/info)
# --------------------------------------------------------------------------- #

_TRAJ_SYSTEM = (
    "SETTING: you are an autonomous programmer.\n"
    "open:\n  docstring: opens a file\n  signature: open <path> [<line_number>]\n"
    "goto:\n  docstring: moves the window\n  signature: goto <line_number>\n"
    "edit:\n  docstring: replaces lines\n  signature: edit <start_line>:<end_line>\n"
)


def _traj(tmp_path):
    def a(cmd):
        return {"role": "assistant", "content": f"thinking about it\n\n```\n{cmd}\n```"}

    history = [
        {"role": "system", "content": _TRAJ_SYSTEM},
        {"role": "user", "content": "DEMO issue", "is_demo": True},
        {"role": "assistant", "content": "```\nopen demo.py\n```", "is_demo": True},
        {"role": "user", "content": "ISSUE: pagination drops the last page"},
        a("find_file pager.py"),
        {"role": "user", "content": "Found 1 match: src/pager.py"},
        a("open src/pager.py"),
        {
            "role": "user",
            "content": "[File: src/pager.py]\n1:def pages(n, k):\n2:    return n // k",
        },
        a("edit 2:2"),
        {"role": "user", "content": "File updated."},
        a("python -m pytest tests/test_pager.py"),
    ]
    doc = {
        "environment": "swe_main",
        "trajectory": [{"action": "find_file pager.py\n", "observation": "Found 1 match"}],
        "history": history,
        "info": {"exit_status": "submitted", "submission": "diff --git ..."},
    }
    p = tmp_path / "proj__pager-1.traj"
    p.write_text(__import__("json").dumps(doc))
    return p


def test_swe_traj_history_builds_correct_decision_points(tmp_path):
    from distil.replay import prompts
    from distil.trajectory import Kind

    (e,) = realtrace.load_swe_bench(_traj(tmp_path))
    turns = e.trajectory.turns
    # the first action (issue only, nothing observed yet) is not a decision point
    assert len(turns) == 3
    assert realtrace.validate_real([e]) == []
    gold = realtrace.gold_actions([e])
    # the gold is the NEXT action — not the one that produced the observation
    assert [
        (gold[(e.trajectory.id, i)].action, gold[(e.trajectory.id, i)].target) for i in range(3)
    ] == [
        ("open", "src/pager.py"),
        ("edit", "2:2"),
        ("bash", "python -m pytest tests/test_pager.py"),
    ]
    t = turns[1]
    kinds = [(b.kind, b.stability) for b in t.blocks]
    assert kinds[:3] == [
        (Kind.SYSTEM, Stability.STABLE),
        (Kind.TOOLS, Stability.STABLE),
        (Kind.USER, Stability.STABLE),
    ]
    texts = [b.text for b in t.blocks]
    assert texts[2] == "ISSUE: pagination drops the last page"
    assert not any("DEMO" in x for x in texts)  # demo messages are the few-shot, not this run
    # prior (action, observation) pairs in order, the newest observation last and VOLATILE
    assert "find_file pager.py" in texts[3] and texts[4] == "Found 1 match: src/pager.py"
    assert "open src/pager.py" in texts[5]
    assert t.blocks[-1].kind is Kind.TOOL_OUTPUT and t.blocks[-1].stability is Stability.VOLATILE
    assert t.blocks[-1].text.startswith("[File: src/pager.py]")
    assert [b.stability for b in t.blocks[3:-1]] == [Stability.SETTLING] * 3
    # real SWE-agent command names in a TOOLS block the decision tool can constrain to
    assert prompts.available_actions(t.blocks) == ["open", "goto", "edit", "bash"]
    # an earlier observation's block is byte-identical across turns (cacheable prefix)
    assert turns[2].blocks[4].text == t.blocks[4].text and turns[2].blocks[4].id == t.blocks[4].id
    assert realtrace.resolved_status(e) is True


def test_swe_old_fixture_shape_unchanged():
    entries = realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    first = entries[0].trajectory.turns[0]
    assert first.blocks[0].text.startswith("You are a software engineer")
    assert first.blocks[1].text.startswith("ISSUE:\n")


# --------------------------------------------------------------------------- #
# the live certifier default
# --------------------------------------------------------------------------- #


def test_live_certifier_defaults_to_the_measured_pair():
    from distil.replay.anthropic_runner import AnthropicRunner, effort_for

    r = AnthropicRunner()
    assert (r.model, r.effort) == ("claude-sonnet-5-5", "low")
    assert effort_for(None, None) == "low"
    assert effort_for("claude-sonnet-5-5", None) == "low"
    # another model gets no output_config unless asked: haiku-4-5 400s on effort
    assert effort_for("claude-haiku-4-5", None) is None
    assert effort_for("claude-haiku-4-5", "none") is None
    assert effort_for("claude-opus-4-8", "high") == "high"


def test_effort_none_sends_no_output_config():
    from types import SimpleNamespace

    from distil.replay.anthropic_runner import AnthropicRunner
    from distil.trajectory import Block, Kind

    seen = []

    class C:
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kw):
            seen.append(kw)
            return SimpleNamespace(
                content=[SimpleNamespace(type="tool_use", input={"action": "a", "target": "b"})]
            )

    blocks = [Block("o", Kind.TOOL_OUTPUT, "x")]
    AnthropicRunner(client=C(), effort=None).decide(blocks)
    AnthropicRunner(client=C()).decide(blocks)
    assert "output_config" not in seen[0]
    assert seen[1]["output_config"] == {"effort": "low"} and seen[1]["model"] == "claude-sonnet-5-5"


def test_cli_live_runner_honours_model_and_effort():
    import argparse

    from distil.cli import _anthropic_runner

    r = _anthropic_runner(argparse.Namespace(model=None, effort=None), samples=3)
    assert (r.model, r.effort, r.samples) == ("claude-sonnet-5-5", "low", 3)
    r = _anthropic_runner(argparse.Namespace(model="claude-haiku-4-5", effort=None))
    assert (r.model, r.effort) == ("claude-haiku-4-5", None)
    r = _anthropic_runner(argparse.Namespace(model="claude-opus-4-8", effort="high"))
    assert (r.model, r.effort) == ("claude-opus-4-8", "high")
    r = _anthropic_runner(argparse.Namespace())  # a namespace without the flags
    assert r.model == "claude-sonnet-5-5"


def test_every_live_command_accepts_model_and_effort():
    from distil.cli import build_parser

    p = build_parser()
    for cmd in ("certify", "eval", "benchmark", "frontier", "conformal"):
        a = p.parse_args([cmd, "--runner", "anthropic", "--model", "m", "--effort", "none"])
        assert (a.model, a.effort) == ("m", "none"), cmd
        a = p.parse_args([cmd])
        assert (a.model, a.effort) == (None, None), cmd


def _load_history(tmp_path, history, **extra):
    import json

    p = tmp_path / "proj__fc-1.traj"
    p.write_text(json.dumps({"environment": "swe_main", "history": history, "info": {}, **extra}))
    (e,) = realtrace.load_swe_bench(p)
    gold = realtrace.gold_actions([e])
    return e, [
        (gold[(e.trajectory.id, t.index)].action, gold[(e.trajectory.id, t.index)].target)
        for t in e.trajectory.turns
    ]


def test_swe_traj_function_calling_history(tmp_path):
    from distil.replay import prompts
    from distil.trajectory import Kind

    def call(i, name, **args):
        import json

        fn = {"name": name, "arguments": json.dumps(args)}
        return {
            "role": "assistant",
            "content": "thinking",
            "tool_calls": [{"id": i, "function": fn}],
        }

    history = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "ISSUE: bug"},
        call("c1", "bash", command="ls src"),
        {"role": "tool", "content": "pager.py", "tool_call_ids": ["c1"]},
        call("c2", "str_replace_editor", command="view", path="src/pager.py"),
        {"role": "tool", "content": "1 def pages()", "tool_call_ids": ["c2"]},
        call("c3", "bash", command="pytest -q"),
    ]
    e, golds = _load_history(tmp_path, history)
    # role "tool" is an observation; the action comes from tool_calls, not the text
    assert golds == [("str_replace_editor", "view"), ("bash", "pytest -q")]
    t = e.trajectory.turns[1]
    assert t.blocks[-1].kind is Kind.TOOL_OUTPUT and t.blocks[-1].text == "1 def pages()"
    assert prompts.available_actions(t.blocks) == ["str_replace_editor", "bash"]
    # the agent saw its own call, so its history block shows it
    assert "```\nls src\n```" in t.blocks[3].text


def test_swe_traj_action_is_the_last_fence_not_quoted_code(tmp_path):
    history = [
        {"role": "system", "content": "signature: open <path>"},
        {"role": "user", "content": "ISSUE: bug"},
        {"role": "assistant", "content": "```\nopen a.py\n```"},
        {"role": "user", "content": "[File: a.py]"},
        {
            "role": "assistant",
            "content": "The issue says:\n```python\nprint(pages(10, 5))\n```\nLet me run it.\n"
            "```bash\npython repro.py\n```",
        },
        {"role": "user", "content": "2"},
        {"role": "assistant", "content": "```bash\nopen b.py\n```"},
    ]
    _, golds = _load_history(tmp_path, history)
    assert golds == [("bash", "python repro.py"), ("open", "b.py")]


def test_swe_traj_action_field_wins(tmp_path):
    history = [
        {"role": "user", "content": "ISSUE: bug"},
        {"role": "assistant", "content": "```\nls\n```", "action": "ls\n"},
        {"role": "user", "content": "a.py"},
        {"role": "assistant", "content": "```python\nx = 1\n```", "action": "python -m pytest\n"},
    ]
    _, golds = _load_history(tmp_path, history)
    assert golds == [("bash", "python -m pytest")]


def test_swe_traj_empty_history_falls_through_to_steps(tmp_path):
    _, golds = _load_history(
        tmp_path,
        [{"role": "system", "content": "s"}],
        trajectory=[{"action": "ls src/", "observation": "pager.py"}],
    )
    assert golds == [("ls", "src/")]


def test_runner_effort_resolves_per_model_when_omitted():
    from distil.replay.anthropic_runner import AnthropicRunner

    assert AnthropicRunner(model="claude-haiku-4-5").effort is None  # haiku 400s on effort
    assert AnthropicRunner(model="claude-sonnet-5-5").effort == "low"
    assert AnthropicRunner(model="claude-haiku-4-5", effort="high").effort == "high"
    assert AnthropicRunner(effort=None).effort is None  # explicit None still means none


def test_render_version_is_part_of_the_prove_cache_key(monkeypatch):
    from distil.replay import prompts
    from distil.trajectory import Block, Kind

    prove = _load_prove()
    blocks = [Block("o", Kind.TOOL_OUTPUT, "x")]
    k = prove.DecisionCache._key(blocks)
    monkeypatch.setattr(prompts, "RENDER_VERSION", prompts.RENDER_VERSION + 1)
    assert prove.DecisionCache._key(blocks) != k


def test_certify_json_records_the_live_graders_model_and_effort(monkeypatch, capsys):
    import json
    from types import SimpleNamespace

    from distil.cli import build_parser
    from distil.replay import anthropic_runner as ar

    class C:
        def __init__(self):
            self.messages = self

        def create(self, **kw):
            return SimpleNamespace(
                content=[SimpleNamespace(type="tool_use", input={"action": "a", "target": "b"})]
            )

    monkeypatch.setattr(ar.AnthropicRunner, "_ensure_client", lambda self: C())
    args = build_parser().parse_args(["certify", "--runner", "anthropic", "--json"])
    args.func(args)
    grader = json.loads(capsys.readouterr().out)["grader"]
    assert (grader["model"], grader["effort"]) == ("claude-sonnet-5-5", "low")
    args = build_parser().parse_args(
        ["certify", "--runner", "anthropic", "--json", "--model", "claude-haiku-4-5"]
    )
    args.func(args)
    grader = json.loads(capsys.readouterr().out)["grader"]
    assert (grader["model"], grader["effort"]) == ("claude-haiku-4-5", None)
    # the published schema (additionalProperties: false) admits the new fields
    schema = json.loads((FIX.parent.parent / "schemas" / "eval-record.schema.json").read_text())
    assert {"model", "effort"} <= set(schema["properties"]["grader"]["properties"])


def test_offline_records_carry_no_grader_model():
    from distil.evalrecord import describe_grader

    assert "model" not in describe_grader("deterministic")
    from distil.conformal import _grader_name
    from distil.replay.anthropic_runner import AnthropicRunner

    assert _grader_name(AnthropicRunner()) == "anthropic (claude-sonnet-5-5, effort=low)"


# --------------------------------------------------------------------------- #
# the nightly fixtures ask a question the grader can answer
# --------------------------------------------------------------------------- #


def test_available_actions_reads_a_json_tool_list():
    """τ-bench ships tools as JSON; unparsed, the grader free-types action names."""
    import json as _json

    from distil.replay.prompts import available_actions
    from distil.trajectory import Block, Kind, Stability

    def tools(obj):
        return [Block("t", Kind.TOOLS, _json.dumps(obj), Stability.STABLE)]

    assert available_actions(tools([{"name": "a", "args": []}, {"name": "b"}])) == ["a", "b"]
    assert available_actions(tools([{"type": "function", "function": {"name": "c"}}])) == ["c"]
    assert available_actions(tools({"not": "a list"})) == []


def test_every_fixture_gold_action_is_on_the_menu_and_answers_its_context():
    from distil.replay.prompts import available_actions

    entries = realtrace.load_tau_bench(FIX / "tau_bench_sample.json")
    entries += realtrace.load_swe_bench(FIX / "swe_bench_sample.json")
    gold = realtrace.gold_actions(entries)
    for e in entries:
        for t in e.trajectory.turns:
            g = gold[(e.trajectory.id, t.index)]
            assert g.action in available_actions(t.blocks), (e.trajectory.id, t.index)
            # the command whose output the grader is shown is never the expected answer
            assert not t.blocks[-1].text.startswith(f"$ {g.action} ")
