"""Per-content-type keep policy tests.

Covers classify() kind detection, must_keep() per kind, summarize_dropped(),
and digest() integration with TRACEBACK frame preservation and DIFF hunk headers.
"""

from __future__ import annotations

from distil.compress.keep_policy import (
    ContentKind,
    classify,
    identifier_lines,
    must_keep,
    summarize_dropped,
)
from distil.compress.tier1 import digest


# ---- classify ----------------------------------------------------------------


def test_classify_log_vitest():
    text = "\n".join(
        [
            "RUN v1.6.0",
            "✓ auth.test.ts (3 tests) 5ms",
            " Test Files  188 passed (188)",
            "      Tests  1955 passed (1955)",
            " Duration  3.21s",
        ]
    )
    assert classify(text) is ContentKind.LOG


def test_classify_traceback():
    tb = 'Traceback (most recent call last):\n  File "app.py", line 7, in main\nValueError: boom'
    assert classify(tb) is ContentKind.TRACEBACK


def test_classify_diff():
    patch = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,4 @@\n context"
    assert classify(patch) is ContentKind.DIFF


def test_classify_generic():
    assert classify("ordinary prose\nno signals here") is ContentKind.GENERIC


def test_classify_log_wins_over_traceback():
    # A failing test log has both a traceback AND a verdict — LOG wins so the
    # summary is pinned and the frames are caught via the generic error net.
    text = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 7, in main\n'
        "ValueError: boom\n"
        "  Tests  3 failed | 1952 passed (1955)"
    )
    assert classify(text) is ContentKind.LOG


# ---- must_keep — GENERIC -----------------------------------------------------


def test_generic_keeps_decision_and_errors():
    assert must_keep("DECISION: do X", ContentKind.GENERIC)
    assert must_keep("ERROR: boom", ContentKind.GENERIC)
    assert must_keep("warn: low disk", ContentKind.GENERIC)
    assert not must_keep("ordinary prose line", ContentKind.GENERIC)
    assert not must_keep("      Tests  1955 passed (1955)", ContentKind.GENERIC)


# ---- must_keep — LOG ---------------------------------------------------------


def test_log_policy_keeps_verdict_lines():
    for line in [
        "      Tests  1955 passed (1955)",  # vitest
        " Test Files  188 passed (188)",  # vitest files
        "Tests:       1955 passed, 1955 total",  # jest
        "===== 1955 passed in 12.34s =====",  # pytest === summary
        "test result: ok. 42 passed; 0 failed; 0 ignored",  # cargo
        "  1955 passing",  # mocha
        "ok  \tgithub.com/x/y\t0.02s",  # go ok
        "PASS",  # go bare PASS
        "--- FAIL: TestFoo (0.00s)",  # go subtest
        "BUILD SUCCESSFUL in 3s",  # gradle/maven
        "process exited with exit code 1",  # exit status
    ]:
        assert must_keep(line, ContentKind.LOG), f"verdict dropped: {line!r}"


def test_log_policy_does_not_over_keep_per_test_lines():
    # Individual passing test lines should be droppable (no error word, no verdict).
    assert not must_keep(" ✓ src/a.test.ts (3 tests) 5ms", ContentKind.LOG)
    assert not must_keep("  Duration  3.21s", ContentKind.LOG)


# ---- must_keep — TRACEBACK ---------------------------------------------------


def test_traceback_policy_keeps_frames():
    assert must_keep('  File "a.py", line 3, in f', ContentKind.TRACEBACK)
    assert must_keep("Traceback (most recent call last):", ContentKind.TRACEBACK)
    assert not must_keep("some plain middle line", ContentKind.TRACEBACK)
    assert not must_keep("    x = foo()", ContentKind.TRACEBACK)


# ---- must_keep — DIFF --------------------------------------------------------


def test_diff_policy_keeps_hunk_and_file_headers():
    assert must_keep("@@ -1,3 +1,4 @@", ContentKind.DIFF)
    assert must_keep("diff --git a/x b/x", ContentKind.DIFF)
    assert must_keep("--- a/x.py", ContentKind.DIFF)
    assert must_keep("+++ b/x.py", ContentKind.DIFF)
    assert not must_keep(" unchanged context line", ContentKind.DIFF)
    assert not must_keep("+added line", ContentKind.DIFF)
    assert not must_keep("-removed line", ContentKind.DIFF)


# ---- summarize_dropped -------------------------------------------------------


def test_summarize_dropped_counts_error_and_warn():
    lines = ["ERROR boom", "ERROR again", "WARN careful", "ordinary line", "another ordinary"]
    s = summarize_dropped(lines)
    assert "2 error" in s
    assert "1 warn" in s


def test_summarize_dropped_empty_when_no_flagged():
    # A fold with only mundane lines needs no annotation.
    assert summarize_dropped(["plain line", "another plain"]) == ""


# ---- digest integration — TRACEBACK frames survive ---------------------------


def test_traceback_frames_survive_digest():
    lines = ["start of output", ""]
    lines += [f"filler line {i}" for i in range(20)]
    lines += [
        "Traceback (most recent call last):",
        '  File "app.py", line 42, in run',
        '  File "lib.py", line 7, in call',
        "RuntimeError: connection refused",
    ]
    lines += [f"more filler {i}" for i in range(20)]
    lines += ["end"]
    text = "\n".join(lines)

    d, changed = digest(text)
    assert changed
    assert 'File "app.py", line 42, in run' in d, "stack frame dropped"
    assert 'File "lib.py", line 7, in call' in d, "stack frame dropped"
    assert "RuntimeError: connection refused" in d


# ---- digest integration — DIFF hunk headers survive -------------------------


def test_diff_hunk_headers_survive_digest():
    lines = ["diff --git a/foo.py b/foo.py", "--- a/foo.py", "+++ b/foo.py"]
    lines += ["@@ -1,3 +1,4 @@"]
    lines += [" context line"] * 5
    lines += ["+added line"]
    lines += [" context line"] * 5
    lines += ["@@ -10,3 +11,4 @@"]
    lines += [" context line"] * 5
    lines += ["-removed line"]
    lines += [" context line"] * 20
    lines += ["-- end of patch"]
    text = "\n".join(lines)

    d, changed = digest(text)
    assert changed
    assert "diff --git a/foo.py b/foo.py" in d
    assert "@@ -1,3 +1,4 @@" in d, "first hunk header dropped"
    assert "@@ -10,3 +11,4 @@" in d, "second hunk header dropped"


# ---- digest integration — LOG verdict survives (regression) -----------------


def test_log_verdict_survives_digest():
    lines = ["RUN v1.6.0 /repo", ""]
    lines += [f"ERROR [Crypto] Decryption failed attempt {i}" for i in range(20)]
    lines += [f"WARN  [Auth] token near expiry {i}" for i in range(20)]
    lines += [""]
    lines += [" Test Files  188 passed (188)", "      Tests  1955 passed (1955)"]
    text = "\n".join(lines)

    d, changed = digest(text)
    assert changed
    assert "1955 passed" in d, "verdict dropped"
    assert "188 passed" in d, "file verdict dropped"


def test_url_lines_survive_digestion_every_kind():
    """URL-bearing lines are load-bearing for every content kind — live opus
    grading caught a digested report URL turning fetchurl into a websearch
    detour (EVALUATION.md 2.1)."""
    from distil.compress.keep_policy import ContentKind, must_keep
    from distil.compress.tier1 import digest

    line = "full report: https://www.ncei.noaa.gov/access/monitoring/monthly-report/global/202313"
    for kind in ContentKind:
        assert must_keep(line, kind), kind

    filler = [f"row {i}: ordinary unremarkable output line" for i in range(20)]
    text = "\n".join(filler[:10] + [line] + filler[10:])
    out, changed = digest(text)
    assert changed
    assert "https://www.ncei.noaa.gov" in out  # the URL survived the fold


def test_url_spam_is_still_bounded_by_shape_dedup():
    """A log spamming same-shape URLs must not defeat compression — must_keep
    routes URLs through tier1's per-shape repeat cap."""
    from distil.compress.tier1 import digest

    spam = "\n".join(f"GET https://health.internal/check/{i:04d} 200 OK in 3ms" for i in range(60))
    out, changed = digest(spam)
    assert changed
    assert len(out) < len(spam) / 2  # spam still folds


def test_generic_literals_match_the_regex_exactly() -> None:
    """The `_GENERIC_LITERALS` prefilter must be equivalent to `_GENERIC_RE`.

    `must_keep` skips the regex when no literal is present, so a word added to the
    pattern but not the tuple would be silently dropped from the keep net — a line
    that must survive compression would start folding away with no test failing.
    """
    from distil.compress.keep_policy import _GENERIC_LITERALS, _GENERIC_RE

    # The pattern is a pure literal alternation; the tuple must be exactly its arms.
    assert set(_GENERIC_RE.pattern.split("|")) == set(_GENERIC_LITERALS)


def test_summary_literals_cover_every_alternative() -> None:
    """Every string `_SUMMARY_RE` matches must contain a `_SUMMARY_LITERALS` entry.

    The prefilter is a NECESSARY condition: if the regex can match a line that
    contains none of the literals, `must_keep` returns False without ever running
    the regex and a test-summary line gets folded. One constructed positive per
    alternative in the pattern, plus case variants, since the regex is IGNORECASE.
    """
    from distil.compress.keep_policy import _SUMMARY_LITERALS, _SUMMARY_RE

    positives = [
        "3 passed",
        "10 failing",
        "1 error",
        "2 errors",
        "7 errored",
        "5 skipped",
        "4 pending",
        "9 todo",  # count arm
        "test result: ok",
        "TEST RESULT: FAILED",  # cargo
        "ok   github.com/x/y 0.01s",
        "FAIL github.com/a/b",
        "PASS",  # go package
        "--- FAIL: TestX",
        "   --- PASS: TestY",
        "--- SKIP: TestZ",  # go subtests
        "BUILD SUCCESS",
        "BUILD SUCCESSFUL in 3s",
        "BUILD FAILED",
        "BUILD FAILURE",
        "exit code 1",
        "exit status 2",
        "EXIT CODE 0",  # exit status
        "=== 3 passed in 1.2s ===",
        "====== 1 failed ======",
        "== error ==",  # pytest
    ]
    for line in positives:
        assert _SUMMARY_RE.search(line), f"test bug: {line!r} no longer matches the regex"
        assert any(word in line.lower() for word in _SUMMARY_LITERALS), (
            f"{line!r} matches _SUMMARY_RE but contains no _SUMMARY_LITERALS entry — "
            "the prefilter in must_keep would drop it"
        )


# ---------------------------------------------------------------------------
# identifier lines — the visible-recall keep
# ---------------------------------------------------------------------------


def test_identifier_lines_keep_unseen_identifiers_within_budget():
    lines = [
        "plain words only",
        "opened /srv/app/models/user.py",
        "opened /srv/app/models/user.py",  # repeat: adds nothing unseen
        "commit 3f9a2b1c pushed",
        "retries=3 timeout=30",
    ]
    assert identifier_lines(lines, 10_000) == {1, 3, 4}
    assert identifier_lines(lines, 10_000, skip={4}) == {1, 3}
    # Densest first within the budget: the two-identifier line wins a tight budget.
    assert identifier_lines(lines, len(lines[4]) + 1) == {4}
    assert identifier_lines(lines, 0) == set()


def test_digest_keeps_a_mid_block_identifier_in_view():
    filler = [f"step ok {'.' * 60}" for _ in range(40)]
    lines = ["h0", "h1", "h2", *filler[:20], "wrote /srv/out/report-final.json", *filler[20:]]
    text = "\n".join(lines)
    out, changed = digest(text)
    assert changed and "/srv/out/report-final.json" in out
    assert len(out) < len(text) / 3, "filler still folds"


def test_identifier_keep_never_undoes_the_noise_dedup():
    # A green run's repeated errors fold to one sample per shape even though each
    # carries a distinct key-number identifier.
    lines = [f"ERROR decrypt failed for payload {i}" for i in range(12)] + ["5 passed in 0.1s"]
    out, _ = digest("\n".join(["start", "go", "run", *lines]))
    assert sum("ERROR" in ln for ln in out.splitlines()) == 1


def test_summary_regex_is_linear_on_a_wall_of_equals() -> None:
    """`=+.*…*=+` was cubic: a 2,000-char `====` line took 11 s in the request path
    (CodeQL py/polynomial-redos). 200k chars must stay far under a second."""
    import time

    from distil.compress.keep_policy import _SUMMARY_RE

    assert _SUMMARY_RE.search("==== 5 passed in 0.32s ====")
    assert _SUMMARY_RE.search("=== 3 failed, 2 passed, 1 error ===")
    t = time.perf_counter()
    for s in ("=" * 200_000, "=" * 200_000 + " passed", "== a " * 40_000):
        _SUMMARY_RE.search(s)
    assert time.perf_counter() - t < 1.0
