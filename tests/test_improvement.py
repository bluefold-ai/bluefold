import json
from decimal import localcontext

import pytest

from bluefold.engine import Problem
from yoomi.improvement import Goal, Measurement, Search, optimize


def cases(passing, ids="abcd", **metrics):
    return Measurement({key: key in passing for key in ids}, metrics)


@pytest.mark.parametrize("passing, decision", [("xy", "review"), ("x", "blocked")])
def test_validate_only_the_winner_once_even_if_it_misses_the_target(passing, decision):
    checked = []

    def validate(name):
        checked.append(name)
        return cases("", "xy"), cases(passing, "xy")

    report = optimize(
        cases("a"),
        {"partial": lambda: cases("ab"), "winner": lambda: cases("abcd")},
        goal=Goal(target=100),
        budget=2,
        validate=validate,
    )
    assert report["stop"] == "goal"
    assert checked == [report["selected"]] == ["winner"]
    assert report["decision"] == decision
    assert report["validation"]["fixed"] == list(passing)
    assert report["validation"]["accepted"] == (decision == "review")
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize(
    "target, stop, count", [(25, "goal", 0), (50, "goal", 1), (None, "budget", 1)]
)
def test_stop_before_requesting_another_proposal(target, stop, count):
    def proposals():
        if not count:
            pytest.fail("Baseline already meets the goal")
        yield "first", lambda: cases("ab")
        pytest.fail("Requested another proposal after stopping")

    report = optimize(cases("a"), proposals(), goal=Goal(target=target), budget=1)
    assert report["stop"] == stop and len(report["history"]) == count
    assert report["decision"] == ("needs_validation" if count else "keep_baseline")


def test_preserve_every_incumbent_pass_and_distinguish_baseline_regressions():
    report = optimize(
        cases("a"),
        {
            "fix": lambda: cases("ab"),
            "tie": lambda: cases("ab"),
            "undo-fix": lambda: cases("acd"),
            "break-original": lambda: cases("bcd"),
        },
        goal=Goal(),
    )
    assert report["selected"] == "fix" and report["stop"] == "exhausted"
    first, tie, undo, broken = report["history"]
    assert first["fixed"] == ["b"] and not tie["accepted"]
    assert undo["lost"] == ["b"] and not undo["regressed"]
    assert broken["lost"] == broken["regressed"] == ["a"]
    assert not undo["accepted"] and not broken["accepted"]
    assert undo["eligible"] and not broken.get("eligible")


def test_percentage_allowance_does_not_compound_and_resets_on_validation():
    report = optimize(
        cases("", ms=100),
        {"first": lambda: cases("a", ms=110), "second": lambda: cases("ab", ms=120)},
        goal=Goal(max_increase_pct={"ms": 10}),
        validate=lambda _: (cases("", "x", ms=10), cases("x", "x", ms=12)),
    )
    assert report["selected"] == "first"
    assert report["decision"] == "blocked"
    for result in (report["history"][1], report["validation"]):
        assert not result["accepted"]
        assert any("ms" in reason for reason in result["reasons"])


def test_hard_limits_and_blockers_override_speed_and_a_missed_goal_skips_validation():
    report = optimize(
        cases("a", ms=30, calls=1),
        {
            "inaccurate": lambda: cases("ab", ms=8, calls=1),
            "expensive": lambda: cases("abc", ms=8, calls=2),
            "changed": lambda: Measurement(
                dict.fromkeys("abcd", True), {"ms": 8, "calls": 1}, ("Changed tokens",)
            ),
            "partial": lambda: cases("abc", ms=15, calls=1),
        },
        goal=Goal(
            metric="ms",
            direction="minimize",
            target=10,
            minimums={"accuracy": 75},
            maximums={"calls": 1},
        ),
        validate=lambda _: pytest.fail("Development missed the target"),
    )
    assert [r["accepted"] for r in report["history"]] == [False, False, False, True]
    assert "Changed tokens" in report["history"][2]["reasons"]
    assert report["selected"] == "partial" and report["decision"] == "blocked"


@pytest.mark.parametrize("outcomes", [{}, {"": True}, {"a": 1}, {"a": None}])
def test_malformed_cases(outcomes):
    with pytest.raises(Problem):
        Measurement(outcomes)


@pytest.mark.parametrize(
    "metrics",
    [
        {"accuracy": 99},
        {"": 1},
        {"ms": True},
        {"ms": float("nan")},
        {"ms": float("inf")},
    ],
)
def test_invalid_or_reserved_metrics(metrics):
    with pytest.raises(Problem):
        Measurement({"a": True}, metrics)


def test_conflicting_missing_and_negative_constraints():
    with pytest.raises(Problem):
        Goal(minimums={"ms": 5}, maximums={"ms": 3})
    with pytest.raises(Problem):
        Goal(max_increase_pct={"ms": -1})
    goal = Goal(max_increase_pct={"ms": 5})
    with pytest.raises(Problem):
        optimize(cases("a"), {}, goal=goal)
    for trial in (cases("ab"), cases("ab", ms=-1)):
        with pytest.raises(Problem):
            optimize(cases("a", ms=10), {"trial": lambda t=trial: t}, goal=goal)


@pytest.mark.parametrize("trial", [None, cases("ab", "abce")])
def test_invalid_or_unpaired_trial(trial):
    with pytest.raises(Problem):
        optimize(cases("a"), {"trial": lambda: trial}, goal=Goal())


@pytest.mark.parametrize("before, after", [("ax", "ax"), ("xy", "xz")])
def test_overlapping_or_unpaired_validation_cases(before, after):
    with pytest.raises(Problem):
        optimize(
            cases("a"),
            {"trial": lambda: cases("ab")},
            goal=Goal(),
            validate=lambda _: (cases("", before), cases("x", after)),
        )


def test_search_snapshots_inputs_and_closes_before_validation():
    passes = {"one": True, "two": False}
    metrics = {"p95": 2}
    maximums = {"p95": 2}
    search = Search(Measurement(passes, metrics), goal=Goal(maximums=maximums))
    passes["two"] = True
    metrics["p95"] = 3
    maximums.clear()
    assert not search.consider("slow", Measurement(passes, metrics))["accepted"]
    metrics["p95"] = 2
    entry = search.consider("fast", Measurement(passes, metrics))
    assert entry["accepted"]
    entry["fixed"].clear()
    assert search.stop is None

    def validate(name):
        assert name == "fast" and search.stop == "exhausted"
        with pytest.raises(Problem):
            search.consider("fallback", Measurement(passes, metrics))
        return cases("", "x", p95=2), cases("x", "x", p95=2)

    report = search.finish(validate)
    assert report["decision"] == "review" and report["history"][1]["fixed"] == ["two"]
    assert report["baseline"]["p95"] == 2
    with pytest.raises(Problem):
        search.finish(validate)


def test_no_retry_after_incomplete_validation_or_duplicate_proposals():
    search = Search(cases("a"), goal=Goal(), budget=1)
    search.consider("only", cases("ab"))
    with pytest.raises(Problem):
        search.consider("extra", cases("abc"))
    with pytest.raises(Problem):
        search.finish(lambda _: None)
    with pytest.raises(Problem):
        search.finish(lambda _: pytest.fail("Validation re-opened"))
    with pytest.raises(Problem):
        optimize(
            cases("a"),
            [("trial", lambda: cases("a")), ("trial", lambda: pytest.fail("Repeated"))],
            goal=Goal(),
        )


def test_unusable_or_missing_baseline_cannot_launch_a_trial():
    def unexpected():
        pytest.fail("Evaluated against an invalid baseline")

    for baseline in (
        cases("a", ms=-1),
        Measurement({"a": False}, {"ms": 3}, ("Unmatched reference",)),
    ):
        with pytest.raises(Problem):
            optimize(
                baseline,
                {"candidate": unexpected},
                goal=Goal(max_increase_pct={"ms": 0}),
            )
    for limit in (True, 0, -1, 1.5):
        with pytest.raises(Problem):
            optimize(cases("a"), {"candidate": unexpected}, goal=Goal(), budget=limit)


def test_faster_failures_cannot_win():
    report = optimize(
        cases("", ms=30),
        {"faster": lambda: cases("", ms=1)},
        goal=Goal(metric="ms", direction="minimize"),
    )
    assert report["decision"] == "keep_baseline"
    assert "No passing cases" in report["history"][0]["reasons"]


def test_inclusive_decimal_limit_and_small_overrun():
    result = optimize(
        cases("a", ms=100),
        {
            "over": lambda: cases("ab", ms=115.00000000000001),
            "exact": lambda: cases("ab", ms=115.0),
        },
        goal=Goal(max_increase_pct={"ms": 15}),
    )
    assert result["selected"] == "exact"
    assert [t["accepted"] for t in result["history"]] == [False, True]


def test_zero_pass_baseline_cannot_stop_on_latency_target():
    result = optimize(
        cases("", ms=5),
        {"fix": lambda: cases("a", ms=4)},
        goal=Goal(metric="ms", direction="minimize", target=10),
    )
    assert result["selected"] == "fix" and result["stop"] == "goal"


def test_percentage_limit_is_independent_of_decimal_precision():
    with localcontext() as context:
        context.prec = 2
        result = optimize(
            cases("a", ms=100),
            {"exact": lambda: cases("ab", ms=106)},
            goal=Goal(max_increase_pct={"ms": 6}),
            validate=lambda _: (cases("", "x", ms=100), cases("x", "x", ms=109)),
        )
    assert result["selected"] == "exact" and result["decision"] == "blocked"
    assert not result["validation"]["accepted"]


def test_accuracy_growth_uses_case_counts_before_rounding():
    result = optimize(
        cases("abcde", "abcdef"),
        {"exact": lambda: cases("abcdef", "abcdef")},
        goal=Goal(max_increase_pct={"accuracy": 20}),
    )
    assert result["selected"] == "exact"


@pytest.mark.parametrize(
    "options",
    [
        dict(target=90, maximums={"accuracy": 80}),
        dict(metric="ms", direction="minimize", target=5, minimums={"ms": 6}),
        dict(target=-1),
        dict(target=101),
        dict(minimums={"accuracy": 101}),
        dict(maximums={"accuracy": -1}),
        dict(max_regressions=-1),
        dict(max_regressions=True),
        dict(max_regressions=1.5),
        dict(min_gain=-1),
        dict(min_gain=True),
        dict(min_gain=float("nan")),
    ],
)
def test_reject_impossible_targets_and_invalid_allowances(options):
    with pytest.raises(Problem):
        Goal(**options)


@pytest.mark.parametrize("passing, decision", [("xuv", "review"), ("uvw", "blocked")])
def test_regression_budget_uses_each_split_baseline(passing, decision):
    report = optimize(
        cases("ab", "abcdefg"),
        {
            "first": lambda: cases("bcd", "abcdefg"),
            "over": lambda: cases("cdef", "abcdefg"),
            "swap": lambda: cases("adefg", "abcdefg"),
        },
        goal=Goal(max_regressions=1),
        validate=lambda _: (cases("xy", "uvwxyz"), cases(passing, "uvwxyz")),
    )
    first, over, swap = report["history"]
    assert first["accepted"] and first["regressed"] == ["a"]
    assert over["lost"] == ["b"] and over["regressed"] == ["a", "b"]
    assert not over["accepted"] and not over.get("eligible")
    # Recover a, lose b and undo a previous fix on c. Only b was a baseline pass.
    assert swap["lost"] == ["b", "c"] and swap["regressed"] == ["b"]
    assert report["selected"] == "swap" and report["decision"] == decision
    assert report["validation"]["regressed"] == sorted(set("xy") - set(passing))


def test_minimum_gain_uses_original_units_but_selection_still_beats_incumbent():
    report = optimize(
        cases("a", ms=30),
        {
            "small": lambda: cases("a", ms=26),
            "exact": lambda: cases("a", ms=25),
            "best": lambda: cases("a", ms=24),
            "runner-up": lambda: cases("a", ms=24.5),
        },
        goal=Goal(metric="ms", direction="minimize", min_gain=5),
        validate=lambda _: (cases("x", "x", ms=10), cases("x", "x", ms=6)),
    )
    small, exact, best, runner_up = report["history"]
    assert not small["accepted"] and exact["accepted"] and best["accepted"]
    assert runner_up["eligible"] and not runner_up["accepted"]
    assert report["selected"] == "best" and report["decision"] == "blocked"
    assert not report["validation"]["accepted"]
