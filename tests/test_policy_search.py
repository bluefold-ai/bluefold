"""Development-only comparisons with controlled costs, faults and clocks."""

import random
from dataclasses import replace

import pytest

from bluefold.engine import Problem
from yoomi import policy_search as ps

SPACE = {"route": ("local", "review"), "guard": ("off", "on"), "model": ("frozen",)}
START = dict(route="local", guard="off", model="frozen")
LIMITS = ps.Budget(trials=4, cases=2, max_cost_per_case=3, seconds=10, cpu_seconds=10)


def row(key, passed=False, *, stage="route", critical=False, cost=1):
    return dict(id=key, passed=passed, critical=critical, stage=stage, cost=cost)


def grade(policy):
    check = policy["guard"] == "on"
    return [
        row("a", policy["route"] == "review", cost=2),
        row("b", check, critical=not check, stage="guard"),
    ]


@pytest.mark.parametrize(
    "method", ["random", "greedy", "feedback", "gepa", "gepa_feedback", "yoomi"]
)
def test_common_budget_distinct_trials_and_deterministic_replay(method):
    calls, selectors = [], []

    def evaluate(policy):
        calls.append(policy.copy())
        result = grade(policy)
        policy.clear()
        return iter(result)

    def selector(history, seed):
        assert history[0] == (START, [0, -1])
        selectors.append((len(history), seed))
        history[0][0].clear()
        history[0][1].clear()
        return 0

    def run():
        return ps.search(
            SPACE,
            START,
            evaluate,
            budget=LIMITS,
            seed=7,
            method=method,
            selector=selector,
        )

    rng = random.getstate()
    first = run()
    assert (
        calls[0] == START
        and len(calls) == len({tuple(sorted(p.items())) for p in calls}) == 4
    )
    assert [t["policy"] for t in first["trials"]] == calls
    assert first["developmentOnly"] and first["evaluations"] == 8
    assert first["cost"] == 12 and first["policy"] == dict(
        START, route="review", guard="on"
    )
    draws = selectors.copy()
    assert len(draws) == (3 if method.startswith("gepa") else 0)
    assert run()["trials"] == first["trials"]
    assert selectors == draws + draws
    assert rng == random.getstate()


@pytest.mark.parametrize("method", ["feedback", "yoomi", "gepa_feedback"])
def test_single_critical_failure_outranks_ordinary_failures(method):
    def cases(policy):
        return [row("a"), row("b"), row("c", critical=True, stage="guard")]

    report = ps.search(
        SPACE,
        START,
        cases,
        method=method,
        seed=0,
        budget=replace(LIMITS, trials=2, cases=3),
        selector=lambda h, s: 0,
    )
    assert report["trials"][1]["change"] == "guard"


def test_lower_scoring_specialist_can_contribute_a_complementary_child():
    space = {k: ("off", "on") for k in "abcd"}
    baseline = dict.fromkeys(space, "off")

    def evaluate(policy):
        enabled = list(policy.values()).count("on")
        return [
            row("first", enabled == 0, stage="a"),
            row("second", enabled == 0, stage="a"),
            row("third", enabled >= 2, stage="a"),
        ]

    found = False
    for seed in range(10):
        trials = ps.search(
            space,
            baseline,
            evaluate,
            seed=seed,
            budget=replace(LIMITS, trials=12, cases=3),
        )["trials"]
        for child in trials:
            if child["change"] != "combine":
                continue
            found = True
            general, specialist = [trials[i] for i in child["parents"]]
            assert general["passed"] == 2
            assert specialist["passed"] == specialist["fixed"] == 1
            assert all(
                child["policy"][k] in (general["policy"][k], specialist["policy"][k])
                for k in space
            )
    assert found


def test_discard_risky_gain_then_choose_less_expensive_tie():
    def evaluate(p):
        return {
            "old": [row("a", True, cost=2), row("b"), row("c")],
            "fast": [row("a"), row("b", True), row("c")],
            "risky": [row("a", True), row("b", True), row("c", critical=True)],
        }[p["route"]]

    result = ps.search(
        {"route": ("old", "fast", "risky")},
        {"route": "old"},
        evaluate,
        budget=replace(LIMITS, trials=3, cases=3),
        seed=3,
    )
    winner = result["trials"][result["selected"]]
    assert winner["policy"]["route"] == "fast"
    assert winner["fixed"] == winner["lost"] == 1


@pytest.mark.parametrize("clock", ["perf_counter", "process_time"])
def test_late_callback_invalidates_the_run_including_previous_winners(
    monkeypatch, clock
):
    calls = []
    monkeypatch.setattr(ps, clock, lambda: 11 if len(calls) > 1 else 0)

    def slow(p):
        calls.append(p)
        return grade(p)

    with pytest.raises(TimeoutError):
        ps.search(SPACE, START, slow, budget=LIMITS, seed=0)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "limits",
    [
        dict(seconds=float("nan")),
        dict(cpu_seconds=float("inf")),
        dict(cases=False),
        dict(trials=0),
        dict(max_cost_per_case=1.5),
    ],
)
def test_bad_budget(limits):
    with pytest.raises(Problem):
        replace(LIMITS, **limits)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(space={}),
        dict(space={**SPACE, "guard": ("on", "on")}),
        dict(baseline={**START, "extra": "on"}),
        dict(baseline={**START, "guard": "bad"}),
        dict(seed=True),
        dict(method="bogus"),
        dict(method="gepa"),
        dict(budget=replace(LIMITS, trials=5)),
    ],
)
def test_bad_search_design_fails_before_evaluation(kwargs):
    settings = dict(space=SPACE, baseline=START, budget=LIMITS, seed=1)
    with pytest.raises(Problem):
        ps.search(
            **{**settings, **kwargs}, evaluate=lambda p: pytest.fail("unexpected trial")
        )


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [row("a")],
        [row("a"), row("a")],
        [row("a"), row("b", cost=4)],
        [row("a"), row("b", cost=True)],
        [row("a"), row("b", passed=1)],
        [row("a"), row("b", passed=True, critical=True)],
        [row("a"), row("b", stage=[])],
        [row("a"), row("b", stage="unknown")],
    ],
)
def test_bad_grade(rows):
    with pytest.raises(Problem):
        ps.search(SPACE, START, lambda p: rows, budget=LIMITS, seed=0)


def test_oversize_result_stops_reading_after_first_extra_row():
    def oversized(p):
        yield from grade(p)
        yield row("c")
        pytest.fail("excessive reads")

    with pytest.raises(Problem):
        ps.search(SPACE, START, oversized, budget=LIMITS, seed=0)


def test_case_alignment_and_selector_index_are_checked():
    def reorder(policy):
        rows = grade(policy)
        return rows if policy == START else rows[::-1]

    with pytest.raises(Problem, match="order"):
        ps.search(SPACE, START, reorder, budget=LIMITS, seed=7)
    with pytest.raises(Problem, match="parent"):
        ps.search(
            SPACE,
            START,
            grade,
            budget=LIMITS,
            seed=7,
            method="gepa",
            selector=lambda h, s: len(h),
        )
