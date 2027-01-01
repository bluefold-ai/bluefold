"""The opportunity to route is limited by actual answers on the same cases."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import plateau


def cases():
    return [
        dict(id="a", passed=True, arms={"one": False, "two": False}),
        dict(id="b", passed=False, arms={"one": True, "two": True}),
        dict(id="c", passed=False, arms={"one": False, "two": True}),
        dict(
            id="d",
            passed=False,
            arms={"one": False, "two": False},
            expected="x",
            candidates=["x", "y"],
        ),
        dict(
            id="e",
            passed=False,
            arms={"one": False, "two": False},
            expected="z",
            candidates=["y"],
            trainingCount=0,
        ),
    ]


def score(name="current", failures="bcde", **extra):
    return dict(
        name=name,
        total=5,
        correct=5 - len(failures),
        fingerprint="same",
        failed=list(failures),
        **extra,
    )


def test_ceiling_preserves_current_only_pass_and_never_counts_a_candidate_as_a_win():
    report = plateau.ceiling(cases())
    assert (report["correct"], report["ceiling"], report["total"]) == (1, 3, 5)
    assert report["recoverable"] == ["b", "c"]
    assert report["uncovered"] == ["d", "e"]
    assert report["evidence"] == dict(
        absent=["e"], ranking=["d"], untrained=["e"], unknown=[]
    )
    assert report["overlap"]["one"] == dict(
        failed=4, shared=3, fixes=1, losses=1, sharedByArm=dict(one=4, two=3)
    )
    assert report["overlap"]["two"]["fixes"] == 2
    assert "systems" not in report["layers"]
    assert plateau.ceiling(cases()[::-1]) == report


def test_all_remaining_errors_shared_by_every_arm_stop_routing_right_away():
    rows = cases()
    for row in rows:
        row["arms"] = {"same": row["passed"]}
    report = plateau.diagnose([score()], rows)
    assert report["action"] == "escalate" and report["staleRounds"] == 0
    assert report["ceiling"] == report["correct"]
    assert report["layers"][0] == "training"
    assert "inference" not in report["layers"]
    assert report["evidence"]["unknown"] == ["b", "c"]
    assert report["budget"]["atHistoricalPace"] is None
    assert report["budget"]["estimatedCost"] is None


def test_a_held_out_result_or_an_unrelated_value_cannot_drive_the_action():
    before = plateau.diagnose([score()], cases())
    assert before["action"] == "continue"
    rows = cases()
    rows[0]["input"] = "private"
    after = plateau.diagnose(
        [
            score(
                validation=dict(failed=["private"]),
                regression={"metrics": {"p95Ms": 2000}},
            )
        ],
        rows,
    )
    assert after == before
    assert "private" not in json.dumps(after, allow_nan=False)
    assert plateau.diagnose([score()], rows, min_gain=2)["action"] == "continue"
    assert plateau.diagnose([score()], rows, min_gain=3)["action"] == "escalate"


def test_stale_rounds_track_first_high_even_if_cases_change_or_scores_rebound():
    history = [score("m0", "abcde"), score("m1", "acde"), score("m2", "abcde"), score()]
    report = plateau.diagnose(
        history, cases(), patience=2, remaining_trials=3, trial_cost=0.5
    )
    assert report["action"] == "escalate"
    assert report["persistent"] == ["c", "d", "e"]
    assert report["staleRounds"] == 2
    assert report["layers"][0] == "inference"
    assert report["budget"]["atHistoricalPace"] == 1
    assert report["budget"]["estimatedCost"] == 1.5
    assert report["budget"]["maxAdditionalPasses"] == 2
    more = plateau.diagnose(history, cases(), remaining_trials=60)
    assert more["action"] == "continue" and more["budget"]["atHistoricalPace"] == 2
    stop = plateau.diagnose(history, cases(), remaining_trials=0)
    assert stop["action"] == "stop" and stop["budget"]["maxAdditionalPasses"] == 0


def test_six_identical_scores_count_five_stale_rounds():
    report = plateau.diagnose([score(f"r{i}") for i in range(6)], cases())
    assert report["staleRounds"] == 5 and report["persistent"] == list("bcde")
    assert report["budget"]["atHistoricalPace"] == 0


@pytest.mark.parametrize("p95,action", [(120, "stop"), (121, "escalate")])
def test_only_a_missed_resource_limit_justifies_systems_research(p95, action):
    rows = [dict(r, passed=True) for r in cases()]
    current = score(
        failures="", metrics={"p95Ms": p95}, maximums={"p95Ms": 120}, ids=list("edcba")
    )
    report = plateau.diagnose([current], rows)
    assert report["action"] == action
    assert ("systems" in report["layers"]) == (p95 > 120)
    assert report["limitsMissed"] == (["p95Ms"] if p95 > 120 else [])


@pytest.mark.parametrize(
    "change",
    [
        dict(id=" "),
        dict(id="b"),
        dict(passed=0),
        dict(arms={}),
        dict(arms={"one": True}),
        dict(arms={"one": False, "two": 0}),
        dict(arms=None),
        dict(arms={"": False}),
        dict(trainingCount=True),
        dict(trainingCount=-1),
        dict(expected="x"),
        dict(candidates=["x"]),
        dict(expected="x", candidates="x"),
        dict(expected="x", candidates=[None]),
    ],
)
def test_require_complete_comparable_outcomes(change):
    rows = cases()
    rows[0].update(change)
    with pytest.raises(Problem):
        plateau.ceiling(rows)


@pytest.mark.parametrize(
    "change",
    [
        dict(total=4),
        dict(total=5.0),
        dict(correct=True),
        dict(correct=2),
        dict(fingerprint=None),
        dict(fingerprint="new"),
        dict(failed=list("abcd")),
        dict(failed=list("abcx")),
        dict(failed=list("abcc")),
        dict(ids=list("abcdx")),
        dict(name="first"),
        dict(maximums={"p95Ms": 120}),
        dict(metrics={"p95Ms": float("nan")}),
    ],
)
def test_require_same_benchmark_counts_and_last_failure_ids(change):
    with pytest.raises(Problem):
        plateau.diagnose([score("first"), dict(score(), **change)], cases())


@pytest.mark.parametrize(
    "arg",
    [
        dict(patience=0),
        dict(patience=True),
        dict(min_gain=-1),
        dict(min_gain=1.5),
        dict(remaining_trials=False),
        dict(remaining_trials=-1),
        dict(trial_cost=-1),
        dict(trial_cost=float("inf")),
        dict(trial_cost=1e308, remaining_trials=2),
    ],
)
def test_budget_validation(arg):
    with pytest.raises(Problem):
        plateau.diagnose([score()], cases(), **arg)


@pytest.mark.parametrize("bad", [[], None, [None], "bad", [{}]])
def test_no_decision_without_complete_records(bad):
    with pytest.raises(Problem):
        plateau.ceiling(bad)
    with pytest.raises(Problem):
        plateau.diagnose(bad, cases())
