"""Check each boundary in staged development, including the cost of failure."""

import json
from random import Random

import pytest

from bluefold.engine import Problem
from yoomi.experiment import Case, Goal, History, Repair, run
from yoomi.study import Estimate, Study

CONTROLS = ((True, True, True), (False, True, False))


def unexpected(*_):
    pytest.fail("This stage should not run")


def rows(n=30):
    return [Case(f"d{i:02}", i, True, required=i == 0) for i in range(n)]


def test_bad_grader_stops_before_fit():
    with pytest.raises(Problem, match="disagreed"):
        run(
            unexpected,
            {"trial": unexpected},
            check=lambda *_: True,
            development=rows(),
            study=Study(controls=CONTROLS),
        )


def test_estimates_rank_before_build_and_include_unproductive_work():
    prices = {
        "large": Estimate(8, 6),
        "cheap": Estimate(4, 1, 0.5),
        "longshot": Estimate(5, 1, 0.2),
    }

    def build():
        prices.clear()
        return lambda x: False

    report = run(
        lambda x: x > 0,
        {"large": unexpected, "cheap": build, "longshot": build},
        development=rows(),
        validation=unexpected,
        study=Study(estimates=prices, work_budget=2),
    )
    plan = report["study"]
    assert plan["order"] == ["cheap", "large", "longshot"]
    assert plan["estimatedWork"] == 2
    assert [t["name"] for t in plan["skipped"]] == ["large"]
    assert len(plan["hypotheses"]) == 2
    assert all(
        item["test"] and item["risk"] and item["evidence"]
        for item in plan["hypotheses"]
    )
    assert plan["grader"]["status"] == "unverified"
    assert plan["efficiency"]["secondsPerImprovement"] is None


@pytest.mark.parametrize(
    "options",
    [
        dict(pilot_size=1),
        dict(work_budget=True),
        dict(area="other"),
        dict(estimates={"bad": 1}),
        dict(route_only=("bad",)),
        dict(library=1),
    ],
)
def test_policy_requires_explicit_valid_settings(options):
    with pytest.raises(Problem):
        Study(**options)


def test_partial_trials_charge_budget_without_fake_scores_or_transfer(tmp_path):
    notices, calls = [], []
    memory = tmp_path / "memory.json"
    report = run(
        lambda x: x != 1,
        {"miss": lambda: lambda x: calls.append(x) or x != 0, "unused": unexpected},
        budget=1,
        development=rows(),
        validation=unexpected,
        study=Study(pilot_size=4, regression=unexpected),
        history=History("here", "protocol", memory),
        on_trial=notices.append,
    )
    assert len(calls) == 4 and 0 in calls and 1 in calls
    assert len(notices) == 1 and notices[0]["screened"] and "metrics" not in notices[0]
    assert not report["history"] and report["stop"] == "budget"
    assert not memory.exists()
    assert report["study"]["savedPredictions"] == 26
    assert report["study"]["trials"][0]["pilotPasses"] == 3
    assert report["study"]["trials"][0]["pilotRequired"] == 1
    assert report["study"]["efficiency"]["predictions"] == 34


def test_ceiling_does_not_prevent_novel_answers():
    dev = rows()
    spec = Study(arms={"a": {r.id: r.input > 0 for r in dev}}, route_only=("router",))
    report = run(
        lambda x: x > 0,
        {"router": unexpected, "new": lambda: lambda _: True},
        development=dev,
        study=spec,
    )
    assert report["selected"] == "new"
    assert report["decision"] == "needs_validation"
    assert report["study"]["efficiency"]["validatedImprovements"] == 0
    assert report["study"]["opportunity"]["ceiling"] == 29
    assert report["study"]["breakdown"] == dict(
        passes=29,
        requiredMisses=1,
        otherMisses=0,
        routableMisses=0,
        needNewAnswers=1,
        limitsMissed=["requiredFailures above maximum"],
    )


def test_regression_veto_prevents_independent_check_even_if_net_positive():
    def regression():
        return [Case(str(x), x, True) for x in range(30, 33)]

    report = run(
        lambda x: x == 30,
        {"new": lambda: lambda x: x != 30},
        development=rows(),
        validation=unexpected,
        study=Study(regression=regression),
    )
    assert report["decision"] == "blocked" and report["validation"] is None
    assert report["study"]["verification"]["lost"] == 1
    assert report["study"]["efficiency"]["predictions"] == 66


def test_independent_check_cannot_reuse_regression_inputs():
    with pytest.raises(Problem, match="distinct"):
        run(
            lambda x: x == 30,
            {"trial": lambda: lambda _: True},
            development=rows(),
            validation=lambda: [Case("new", 30, True)],
            study=Study(regression=lambda: [Case("old", 30, True)]),
        )


@pytest.mark.parametrize("area", ["inference", "systems"])
def test_cost_goal_with_perfect_accuracy_checks_all_splits_once_in_order(area):
    dev = rows()[::-1]
    calls, batches = [], []

    def predict(x):
        calls.append(x)
        return x, 1

    def metrics(batch):
        batches.append([x for x, _ in batch])
        return {"ms": sum(t for _, t in batch)}

    readings = iter([3, 10])
    plan = Study(
        area=area,
        pilot_size=4,
        arms={"a": {r.id: (r.input, 2) for r in dev}},
        route_only=("faster",),
        controls=(((1, 1), True, True), ((-1, 1), True, False)),
        regression=lambda: [Case("past", 32, True)],
        cost_meter=readings.__next__,
        cost_unit="credits",
    )
    report = run(
        lambda x: (x, 2),
        {"faster": lambda: predict},
        development=dev,
        goal=Goal("ms", "minimize"),
        check=lambda answer, expected: (answer[0] >= 0) == expected,
        metrics=metrics,
        validation=lambda: [Case("new", 33, True)],
        study=plan,
    )
    assert report["decision"] == "review"
    assert sorted(calls) == list(range(30)) + [32, 33]
    assert batches == [[r.input for r in dev]] * 2 + [[32], [32], [33], [33]]
    assert report["study"]["verification"]["status"] == "passed"
    cost = report["study"]["efficiency"]
    assert cost["predictions"] == 64 and cost["validatedImprovements"] == 1
    assert cost["costPerImprovement"] == 7 and cost["costUnit"] == "credits"
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_satisfying_a_rounded_target_without_strict_gain_is_not_a_kpi_win():
    def answer(x, cost):
        return x % 3 != 0, cost

    report = run(
        lambda x: answer(x, 2),
        {"less": lambda: lambda x: answer(x, 1)},
        goal=Goal(satisfy=True, target=200 / 3, maximums={"cost": 1}),
        development=[Case(str(i), i, True) for i in range(3)],
        validation=lambda: [Case(str(i), i, True) for i in range(3, 6)],
        check=lambda answer, expected: answer[0] == expected,
        metrics=lambda answers: {"cost": max(r[1] for r in answers)},
        study=Study(pilot_size=2),
    )
    assert report["decision"] == "review"
    assert report["study"]["efficiency"]["validatedImprovements"] == 0


def test_pilot_preserves_repairs_and_never_shares_held_out_cases():
    def propose(state):
        assert "unseen" not in json.dumps(state)
        assert state["study"]["trials"][0]["expanded"]
        assert state["history"][0]["fixed"] == ["d01"]
        return Repair("repair", lambda: lambda _: True, "mixed")

    report = run(
        lambda x: x not in (1, 31),
        {"mixed": lambda: lambda x: x != 0},
        development=rows(),
        propose=propose,
        budget=2,
        study=Study(pilot_size=2, controls=CONTROLS),
        validation=lambda: [Case("unseen", 31, True)],
    )
    assert report["decision"] == "review" and report["selected"] == "repair"
    assert report["study"]["efficiency"]["validatedImprovements"] == 1


def test_only_complete_development_evidence_transfers(tmp_path):
    memory = tmp_path / "history.json"
    for project in ("one", "two"):
        run(
            lambda x: x != 1,
            {"unsafe": lambda: lambda x: x != 0, "fix": lambda: lambda _: True},
            development=rows(),
            study=Study(pilot_size=2),
            history=History(project, "p", memory, context={"task": "routing"}),
        )
    order = History("three", "p", memory, context={"task": "routing"}).plan(
        ["unsafe", "fix"]
    )
    assert order["transfer"] == ["fix", "unsafe"]
    assert order["applicability"]["recommended"] == ["fix"]


def test_staging_agrees_with_exhaustive_selection_on_fixed_predictors():
    rng = Random(35)
    for index in range(120):
        n = rng.randrange(4, 30)
        cases = [Case(str(i), i, True, required=rng.random() < 0.12) for i in range(n)]
        base = [rng.random() < 0.7 for _ in cases]
        methods = {}
        for j in range(4):
            predictions = [rng.random() < 0.87 for _ in cases]
            methods[str(j)] = lambda answers=predictions: answers.__getitem__
        target = 100 * (n - 1) / n
        goal = [
            Goal(),
            Goal(max_regressions=2),
            Goal("correct", min_gain=2),
            Goal(satisfy=True, target=target),
            Goal(min_gain=10, max_regressions=1),
        ][index % 5]
        full = run(base.__getitem__, methods, development=cases, goal=goal)
        pilot = run(
            base.__getitem__,
            methods,
            development=cases,
            goal=goal,
            study=Study(pilot_size=3),
        )
        for key in ("selected", "decision"):
            assert full[key] == pilot[key]
        assert full["progress"]["development"] == pilot["progress"]["development"]


def test_local_fallback_retains_benefit_per_cost_order(tmp_path):
    memory = tmp_path / "memory.json"

    def local(project):
        return History(project, "p", memory, context={"task": "routing"})

    for project in ("one", "two"):
        run(
            lambda x: x != 1,
            {"rec": lambda: lambda _: True},
            development=rows(),
            history=local(project),
        )
    report = run(
        lambda x: x != 1,
        {
            "rec": lambda: lambda _: False,
            "low": unexpected,
            "high": lambda: lambda _: True,
        },
        development=rows(),
        history=local("here"),
        study=Study(
            estimates={
                "rec": Estimate(20, 1),
                "low": Estimate(1, 1),
                "high": Estimate(15, 1),
            },
            work_budget=2,
        ),
    )
    assert report["fallback"]["remaining"] == ["high", "low"]
    assert report["selected"] == "high"
    assert report["study"]["estimatedWork"] == 2
