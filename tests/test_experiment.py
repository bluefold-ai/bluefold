import json

import pytest

from bluefold.engine import Problem
from examples.transfer import agent
from yoomi.experiment import Case, Goal, History, run


def unexpected(*_):
    pytest.fail("Unnecessary job, proposal or validation")


def test_agent_planner_observes_only_development_and_cannot_retry_a_failed_check():
    events = []

    def cases(rows):
        return [
            Case(
                r.name,
                dict(depth=r.depth, faults=r.faults, affected=r.affected),
                True,
            )
            for r in rows
        ]

    def relay(policy):
        events.append(policy)

        def predict(payload):
            case = agent.Case("request", **payload)
            queue = agent.Queue(case)
            count = agent.relay(queue, policy)
            duplicates = len(queue.delivered) - len(set(queue.delivered))
            return agent.passed(case, queue, count), queue.calls, duplicates

        return predict

    def propose(state):
        events.append("plan")
        assert state["remaining"] == 2 and state["selected"] is None
        assert state["current"] == state["baseline"]
        assert "uncertain" in state["failed"]
        assert "receipt-delayed" not in json.dumps(state)
        assert state["history"][0]["metrics"]["duplicateWrites"] > 0
        state["history"].clear()
        state["goal"]["maximums"]["maxCalls"] = 1000
        return "reconcile", lambda: relay("reconcile")

    def held_out():
        events.append("validation")
        return cases(agent.held_out())

    result = run(
        relay("stop"),
        {"retry": lambda: relay("retry-writes")},
        development=cases(agent.DEVELOPMENT),
        validation=held_out,
        goal=Goal(target=100, maximums={"duplicateWrites": 0, "maxCalls": 6}),
        budget=3,
        check=lambda result, expected: result[0] == expected,
        metrics=lambda rows: {
            "maxCalls": max(row[1] for row in rows),
            "duplicateWrites": sum(row[2] for row in rows),
        },
        propose=propose,
    )
    assert events == ["stop", "retry-writes", "plan", "reconcile", "validation"]
    assert len(result["history"]) == 2
    assert result["decision"] == "blocked" and result["selected"] == "reconcile"
    progress = result["progress"]
    assert progress["development"]["targetGap"] == 0
    assert progress["validation"]["limitsMissed"] == ["maxCalls above maximum"]
    assert progress["validation"]["targetGap"] == pytest.approx(100 / 3)
    assert progress["rejections"]["duplicateWrites above maximum"] == 1
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_satisfy_a_target_at_lower_cost_without_increasing_accuracy():
    def costs(calls):
        return lambda request: (request, calls)

    report = run(
        costs(12),
        {"in-budget": lambda: costs(9), "unused": unexpected},
        development=[Case("d", "ok", "ok")],
        validation=lambda: [Case("v", "new", "new")],
        goal=Goal(satisfy=True, target=100, maximums={"calls": 10}),
        check=lambda prediction, expected: prediction[0] == expected,
        metrics=lambda predictions: {"calls": sum(p[1] for p in predictions)},
        propose=unexpected,
    )
    assert report["decision"] == "review"
    assert report["goal"]["satisfy"] and report["stop"] == "goal"
    assert report["validation"]["metrics"]["calls"] == 9


def test_minimum_gain_is_required_even_when_baseline_already_met_target():
    # A gain of 50 percentage points from 2/6 to 5/6, before rounding.
    report = run(
        lambda n: n < 2,
        {"larger": lambda: lambda n: n < 5},
        development=[Case(str(i), i, True) for i in range(6)],
        goal=Goal(target=30, min_gain=50),
        propose=unexpected,
    )
    assert report["decision"] == "needs_validation"


def test_required_case_overrides_explicit_regression_allowance_even_on_validation():
    report = run(
        lambda x: x == 0,
        {"more": lambda: lambda x: x != 0},
        development=[Case(str(i), i, True) for i in (1, 2)],
        validation=lambda: [
            Case("critical", 0, True, required=True),
            Case("x", 3, True),
            Case("y", 4, True),
        ],
        goal=Goal(max_regressions=1),
    )
    assert report["decision"] == "blocked"
    assert report["validation"]["regressed"] == ["critical"]
    assert report["reasons"] == ["requiredFailures above maximum"]
    assert report["progress"]["validation"]["requiredFailed"] == ["critical"]


def test_planning_can_start_from_the_baseline_without_a_fixed_menu(tmp_path):
    def propose(state):
        assert state["remaining"] == 1 and not state["history"]
        assert state["failed"] == ["missing"]
        return "trim", lambda: str.strip

    report = run(
        str,
        development=[Case("missing", " yes ", "yes")],
        validation=lambda: [Case("other", "no ", "no")],
        propose=propose,
        budget=1,
        history=History("first", "cleanup-v1", tmp_path / "trials.json"),
    )
    assert report["plan"]["cold"] == []
    assert report["selected"] == "trim" and report["decision"] == "review"
    assert not report["progress"]["development"]["failed"]


def test_required_failure_in_baseline_prevents_early_stop():
    result = run(
        lambda x: x == 1,
        {"both": lambda: lambda _: True},
        development=[Case("a", 1, True), Case("b", 2, True, required=True)],
        goal=Goal(target=50),
    )
    assert result["selected"] == "both"


def test_budget_missing_target_and_early_stop_do_not_open_another_job():
    def test(count, target):
        return run(
            lambda x: x < count,
            {"first": lambda: lambda x: x < 2},
            development=[Case(str(n), n, True) for n in range(3)],
            validation=unexpected,
            goal=Goal(target=target),
            propose=unexpected,
            budget=1,
        )

    assert test(3, 100)["history"] == []
    missed = test(1, 100)
    assert missed["decision"] == "blocked"
    assert missed["progress"]["development"]["targetGap"] == pytest.approx(100 / 3)


def test_shared_history_is_opt_in_and_preview_matches_the_selected_trial(tmp_path):
    memory = tmp_path / "history.json"
    builders = {"same": lambda: lambda _: 0, "right": lambda: lambda _: 1}
    options = dict(development=[Case("secret-id", "secret-input", 1)])
    assert run(lambda _: 0, builders, **options, budget=1)["selected"] is None
    target = History("target", "checks-v1", memory, min_projects=2)
    assert target.plan(builders)["transfer"][0] == "same" and not memory.exists()
    for name in ("a", "b"):
        run(
            lambda _: 0, builders, **options, history=History(name, "checks-v1", memory)
        )
    preview = target.plan(builders)
    result = run(lambda _: 0, builders, **options, history=target, budget=1)
    assert result["plan"] == preview and result["selected"] == "right"
    assert target.plan(builders, goal=Goal(min_gain=5))["transfer"][0] == "same"
    assert "secret" not in memory.read_text()


def test_predictor_sees_only_an_input_copy_and_validation_runs_on_the_same_object():
    row = Case("d", {"values": ["hidden"]}, "correct")
    seen = []

    def predict(data):
        seen.append(data.pop("values"))
        assert not data
        return "correct"

    def build():
        assert not seen
        return predict

    result = run(
        lambda data: data.clear(),
        {"one": build},
        development=[row],
        validation=lambda: [Case("v", {"values": ["fresh"]}, "correct")],
    )
    assert result["decision"] == "review" and seen == [["hidden"], ["fresh"]]
    assert row.input == {"values": ["hidden"]}
    assert "hidden" not in json.dumps(result)


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("reuse", ["baseline", "winner"])
def test_retraining_the_same_predictor_must_not_replace_the_selected_artifact(
    bound, reuse
):
    class Model:
        def fit(self, value):
            self.value = value
            return self.__call__ if bound else self

        def __call__(self, _):
            return self.value

    baseline = Model()
    model = baseline if reuse == "baseline" else Model()
    with pytest.raises(Problem, match="independent model"):
        run(
            baseline.fit(0),
            {"first": lambda: model.fit(1), "overwrites": lambda: model.fit(2)},
            development=[Case("d", "one", 1)],
            validation=unexpected,
        )


@pytest.mark.parametrize("target,decision", [(100, "keep_baseline"), (95, "blocked")])
def test_satisfaction_requires_both_target_and_constraints_on_each_split(
    target, decision
):
    report = run(
        lambda _: False,
        {"almost": lambda: lambda value: bool(value)},
        development=[Case(str(i), i, True) for i in range(20)],
        validation=lambda: [Case("v1", "", True), Case("v2", "1", True)],
        goal=Goal(target=target, satisfy=True),
    )
    assert report["decision"] == decision
    if target == 95:
        assert report["validation"]["reasons"] == ["Target missed"]
    else:
        assert report["validation"] is None


@pytest.mark.parametrize(
    "options",
    [
        dict(satisfy=True),
        dict(satisfy=1, target=1),
        dict(satisfy=True, target=100, min_gain=1),
        dict(min_gain=101),
    ],
)
def test_conflicting_modes(options):
    with pytest.raises(Problem):
        Goal(**options)


@pytest.mark.parametrize("held", [Case("d", "new", 1), Case("v", {"b": 2, "a": 1}, 1)])
def test_validation_rejects_reused_ids_or_renamed_inputs_before_scoring(held):
    calls = []
    with pytest.raises(Problem, match="distinct"):
        run(
            lambda x: calls.append(x),
            {"one": lambda: lambda _: 1},
            development=[Case("d", {"a": 1, "b": 2}, 1)],
            validation=lambda: [held],
        )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "options",
    [
        dict(development=[]),
        dict(development=[Case("a", 1, 1), Case("a", 2, 2)]),
        dict(development=[Case("d", float("nan"), 0)]),
        dict(development=[Case("d", 3, 2, required=1)]),
        dict(development=[{}]),
        dict(validation=[]),
        dict(budget=True),
        dict(propose="not callable"),
        dict(goal=Goal(maximums={"requiredFailures": 1})),
    ],
)
def test_bad_setup_cannot_start_prediction(options):
    with pytest.raises(Problem):
        run(
            unexpected,
            {"job": unexpected},
            **({"development": [Case("a", 1, 1)]} | options),
        )


@pytest.mark.parametrize(
    "options",
    [
        dict(check=lambda *_: 1),
        dict(metrics=lambda _: {"requiredFailures": 0}),
        dict(metrics=lambda _: {}, goal=Goal("missing")),
        dict(propose=lambda _: ("job", unexpected)),
        dict(propose=lambda _: "guess"),
    ],
)
def test_invalid_grades_measurements_and_proposals_fail_closed(options):
    with pytest.raises(Problem):
        run(
            lambda _: 0,
            {"job": lambda: lambda _: 0},
            development=[Case("d", 1, 1)],
            **options,
        )
