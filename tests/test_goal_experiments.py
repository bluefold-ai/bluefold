"""Desktop prediction replays exercise the real goal search and its transfer policy."""

import json

import pytest

from bluefold import api, projects, server
from bluefold.engine.files import home


def _request(**changes):
    rows = [
        dict(id="first", input={"question": 1, "format": "flag"}, expected=True,
             baseline={"response": 1, "latency": 6}, candidates={
                 "cheap": {"response": False, "latency": 3},
                 "careful": {"response": True, "latency": 10},
             }),
        dict(id="second", input=["private prompt"], expected={"route": "A", "id": 2}, required=True,
             baseline={"response": {"id": 2, "route": "A"}, "latency": 7}, candidates={
                 "cheap": {"response": {"id": 2, "route": "A"}, "latency": 4},
                 "careful": {"response": {"id": 2, "route": "A"}, "latency": 8},
             }),
    ]
    data = dict(protocol="flags-v1", context={"domain": "private labels"}, methods=["cheap", "careful"],
                metrics={"latency": "max"}, development=rows)
    return dict(data=json.dumps(data | changes), goal=dict(target=100), budget=2)


def test_desktop_demo_explains_history_and_switches_within_budget():
    assert {"goal_experiment_example", "preview_goal_experiment", "run_goal_experiment"} <= server.CALLS
    request = api.goal_experiment_example()
    cold = api.run_goal_experiment(**request)
    assert [row["name"] for row in cold["history"]] == ["compact"]
    assert "plan" not in cold
    preview = api.preview_goal_experiment(**request, history=True)
    plan = preview["plan"]
    assert plan["cold"] == ["compact", "full"]
    assert plan["transfer"] == ["full", "compact"]
    assert [row["reason"] for row in plan["applicability"]["sources"]] == ["eligible", "eligible", "dissimilar"]
    report = api.run_goal_experiment(**request, history=True)
    assert report["plan"] == plan
    assert report["fallback"] == {"method": "full", "reasons": ["ms above maximum"], "remaining": ["compact"]}
    assert [row["name"] for row in report["history"]] == ["full", "compact"]
    assert report["decision"] == "review" and report["validation"]["name"] == "compact"
    limited = api.run_goal_experiment(**(request | {"budget": 1}), history=True)
    assert limited["stop"] == "budget" and limited["validation"] is None
    assert not (home() / "goal-experiments.json").exists()


def test_replay_diagnoses_a_latency_limit_without_running_research():
    request = _request()
    request.update(goal={"maximums": {"latency": 7}}, budget=3)
    report = api.run_goal_experiment(**request)
    result = report["research"]
    assert not result["enabled"] and not result["queries"]
    assert result["diagnosis"]["status"] == "research"
    assert "systems" in result["diagnosis"]["layers"]
    assert "private prompt" not in json.dumps(result)


def test_demo_policy_adjusts_preview_and_run_without_changing_sources():
    request = api.goal_experiment_example()
    policy = dict(minProjects=3, minSimilarity=1, minAgreement=1, maxAgeDays=0)
    preview = api.preview_goal_experiment(**request, history=True, policy=policy)
    report = api.run_goal_experiment(**request, history=True, policy=policy)
    assert report["plan"] == preview["plan"]
    assert report["plan"]["minProjects"] == 3
    assessment = report["plan"]["applicability"]
    assert assessment["decision"] == "explore" and assessment["reason"] == "insufficient_support"
    assert assessment["minSimilarity"] == assessment["minAgreement"] == 1
    assert assessment["maxAgeDays"] == 0
    assert [trial["name"] for trial in report["history"]] == ["compact"]
    assert "fallback" not in report
    assert api.preview_goal_experiment(**request, history=True)["plan"]["transfer"][0] == "full"


@pytest.mark.parametrize("policy", [
    [], {"memory": "/tmp/untrusted"}, {"min_similarity": 1}, {"minAgreement": 0.5},
    {"minProjects": False}, {"minSimilarity": 0}, {"maxAgeDays": -1},
])
def test_invalid_history_request_cannot_write_a_summary(place, policy):
    project = projects.remember(place / "selected")["folder"]
    for call in (api.preview_goal_experiment, api.run_goal_experiment):
        with pytest.raises(api.Problem):
            call(**_request(), history=True, project=project, policy=policy)
    assert not (home() / "goal-experiments.json").exists()


def test_history_is_opt_in_per_project_and_reducers_are_part_of_protocol(place):
    one, two, target = [projects.remember(place / name)["folder"] for name in ("one", "two", "target")]
    request = _request()
    path = home() / "goal-experiments.json"
    preview = api.preview_goal_experiment(**request, project=one, history=True)
    assert preview["plan"]["applicability"]["reason"] == "no_history"
    assert preview["baseline"]["accuracy"] == 50  # 1 is not true. Object key order is immaterial.
    assert preview["required"] == 1 and preview["metrics"] == ["accuracy", "latency"]
    assert api.run_goal_experiment(**request, project=one)["decision"] == "needs_validation"
    assert not path.exists()
    for _ in range(2):
        api.run_goal_experiment(**request, project=one, history=True)
    plan = api.preview_goal_experiment(**request, project=target, history=True)["plan"]
    assert plan["applicability"]["decision"] == "explore"
    assert plan["evidence"]["careful"]["projects"] == 1
    api.run_goal_experiment(**request, project=two, history=True, policy={"minProjects": 3, "minAgreement": 1})
    saved = path.read_text()
    assert "minProjects" not in saved and "minAgreement" not in saved
    assert all(text not in saved for text in (one, "careful", "private", "route", "latency", "flags-v1", "first"))
    for other in (_request(metrics={"latency": "min"}), _request(protocol="flags-v2"), _request(context={"domain": "elsewhere"})):
        preview = api.preview_goal_experiment(**other, project=target, history=True)
        assert preview["plan"]["applicability"]["decision"] == "explore"
    assert path.read_text() == saved
    request["budget"] = 1
    result = api.run_goal_experiment(**request, project=target, history=True)
    assert result["selected"] == "careful"
    assert result["plan"]["applicability"]["decision"] == "reuse"
    assert "private prompt" not in json.dumps(result)


def test_history_requires_known_project_context_and_protocol(place):
    for project in (None, str(place), "../not-a-project"):
        with pytest.raises(api.Problem, match="project"):
            api.run_goal_experiment(**_request(), history=True, project=project)
    project = projects.remember(place / "selected")["folder"]
    for request in (_request(context={}), _request(protocol="")):
        with pytest.raises(api.Problem, match="protocol"):
            api.run_goal_experiment(**request, history=True, project=project)
    assert not (home() / "goal-experiments.json").exists()


def test_validation_opened_only_for_a_qualifying_winner():
    request = _request(validation=[{"secret": "unused"}])
    assert api.preview_goal_experiment(**request)["validation"] == 1
    assert api.run_goal_experiment(**(request | {"budget": 1}))["decision"] == "keep_baseline"
    with pytest.raises(api.Problem, match="each row"):
        api.run_goal_experiment(**request)
    row = json.loads(request["data"])["development"][0]
    with pytest.raises(api.Problem, match="distinct"):
        api.run_goal_experiment(**_request(validation=[row | {"id": "held-out"}]))
    row.update(id="held-out", input=False, required=True)
    row["candidates"]["careful"]["response"] = 1
    report = api.run_goal_experiment(**_request(validation=[row]))
    assert report["decision"] == "blocked"
    assert report["progress"]["validation"]["requiredFailed"] == ["held-out"]


def test_validation_needs_only_the_baseline_and_the_selected_method():
    row = json.loads(_request()["data"])["development"][0]
    row.update(id="new", input="unseen")
    row["candidates"].pop("cheap")
    report = api.run_goal_experiment(**_request(validation=[row]))
    assert report["decision"] == "review" and report["validation"]["name"] == "careful"
    row["candidates"]["cheap"] = {"bad": "ignored"}
    assert api.run_goal_experiment(**_request(validation=[row])) == report
    row["candidates"].pop("careful")
    with pytest.raises(api.Problem, match="careful"):
        api.run_goal_experiment(**_request(validation=[row]))


def test_duplicate_inputs_and_ids_fail_preview_even_outside_the_budget():
    rows = json.loads(_request()["data"])["development"]
    for edit in (dict(id="first"), dict(input={"format": "flag", "question": 1})):
        with pytest.raises(api.Problem, match="distinct"):
            api.preview_goal_experiment(**_request(development=[rows[0], rows[1] | edit]))
    rows[0]["candidates"]["careful"]["latency"] = True
    with pytest.raises(api.Problem, match="numeric"):
        api.preview_goal_experiment(**(_request(development=rows) | {"budget": 1}))


def test_custom_objective_reducers_and_required_limits():
    options = api.goal_experiment_example()
    data = json.loads(options["data"])
    data["metrics"].update(fastest="min", slowest="max", totalCost="sum")
    for row in data["development"] + data["validation"]:
        for prediction in (row["baseline"], *row["candidates"].values()):
            prediction.update(fastest=prediction["ms"], slowest=prediction["ms"], totalCost=prediction["cost"])
    options.update(data=json.dumps(data), goal=dict(metric="ms", direction="minimize", minGain=20, target=100,
                                                   minimums={"accuracy": 100}, maxIncreasePct={"totalCost": 0}))
    result = api.run_goal_experiment(**options)
    assert result["decision"] == "review" and result["selected"] == "compact"
    assert result["baseline"]["slowest"] == result["baseline"]["ms"] == 120
    assert result["baseline"]["fastest"] == 80 and result["baseline"]["totalCost"] == 0.08
    assert result["history"][0]["metrics"]["cost"] == 0.01


@pytest.mark.parametrize("bad", [
    dict(budget=True), dict(budget=65), dict(history="yes"), dict(goal={"unknown": 1}),
    dict(goal={"maximums": {"requiredFailures": 1}}), dict(goal={"metric": "other"}),
    dict(data="["), dict(data="[" * 2000 + "]" * 2000), dict(data="x" * (4 * 1024**2 + 1)), dict(data='{"a":1,"a":2}'),
    dict(data='{"a": 1e400}'), _request(memory="/tmp/hijacked"), _request(methods=["cheap", "cheap"]),
    _request(metrics={"latency": "eval"}), _request(development=[]), _request(context={"baselineAccuracy": "fake"}),
])
def test_replay_rejects_invalid_parameters_before_any_history_access(bad):
    with pytest.raises(api.Problem):
        api.preview_goal_experiment(**(_request() | bad))


def test_staged_replay_orders_trials_and_keeps_validation_closed_after_regression():
    old = dict(id="r", input=10, expected=True, baseline=dict(response=True, latency=1),
               candidates=dict(careful=dict(response=1, latency=3)))
    settings = dict(area="systems", pilotSize=2, workBudget=2, estimates=dict(
        cheap=dict(benefit=1, cost=1, probability=0.1), careful=dict(benefit=3, cost=2)))
    args = _request(study=settings, regression=[old], validation=[{"secret": "unused"}])
    preview = api.preview_goal_experiment(**args)
    assert preview["study"] == dict(area="systems", pilotSize=2, regression=1, order=["careful", "cheap"], workBudget=2)
    report = api.run_goal_experiment(**args)
    assert report["decision"] == "blocked" and report["validation"] is None
    assert report["study"]["order"] == preview["study"]["order"]
    assert report["study"]["verification"]["lost"] == 1
    assert report["study"]["estimatedWork"] == 2 and report["study"]["replay"]
    assert "private prompt" not in json.dumps(report)


@pytest.mark.parametrize("settings", [
    {"area": "unknown"}, {"costMeter": "exec"}, {"pilotSize": True}, None,
    {"estimates": {"careful": {"cost": 2}}}, {"workBudget": 1},
    {"estimates": {"cheap": {"cost": 1, "benefit": 1}}},
    {"estimates": {name: {"cost": 1e308, "benefit": 1} for name in ("cheap", "careful")}},
])
def test_invalid_study_settings_rejected_before_replay(settings):
    for call in (api.preview_goal_experiment, api.run_goal_experiment):
        with pytest.raises(api.Problem):
            call(**_request(study=settings))
