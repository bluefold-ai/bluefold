"""End-to-end project evidence, with no model downloads or live services."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import api, projects, server, traces
from bluefold.engine import Problem
from bluefold.engine.files import digest, home


def _request(example=api.goal_experiment_example, **changes):
    args = example()
    data = json.loads(args["data"])
    del data["example"]
    return dict(args, data=json.dumps(data | changes))


def test_replay_reopens_across_project_switches_and_history_is_independent(place):
    assert "project_report" in server.CALLS
    project = projects.remember(place / "one")["folder"]
    other = projects.remember(place / "two")["folder"]
    args = _request()
    payload = json.loads(args["data"])
    row = payload["validation"][0]
    row["id"] = "private-case"
    row["input"] = {"message": "private prompt", "id": 12}
    row["expected"] = row["candidates"]["compact"]["response"] = "private expected"
    row["baseline"]["response"] = "private reply"
    args["data"] = json.dumps(payload)
    api.preview_goal_experiment(**args, project=project)
    assert "record" not in api.run_goal_experiment(**args, project=project)
    assert not (place / "one" / "eval").exists()

    first = api.run_goal_experiment(**args, project=project, save=True)
    record = first["record"]
    assert record["validation"] == "unverified" and record["checked"] == 2
    assert first["decision"] == "review" and first["validation"]["accepted"]
    assert record["sourceDigest"] == digest(payload)
    assert not (home() / "goal-experiments.json").exists()
    [entry] = api.project_experiments(project)
    assert entry["id"] == record["id"] == entry["ref"]["reportId"]
    assert entry["workspace"] == "agent" and entry["status"] == "review"
    assert "private" not in json.dumps(entry)
    raw = (place / "one" / "eval" / "traces.sqlite3").read_bytes()
    assert b"private-case" in raw
    assert all(value not in raw for value in (b"private prompt", b"private expected", b"private reply"))
    assert api.project_report(project, record["id"], json.dumps(payload, sort_keys=True))["sourceMatches"]

    api.organize_experiment(project, entry["id"], entry["stamp"], "archive")
    with pytest.raises(Problem):
        api.organize_experiment(project, entry["id"], entry["stamp"], "pin")
    assert not api.project_experiments(other)
    with pytest.raises(Problem, match="unavailable"):
        api.project_report(other, record["id"])
    assert not (place / "two" / "eval").exists()
    assert api.run_goal_experiment(**args, project=other, save=True)["record"]["validation"] == "unverified"
    assert api.project_report(project, record["id"]) == first

    # The archived inputs still count, even with a different protocol, order, IDs and budget.
    row["input"] = {"id": 12, "message": "private prompt"}
    row["id"] = "new-name"
    payload["protocol"] = "another-protocol"
    payload["validation"].reverse()
    second = api.run_goal_experiment(json.dumps(payload), args["goal"], 1, project, history=True, save=True)
    assert (home() / "goal-experiments.json").exists()
    assert second["record"]["validation"] == "reused" and second["record"]["reused"] == 2
    assert second["decision"] == "needs_validation" and second["validation"]["accepted"]
    assert second["record"]["id"] != record["id"]
    assert len(api.project_experiments(project)) == 2
    assert api.project_report(project, record["id"]) == first


def test_routing_identifies_previous_development_inputs_and_keeps_the_original_score(place):
    project = projects.remember(place)["folder"]
    args = _request(validation=[])
    dev = json.loads(args["data"])["development"]
    replay = api.run_goal_experiment(**args, project=project, save=True)
    assert replay["record"]["validation"] == "not_run"
    route = _request(api.route_example)
    payload = json.loads(route["data"])
    payload["validation"][0]["input"] = "  " + dev[0]["input"].upper() + "\n"
    report = api.run_routing(json.dumps(payload), project=project, save=True)
    assert report["decision"] == "needs_validation" and report["policy"] is None
    record = report["record"]
    assert record["reused"] == 1 and record["checked"] == 4 and record["mode"] == "routing"
    assert api.project_report(project, record["id"]) == report
    row = next(r for r in api.project_experiments(project) if r["id"] == record["id"])
    assert row["workspace"] == "inference" and "0.04" in row["detail"]
    assert "Previously seen inputs" in row["subtitle"] and row["status"] == "attention"


def test_source_comparison_is_read_only_and_does_not_reauthorize_a_changed_policy(place):
    project = projects.remember(place)["folder"]
    args = _request(api.route_example)
    report = api.run_routing(**args, project=project, save=True)
    assert report["policy"] and report["decision"] == "review"
    key = report["record"]["id"]
    modified = json.loads(args["data"])
    modified["development"][0]["expected"] = "different"
    checked = api.project_report(project, key, json.dumps(modified))
    assert not checked["sourceMatches"] and checked["stale"] and checked["policy"] is None
    assert checked["decision"] == "review"
    with pytest.raises(Problem):
        api.project_report(project, key, "{")
    assert api.project_report(project, key) == report
    assert len(api.project_experiments(project)) == 1


def test_only_used_splits_enter_the_reuse_index_and_replays_get_no_independent_credit(place):
    project = projects.remember(place)["folder"]
    args = _request(study={"area": "systems"})
    validation = json.loads(args["data"])["validation"]
    skipped = _request(validation=[validation[0], {"unread": True}])
    rejected = api.run_goal_experiment(skipped["data"], {"maximums": {"ms": 1}}, 2, project, save=True)
    assert rejected["record"]["validation"] == "not_run"
    assert rejected["decision"] == "keep_baseline"
    first = api.run_goal_experiment(**args, project=project, save=True)
    assert first["record"]["validation"] == "unverified"
    assert first["decision"] == "review" and first["study"]["replay"]
    entry = next(r for r in api.project_experiments(project) if r["id"] == first["record"]["id"])
    assert entry["workspace"] == "inference"
    for report in (first, api.run_goal_experiment(**args), api.run_goal_experiment(**args, project=project, save=True)):
        efficiency = report["study"]["efficiency"]
        assert efficiency["predictions"] > 0 and efficiency["validatedImprovements"] == 0
        assert efficiency["secondsPerImprovement"] is None and efficiency["costPerImprovement"] is None


def test_concurrent_runs_cannot_both_claim_unused_inputs(place):
    project = projects.remember(place)["folder"]
    args = _request()
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(lambda _: api.run_goal_experiment(**args, project=project, save=True), range(4)))
    assert sorted(r["record"]["reused"] for r in reports) == [0, 2, 2, 2]
    assert len({r["id"] for r in api.project_experiments(project)}) == 4


@pytest.mark.parametrize("body", [None, "{}", "changed"])
def test_missing_or_modified_report_retains_only_historical_summary(place, body):
    project = projects.remember(place)["folder"]
    report = api.run_goal_experiment(**_request(), project=project, save=True)
    [original] = api.project_experiments(project)
    with traces.store(project, writing=True) as db:
        db.execute("UPDATE goal_reports SET report=?", (body,))
    [entry] = api.project_experiments(project)
    assert entry["status"] == "stale" and entry["stamp"] != original["stamp"]
    assert entry["id"] == original["id"] and entry["subtitle"] == original["subtitle"]
    with pytest.raises(Problem, match="changed or is missing"):
        api.project_report(project, report["record"]["id"])


@pytest.mark.parametrize(("example", "run"), [
    (api.goal_experiment_example, api.run_goal_experiment), (api.route_example, api.run_routing),
])
def test_invalid_save_rejected_before_execution_or_writes(place, example, run):
    project = projects.remember(place)["folder"]
    with pytest.raises(Problem):
        run(**example(), project=project, save=True)
    for folder, save in ((None, True), (place / "unknown", True), (project, 1), (project, "yes")):
        with pytest.raises(Problem):
            run(**_request(example), project=folder, save=save)
    assert not (place / "eval").exists() and not (place / "unknown").exists()


def test_joint_routing_counts_regression_inputs_even_without_a_winner(place):
    from .test_routing_joint import cases

    project = projects.remember(place)["folder"]

    def run(known, validation, limit):
        data = dict(development=cases("d"), evidence=cases("e"), regression=cases(known), validation=cases(validation))
        return api.run_routing(json.dumps(data), strategy="joint", maxP95Ms=limit,
                               maxCallPct=100, project=project, save=True)

    blocked = run("r", "v", 1)
    assert blocked["regression"] is None and blocked["record"]["validation"] == "not_run"
    checked = run("y", "r", 120)
    assert checked["record"]["reused"] == 3 and checked["decision"] == "needs_validation"
    assert checked["policy"] is None
    assert run("x", "v", 120)["record"]["validation"] == "unverified"
