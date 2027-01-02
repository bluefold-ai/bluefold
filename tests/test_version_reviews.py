"""The desktop check shares the CLI decision but keeps local case IDs separate."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import api, projects, regression_cli, server, traces
from bluefold.engine import Problem


def row(**changes):
    return json.dumps(dict(id="private-case", prompt="private prompt", expected="private target",
                           response="private target") | changes)


def inputs(**changes):
    return dict(baseline=row(durationMs=58), candidate=row(response="private reply", durationMs=77),
                policy="max_p95_ms = 100 # private comment") | changes


def test_read_only_preview_and_immutable_project_copy(place, monkeypatch):
    assert {"compare_versions", "version_review"} <= server.CALLS
    project = projects.remember(place / "one")["folder"]
    other = projects.remember(place / "two")["folder"]
    args = inputs(project=project)
    preview = api.compare_versions(**args)
    assert not (place / "one" / "eval").exists()
    assert preview["report"]["regressed"] == 1
    [case] = preview["cases"]
    assert case["id"] == "private-case" and case["before"] == "pass" and case["after"] == "fail"
    assert "private" not in preview["markdown"] + preview["command"] + json.dumps(preview["report"])
    assert preview["policyToml"] == "max_p95_ms = 100"

    def save(_):
        return api.compare_versions(**args, save_stamp=preview["stamp"])

    with ThreadPoolExecutor(max_workers=3) as pool:
        saved, *copies = pool.map(save, range(3))
    assert copies == [saved, saved]
    key = saved["id"]
    assert "stamp" not in saved and saved["markdown"] == preview["markdown"]
    [entry] = api.project_experiments(project)
    assert entry["id"] == entry["ref"]["reportId"] == key and entry["kind"] == "version_review"
    assert entry["status"] == "attention" and "private" not in json.dumps(entry)
    raw = (place / "one" / "eval" / "traces.sqlite3").read_bytes()
    assert b"private-case" in raw
    for text in (b"private prompt", b"private target", b"private reply", b"private comment"):
        assert text not in raw
    assert not api.project_experiments(other)
    with pytest.raises(Problem, match="unavailable"):
        api.version_review(other, key)
    assert not (place / "two" / "eval").exists()
    with pytest.raises(Problem, match="unavailable"):
        api.project_report(project, key)
    for action in ("pin", "archive"):
        [entry] = api.project_experiments(project)
        api.organize_experiment(project, key, entry["stamp"], action)
    assert save(None) == saved
    monkeypatch.setattr(regression_cli, "review_data", lambda *args: pytest.fail("Unexpected rescore"))
    assert api.version_review(project, key) == saved
    with traces.store(project, writing=True) as db:
        db.execute("UPDATE goal_reports SET report='{}' WHERE id=?", (key,))
    [entry] = api.project_experiments(project)
    assert entry["status"] == "stale" and entry["ref"] == {}
    with pytest.raises(Problem, match="changed or is missing"):
        api.version_review(project, key)


def test_save_requires_preview_of_same_project_files_and_effective_rules(place):
    project = projects.remember(place / "one")["folder"]
    other = projects.remember(place / "two")["folder"]
    args = inputs(project=project)
    stamp = api.compare_versions(**args)["stamp"]
    for change in (dict(project=other), dict(project=None), dict(project=str(place / "unknown")),
                   dict(candidate=args["candidate"] + "\n"), dict(baseline=" " + args["baseline"]),
                   dict(policy="max_p95_ms=101"), dict(workspace="inference"), dict(workspace="training")):
        with pytest.raises(Problem):
            api.compare_versions(**(args | change), save_stamp=stamp)
    sample = inputs(project=project, candidate=row(simulated=True))
    simulated = api.compare_versions(**sample)
    assert simulated["simulated"]
    with pytest.raises(Problem, match="Simulated"):
        api.compare_versions(**sample, save_stamp=simulated["stamp"])
    assert not (place / "one" / "eval").exists() and not (place / "two" / "eval").exists()


def test_inference_limits_and_absent_measurements(place):
    project = projects.remember(place)["folder"]
    args = inputs(project=project, workspace="inference", candidate=row(durationMs=131.3))
    preview = api.compare_versions(**args)
    failed = preview["report"]
    assert failed["status"] == "failed" and failed["exitCode"] == 1
    assert failed["after"]["pass"] == failed["before"]["pass"] == 1
    assert failed["before"]["p95Ms"] == 58 and failed["after"]["p95Ms"] == 131.3
    [slow] = preview["cases"]
    assert slow["reasons"] == ["above_p95_limit"] and slow["afterMs"] == 131.3
    assert "private-case" not in json.dumps(failed) + preview["markdown"]
    assert failed["after"]["costPerPass"] is None and failed["after"]["tokensPerPass"] is None
    missing = api.compare_versions(**(args | dict(candidate=row())))
    assert missing["report"]["exitCode"] == 3 and missing["report"]["after"]["p95Ms"] is None
    assert "missing_duration" in missing["cases"][0]["reasons"]
    corrected = args | dict(candidate=row(durationMs=100))
    passed = api.compare_versions(**corrected)
    assert passed["report"]["exitCode"] == 0
    api.compare_versions(**corrected, save_stamp=passed["stamp"])
    [entry] = api.project_experiments(project)
    assert entry["status"] == "review" and entry["workspace"] == "inference"


def test_goal_report_cannot_be_opened_as_a_version_comparison(place):
    project = projects.remember(place)["folder"]
    args = api.goal_experiment_example()
    data = json.loads(args["data"])
    del data["example"]
    args["data"] = json.dumps(data)
    goal = api.run_goal_experiment(**args, project=project, save=True)
    with pytest.raises(Problem, match="unavailable"):
        api.version_review(project, goal["record"]["id"])
