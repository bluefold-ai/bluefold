"""Durable paired evidence, opt-in method transfer and privacy of reviewed briefs."""

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import team, team_memory, team_plan, team_trials
from bluefold.engine import Problem
from bluefold.engine.files import home, now

from .test_team import desk  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the team workspace requires POSIX")


@pytest.fixture
def projects(place):
    source, target = place / "private-experiment", place / "other"
    source.mkdir()
    target.mkdir()
    return str(source), str(target)


def remember(project, *, area="inference", worker="workerA", **options):
    session = dict(project=project, id="session", area=area, goal="PRIVATE goal /home/path", head="abcdef123456" + "0" * 28)
    result = dict(stamp="patch", at="2026-01-01T00:00:00+00:00", metric="p95_ms", setting="PREFILL_BATCH",
                  before=64, after=32, verdict="improved", confirmed=True,
                  command="do not keep this command", baseline=dict(code=0, output="private stdout", value=431),
                  candidate=dict(code=0, output="private stderr", value=190))
    result.update(options)
    for side in ("baseline", "candidate"):
        result[side].setdefault("cases", {"private case": True, "secret case": False})
    return team_memory.record(session, dict(id=worker, events=["private output"]), result)


def ref(item):
    return {field: item[field] for field in ("id", "stamp")}


def action(project, lesson, name, **extra):
    return team_memory.team_memory_action(project, **ref(lesson), action=name, approved=True, **extra)


def test_annotations_stay_in_project_and_stale_previews_fail(projects):
    source, target = projects
    assert not team_memory.team_memory(source, "inference") and not (home() / "team-memory").exists()
    key = remember(source)
    assert remember(source) == key
    original, = team_memory.team_memory(source, "inference")
    assert original["id"] == key and original["result"] == "improved"
    assert "2 matched cases" in original["detail"]
    assert "431 → 190" in original["detail"] and "PREFILL_BATCH 64 → 32" in original["detail"]
    assert not team_memory.team_memory(target, "inference")
    assert not team_memory.team_memory(source, "agent")
    with pytest.raises(Problem):
        action(target, original, "forget")
    with pytest.raises(Problem):
        team_memory.team_memory_action(source, **ref(original), action="share")
    with pytest.raises(Problem):
        action(source, original, "note", note="x" * 1001)
    action(source, original, "note", note="Check warmup\nPRIVATE model")
    revised, = team_memory.team_memory(source, "inference", "warmup Model")
    assert revised["stamp"] != original["stamp"] and not team_memory.team_memory(source, "inference", "missing")
    for stale in ([ref(original)], [ref(revised)] * 2, [dict(ref(revised), title="inject")], [{}], "x", [ref(revised)] * 4):
        with pytest.raises(Problem):
            team_memory.resolve(source, "inference", stale)
    for project, area in ((source, "training"), (target, "inference")):
        with pytest.raises(Problem):
            team_memory.resolve(project, area, [ref(revised)])
    context, = team_memory.resolve(source, "inference", [ref(revised)])
    assert set(context) == {"id", "title", "context", "stamp"}
    assert "PRIVATE model" in context["context"]
    with pytest.raises(Problem):
        action(source, original, "share")
    raw = (home() / "team-memory/lessons.sqlite3").read_bytes()
    assert all(text not in raw for text in (b"private stdout", b"private stderr", b"private output", b"private case", b"secret case", b"do not keep this command"))


@pytest.mark.parametrize("setting", ["PREFILL_BATCH", "PRIVATE_Parameter"])
def test_only_reviewed_templates_cross_projects_and_withdrawal_invalidates_refs(projects, setting):
    source, target = projects
    remember(source, setting=setting)
    lesson, = team_memory.team_memory(source, "inference")
    action(source, lesson, "share")
    published, = team_memory.team_memory(source, "inference")
    assert published["shared"]
    offered, = team_memory.team_memory(target, "inference")
    assert offered["external"] and not team_memory.team_memory(target, "agent")
    assert set(offered) == {"id", "stamp", "area", "external", "result", "title", "context"}
    assert published["template"] == {key: offered[key] for key in ("title", "context")}
    assert "fresh baseline" in offered["context"] and "Decrease" in offered["title"]
    assert ("prefill batch" if setting == "PREFILL_BATCH" else "relevant setting") in offered["title"]
    body = json.dumps(offered)
    assert all(text not in body for text in ("PRIVATE", source, "abcdef123456", "PREFILL_BATCH", "session", "2026-01-01"))
    assert offered["context"] == team_memory.resolve(target, "inference", [ref(offered)])[0]["context"]
    with pytest.raises(Problem):
        action(target, offered, "revoke")
    action(source, published, "revoke")
    assert not team_memory.team_memory(target, "inference")
    action(source, team_memory.team_memory(source, "inference")[0], "share")
    with pytest.raises(Problem):
        team_memory.resolve(target, "inference", [ref(offered)])
    current, = team_memory.team_memory(target, "inference")
    assert current["id"] != offered["id"]
    action(source, team_memory.team_memory(source, "inference")[0], "forget")
    assert not team_memory.team_memory(target, "inference") and not team_memory.team_memory(source, "inference")


@pytest.mark.parametrize("extra, expected", [
    (dict(candidate=dict(code=0, value=5, cases={"private case": False, "secret case": True})), "regression"),
    (dict(candidate=dict(code=0, value=5, cases={"other": True})), "inconclusive"),
    (dict(candidate=dict(code=0, value=5, cases={})), "inconclusive"),
    (dict(metric=None, baseline=dict(code=1), candidate=dict(code=0)), "passed"),
    (dict(metric=None, baseline=dict(code=0), candidate=dict(code=1)), "failed"),
    (dict(metric="pass_rate", baseline=dict(code=0, value=.2), candidate=dict(code=0, value=.8)), "inconclusive"),
    (dict(confirmed=False), "inconclusive"), (dict(confirmed=1), "inconclusive"),
    (dict(verdict="regression"), "regression"), (dict(verdict="worse"), "worse"),
    (dict(verdict="unchanged"), "unchanged"),
    (dict(after=64), "inconclusive"), (dict(metric="throughput"), "inconclusive"),
    (dict(candidate=dict(code=0, value=float("inf"))), "inconclusive"),
    (dict(candidate=dict(code=0, value=431)), "inconclusive"),
    (dict(baseline=dict(code=1, value=500)), "failed"), (dict(candidate=dict(code=1)), "failed"),
])
def test_local_only_if_not_proven(projects, extra, expected):
    source, target = projects
    remember(source, **extra)
    entry, = team_memory.team_memory(source, "inference")
    assert entry["result"] == expected and not entry["template"]
    with pytest.raises(Problem):
        action(source, entry, "share")
    assert not team_memory.team_memory(target, "inference")


def test_parallel_writers_keep_all_lanes_and_metric_directions(projects):
    source, _ = projects
    assert set(team_memory._METRICS) == team_trials.METRICS

    def run(metric):
        lower = metric in team_trials.LOWER
        if metric == "pass_rate":
            return remember(source, area="training", worker=metric, metric=metric, setting="learning_rate",
                            before=.001, after=.002, baseline=dict(code=0, value=.5, cases={"a": False, "b": True}),
                            candidate=dict(code=0, value=1, cases={"a": True, "b": True}))
        return remember(source, area="training", worker=metric, metric=metric, setting="learning_rate",
                        before=.001, after=.002, baseline=dict(code=0, value=.5), candidate=dict(code=0, value=.4 if lower else .6))

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(run, team_trials.METRICS))
    rows = team_memory.team_memory(source, "training")
    assert {r["id"] for r in rows} == set(ids)
    assert all("Increase learning rate" in r["template"]["title"] for r in rows)


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_archived_goal_retains_paired_check_and_plan_revalidates(desk):  # noqa: F811
    desk.start()
    desk.run()
    session = team.team_status(*desk.key)
    session["project"] = desk.project
    pair = dict(stamp="patch", at=now(), command="RAWCOMMAND", baseline=dict(code=1, output="RAWOUTPUT"),
                candidate=dict(code=0, output="RAWOUTPUT"))
    team_memory.record(session, session["workers"][0], pair)
    team.archive_team(*desk.key, approved=True)
    assert not team.team_list(desk.project)
    entry, = team_memory.team_memory(desk.project, "agent")
    request = dict(desk.request, memory=[ref(entry)])
    preview = team_plan.team_preview(**request)
    assert "RAWCOMMAND" not in str(preview) and "RAWOUTPUT" not in str(preview)
    assert "Baseline exit 1" in str(preview)
    action(desk.project, entry, "note", note="Different interpretation")
    with pytest.raises(Problem, match="lesson changed"):
        team.start_team(**request, stamp=preview["stamp"], approved=True)
