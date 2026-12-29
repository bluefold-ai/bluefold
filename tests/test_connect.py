"""Local workflow from provider history to Monitor. All source files are synthetic."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from bluefold import api, traces
from bluefold.engine import Problem


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(tmp_path))
    for variable in ("CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / ".bluefold"))


def session(home, index=1, folder="repo"):
    path = home / ".codex/sessions/2026/12/26" / f"rollout-test-{index}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        dict(type="session_meta", payload=dict(cwd="/personal/" + folder, id="private-session")),
        dict(type="event_msg", payload=dict(type="task_started")),
        dict(type="response_item", payload=dict(type="function_call", name="private-tool", arguments="private-text", call_id="private-id")),
        dict(type="event_msg", payload=dict(type="exec_command_end", call_id="private-id", exit_code=1)),
        dict(type="event_msg", payload=dict(type="task_complete", last_agent_message="private-reply")),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def keys(project=None):
    return [s["id"] for s in api.discover_sessions("codex", project)["sessions"]]


def test_preview_is_transient_import_is_structural_and_dedup_preserves_labels(tmp_path):
    source = session(tmp_path)
    original = source.read_bytes()
    snapshot, = keys()
    preview = api.preview_session("codex", snapshot)
    assert api.projects() == [] and not (tmp_path / "Loopomi").exists()
    assert "private-" not in json.dumps(preview)
    result = api.import_sessions("codex", [snapshot], new_project="Lab", name="Checkout", version="v1")
    project = result["project"]
    trace_id, = result["ids"]
    assert result["added"] == 1 and project == api.projects()[0]["folder"]
    assert source.read_bytes() == original
    trace = api.trace(project, trace_id)
    assert all(trace[key] == value for key, value in preview.items())
    assert trace["status"] == "ok" and trace["outcome"] == "unknown" and trace["toolErrors"] == 1
    db = (tmp_path / "Loopomi/Lab/eval/traces.sqlite3").read_bytes()
    assert all(item not in db for item in [b"private-", b"rollout-test", b"/personal/", b"repo"])
    assert api.discover_sessions("codex", project)["sessions"][0]["traceId"] == trace_id
    labelled = api.label_trace(project, trace_id, trace["revision"], "Task", "expected", "wrong", "regression")
    repeated = api.import_sessions("codex", [snapshot], project=project, version="v2")
    assert repeated == result | {"added": 0}
    assert api.trace(project, trace_id) == labelled
    assert api.discover_sessions("codex", tmp_path / "Other")["sessions"][0]["traceId"] is None
    api.remove_trace(project, trace_id, labelled["revision"])
    assert api.discover_sessions("codex", project)["sessions"][0]["traceId"] is None
    assert api.import_sessions("codex", [snapshot], project=project)["ids"] != [trace_id]


def test_changed_during_review_aborts_entire_import_without_creating_destination(tmp_path):
    first = session(tmp_path)
    session(tmp_path, 2)
    ids = keys()
    api.preview_session("codex", ids[0])
    with first.open("ab") as file:
        file.write(b'{"type":"turn_context"}\n')
    with pytest.raises(Problem, match="changed"):
        api.import_sessions("codex", ids, new_project="Stale")
    assert api.projects() == [] and not (tmp_path / "Loopomi").exists()


def test_batch_requires_one_group_and_one_destination(tmp_path):
    session(tmp_path)
    session(tmp_path, 2, "other")
    ids = keys()
    for options in ({}, {"project": "here", "new_project": "other"}, {"new_project": "Fresh", "version": " "},
                    {"new_project": "Fresh", "name": "One"}, {"new_project": "Fresh"}):
        with pytest.raises(Problem):
            api.import_sessions("codex", ids, **options)
    assert api.projects() == []


def test_concurrent_import_and_rollback(tmp_path, monkeypatch):
    session(tmp_path)
    session(tmp_path, 2)
    ids = keys()
    project = str(tmp_path / "study")
    with monkeypatch.context() as ctx:
        persist = traces.persist
        calls = []

        def fail_second(db, trace):
            if calls:
                raise Problem("Disk full")
            calls.append(trace)
            return persist(db, trace)

        ctx.setattr(traces, "persist", fail_second)
        with pytest.raises(Problem, match="Disk full"):
            api.import_sessions("codex", ids, project=project)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda _: api.import_sessions("codex", ids, project=project), range(2))
    assert sorted([a["added"], b["added"]]) == [0, 2]
    assert a["ids"] == b["ids"] == [t["id"] for t in api.traces(project)]


def baseline_project(tmp_path, count=3):
    for i in range(count):
        session(tmp_path, i)
    first, *rest = keys()
    saved = api.import_sessions("codex", [first], version="v1", new_project="Lab")
    project = saved["project"]
    source = api.label_trace(project, saved["ids"][0], 1, "Retry checkout?", "yes", "no", "regression")
    return project, source, dict(id=source["id"], revision=source["revision"]), rest


def test_linked_import_compares_only_user_supplied_evidence(tmp_path):
    project, source, ref, (second, third) = baseline_project(tmp_path)
    pending = api.import_sessions("codex", [second], version="v2", project=project, baseline=ref)
    unscored = api.trace(project, pending["ids"][0])
    assert unscored["actual"] == "" and unscored["outcome"] == "unknown"
    assert api.agent_scorecard(project, "v1", "v2")["rows"][0]["change"] == "unknown"
    saved = api.import_sessions("codex", [third], version="v3", project=project, baseline=ref, observed="yes")
    candidate = api.trace(project, saved["ids"][0])
    assert all(candidate[k] == source[k] for k in ("name", "prompt", "expected", "use"))
    assert candidate["actual"] == "yes" and candidate["outcome"] == "pass"
    assert candidate["events"] == api.preview_session("codex", third)["events"]
    report = api.agent_scorecard(project, "v1", "v3")
    assert report["fixed"] == report["cases"] == 1 and report["excluded"] == 0
    assert api.trace(project, source["id"]) == source


def test_link_rejects_ambiguous_stale_and_duplicate_requests_atomically(tmp_path):
    project, source, ref, (second, third) = baseline_project(tmp_path)
    options = dict(version="v2", project=project, baseline=ref)
    for extra in (dict(baseline=None, observed="yes"), dict(baseline={}), dict(baseline=ref | {"revision": 1}),
                  dict(name="Override"), dict(project=None, new_project="Other"), dict(version=" v1 ")):
        with pytest.raises(Problem):
            api.import_sessions("codex", [second], **(options | extra))
    with pytest.raises(Problem):
        api.import_sessions("codex", [second, third], **options)
    assert len(api.traces(project)) == len(api.projects()) == 1
    saved = api.import_sessions("codex", [second], **options)
    with pytest.raises(Problem, match="already imported"):
        api.import_sessions("codex", [second], observed="no", **options)
    with pytest.raises(Problem, match="already"):
        api.import_sessions("codex", [third], **options)
    assert api.trace(project, saved["ids"][0])["actual"] == ""
    assert api.trace(project, source["id"]) == source
    assert [s["id"] for s in api.discover_sessions("codex", project)["sessions"] if not s["traceId"]] == [third]


def test_link_batch_and_recover_previously_unmatched_regression_case(tmp_path):
    project, source, ref, remaining = baseline_project(tmp_path)
    second, third = api.import_sessions("codex", remaining, project=project, version="v1")["ids"]
    api.link_trace(project, second, 1, ref, version="v2", observed="yes")
    assert api.agent_scorecard(project, "v1", "v2")["fixed"] == 1
    original = api.label_trace(project, third, 1, source["prompt"], source["expected"], "yes", "regression")
    assert original["name"] != source["name"]
    with pytest.raises(Problem, match="changed"):
        api.link_trace(project, third, 1, ref, version="v3")
    with pytest.raises(Problem, match="observed answer"):
        api.link_trace(project, third, original["revision"], ref, version="v3", observed="no")
    assert api.trace(project, third) == original
    result = api.link_trace(project, third, original["revision"], ref, version="v3")
    assert result == {"id": third, "revision": 3}
    assert api.agent_scorecard(project, "v1", "v3")["fixed"] == 1
    assert api.trace(project, third)["actual"] == "yes"
    with pytest.raises(Problem, match="already shares"):
        api.link_trace(project, third, 3, ref, version="v4")


def test_link_does_not_overwrite_other_tasks_or_training_examples(tmp_path):
    project, _, ref, remaining = baseline_project(tmp_path)
    second, third = api.import_sessions("codex", remaining, project=project, version="v2")["ids"]
    other = api.label_trace(project, second, 1, "Different input", "yes", "no", "none")
    train = api.label_trace(project, third, 1, "Training input", "yes", "no", "train")
    for trace in (other, train):
        with pytest.raises(Problem):
            api.link_trace(project, trace["id"], trace["revision"], ref)
        assert api.trace(project, trace["id"]) == trace


@pytest.mark.parametrize("provider", ["codex", "claude", "otlp"])
def test_link_runtime_file_to_a_planned_change_keeps_original_events_and_metrics(tmp_path, provider):
    project, original, ref, _ = baseline_project(tmp_path, count=1)
    plan = api.plan_trace_change(project, **ref, kind="tools", note="Use the retry tool")
    exported = next((Path(__file__).parent / "files").glob(f"trace-{provider}.*"))
    candidate = api.import_trace(project, exported.read_text(), "File upload", "v2")
    with pytest.raises(Problem, match="changed"):
        api.link_trace(project, candidate["id"], 1, ref)
    ref["revision"] = plan["revision"]
    api.link_trace(project, candidate["id"], 1, ref, observed="yes")
    linked = api.trace(project, candidate["id"])
    assert linked["name"] == original["name"] and "changeKind" not in linked
    assert all(linked[k] == candidate[k] for k in ("source", "events", "durationMs", "inputTokens", "outputTokens"))
    assert api.agent_scorecard(project, "v1", "v2", plan_id=original["id"])["fixed"] == 1
