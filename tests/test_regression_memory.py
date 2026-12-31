"""Select durable regression cases without exposing references or weakening Verify."""

import json

import pytest

from bluefold import traces, workflows
from bluefold.engine import Problem
from yoomi import api

CONTROL = dict(id="control", prompt="Open a window", expected="PRIVATE_OPEN", response="PRIVATE_OPEN")
MISS = dict(id="miss", prompt="Run in CI", expected="PRIVATE_TEST", response="PRIVATE_WRONG")
FIX = dict(MISS, response=MISS["expected"])
REGRESSION = dict(CONTROL, response="PRIVATE_WRONG")
OTHER = dict(CONTROL, id="other", prompt="Another window")


def test_baseline_only_prioritizes_failures_and_keeps_every_control(place):
    api.import_agent_run(place, "base", [CONTROL, MISS, OTHER])
    api.import_agent_run(place, "reserved", [REGRESSION, FIX, OTHER])
    before = api.traces(place)
    suite = api.regression_suite(place, "base")
    memory = api.regression_memory(place, "base", [])
    assert memory["stamp"] == suite["stamp"]
    assert memory["inputs"] == [suite["inputs"][i] for i in (1, 0, 2)]
    assert memory["priority"] == memory["unresolved"] == ["miss"]
    assert memory["repaired"] == [] and memory["nextAction"] == "repair"
    assert memory["versions"] == [dict(version="base", correct=2, failed=["miss"])]
    assert "PRIVATE_" not in json.dumps(memory)
    assert api.traces(place) == before


def test_repaired_failed_again_and_never_failed(place):
    api.import_agent_run(place, "base", [OTHER, MISS, CONTROL])
    api.import_agent_run(place, "clean", [FIX, CONTROL, OTHER])
    api.import_agent_run(place, "changed", [REGRESSION, OTHER, FIX])
    history = ["clean", "changed"]
    plan = api.regression_memory(place, "base", history)
    assert plan["priority"] == ["control", "miss"]
    assert plan["unresolved"] == ["control"] and plan["repaired"] == ["miss"]
    assert [r["id"] for r in plan["inputs"]] == ["control", "miss", "other"]
    assert [v["failed"] for v in plan["versions"]] == [["miss"], [], ["control"]]
    assert "PRIVATE_" not in json.dumps(plan)
    # Replaying the prioritized inputs still uses the complete original suite.
    replies = [dict(id=r["id"], response=FIX["response"] if r["id"] == "miss" else CONTROL["response"])
               for r in plan["inputs"]]
    result = api.score_traces(place, "base", "verified", plan["stamp"], replies)
    assert result["scored"] == 3 and result["missing"] == 0
    clean = api.regression_memory(place, "base", [*history, "verified"])
    assert clean["nextAction"] == "verify" and clean["unresolved"] == []
    assert clean["repaired"] == clean["priority"] == ["miss", "control"]
    api.import_agent_run(place, "again", [OTHER, MISS, CONTROL])
    again = api.regression_memory(place, "base", [*history, "verified", "again"])
    assert again["nextAction"] == "repair" and again["unresolved"] == ["miss"]
    assert again["repaired"] == ["control"]


@pytest.mark.parametrize("history", [None, "run", ["base"], ["run", "run"], ["absent"], [None]])
def test_rejects_invalid_history(place, history):
    api.import_agent_run(place, "base", [MISS])
    api.import_agent_run(place, "run", [FIX])
    with pytest.raises(Problem):
        api.regression_memory(place, "base", history)


@pytest.mark.parametrize("rows", [
    [FIX], [OTHER, CONTROL, FIX], [dict(FIX, prompt="Changed"), CONTROL],
    [dict(FIX, expected="Changed"), CONTROL], [dict(FIX, response=""), CONTROL],
    [dict(FIX, simulated=True), dict(CONTROL, simulated=True)],
])
def test_bad_intermediate_run_cannot_be_hidden_by_a_clean_latest_version(place, rows):
    api.import_agent_run(place, "base", [MISS, CONTROL])
    api.import_agent_run(place, "incompatible", rows)
    api.import_agent_run(place, "clean", [FIX, CONTROL])
    with pytest.raises(Problem):
        api.regression_memory(place, "base", ["incompatible", "clean"])


def test_stamp_rejects_changes_and_unknown_baseline_is_not_clean(place):
    key = api.import_agent_run(place, "base", [MISS])["focus"]
    plan = api.regression_memory(place, "base", [])
    api.label_trace(place, key, 1, MISS["prompt"], MISS["expected"], "", "regression")
    with pytest.raises(Problem, match="changed"):
        api.score_traces(place, "base", "new", plan["stamp"], [FIX])
    with pytest.raises(Problem, match="unverified"):
        api.regression_memory(place, "base", [])


def test_external_checks_use_the_whole_sequence(place):
    check = dict(id="PRIVATE_CHECK", fingerprint="PRIVATE_RULE", kind="state")
    state = dict(source="live", fingerprint="PRIVATE_VALUE", runId="PRIVATE_RUN")
    passed = dict(FIX, verdict="pass", check=check, state=state)
    failed = dict(passed, verdict="fail", state=dict(state, fingerprint="old", runId="old"))
    api.import_agent_run(place, "base", [failed])
    api.import_agent_run(place, "a", [passed])
    memory = api.regression_memory(place, "base", ["a"])
    assert memory["repaired"] == ["miss"] and "PRIVATE_" not in json.dumps(memory)
    for version, row in [
        ("repeated", passed), ("missing", FIX),
        ("changed", dict(passed, check=dict(check, fingerprint="other"))),
        ("replay", dict(passed, state=dict(state, source="replay", runId="new"))),
    ]:
        api.import_agent_run(place, version, [row])
        with pytest.raises(Problem, match="external checks"):
            api.regression_memory(place, "base", ["a", version])


def test_edited_workflow_source_and_multi_attempt_are_not_single_trials(place):
    key = api.import_agent_run(place, "base", [MISS])["focus"]
    source = api.plan_trace_change(place, key, 1, "prompt", "Use a listed command.")
    with traces.store(place, writing=True) as db:
        cases = traces.regression(db, "base")
        for version, attempts in (("one", 1), ("repeated", 2)):
            meta = dict(workflowId=version, workflowAttempt=1, workflowAttempts=attempts, workflowCases=1,
                        workflowBaseline=traces.suite_stamp(cases), trialSource=key, trialRevision=source["revision"])
            workflows._save(db, cases["miss"], dict(FIX, durationMs=1, toolCalls=0, toolErrors=0), version, meta)
    assert api.regression_memory(place, "base", ["one"])["nextAction"] == "verify"
    with pytest.raises(Problem, match="repeated"):
        api.regression_memory(place, "base", ["repeated"])
    api.plan_trace_change(place, key, source["revision"], "prompt", "Use a single listed command.")
    with pytest.raises(Problem, match="changed"):
        api.regression_memory(place, "base", ["one"])
