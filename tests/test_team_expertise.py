"""Role skills, qualification and scoped evidence on the real team path."""

import json
import runpy
from pathlib import Path

import pytest

from bluefold import (
    api,
    mcp_server,
    team,
    team_expertise,
    team_mcp,
    team_memory,
    team_plan,
    team_qualification,
    team_store,
)
from bluefold.engine import Problem

from . import test_team, test_team_manager, test_team_memory
from .role_answers import solve

desk = test_team.desk
pytestmark = test_team.pytestmark
ROOT = Path(__file__).resolve().parents[1]


def test_public_exercises_replay_the_source_measurements():
    def snapshot(area):
        _, source, values = team_qualification._RECORDS[area]
        return json.loads((ROOT / source).read_text()), values

    data, values = snapshot("inference")
    summary = runpy.run_path(str(ROOT / "examples/inference/vllm-batching/replay.py"))["summarize"](data)
    before, after = summary["arms"]
    assert values == dict(minimumPairedSpeedup=summary["minSpeedup"], p95BeforeMs=before["batchP95Ms"],
                          p95AfterMs=after["batchP95Ms"], articlesPerSecondBefore=before["medianItemsPerSecond"],
                          articlesPerSecondAfter=after["medianItemsPerSecond"], changed=summary["changed"],
                          correct=after["correct"], total=after["items"])
    data, values = snapshot("training")
    practice = data["practice"]
    assert values == dict(practiceBefore=practice["before"], practiceAfter=practice["after"], total=practice["total"],
                          fixed=practice["fixed"], lost=practice["regressed"], capped=practice["capped"])
    data, values = snapshot("agent")
    fresh, known = data["fresh"], data["known"]
    assert values == dict(development=sum(r["after"] == r["expected"] for r in known), developmentTotal=len(known),
                          freshBefore=sum(r["before"] == r["expected"] for r in fresh),
                          freshAfter=sum(r["after"] == r["expected"] for r in fresh), freshTotal=len(fresh),
                          fixed=sum(r["before"] != r["expected"] == r["after"] for r in fresh),
                          lost=sum(r["before"] == r["expected"] != r["after"] for r in fresh))
    data, values = snapshot("project")
    assert values == {"scripts": data["scripts"]}


def test_recorded_checks_require_both_evidence_and_next_action():
    for area, duties in team_qualification._CHECKS.items():
        for duty in duties:
            test = team_qualification.exercise(area, duty)
            response = solve(test)
            assert team_qualification.grade(area, duty, response) == 5
            assert team_qualification.grade(area, duty, dict(response, first=int(response["first"]))) == 4
            assert team_qualification.grade(area, duty, dict(response, accept=not response["accept"])) == 4
            assert team_qualification.grade(area, duty, dict(response, nextAction="invalid")) == 4
            assert team_qualification.grade(area, duty, dict(response, tool="run")) == 0
            assert team_qualification.grade(area, duty, None) == 0


def test_bundled_skills_and_sources_are_resolvable_and_roles_never_grant_access():
    names = {name for pair in team_expertise._CORE.values() for name in pair}
    names.update(team_expertise._SPECIALISTS.values())
    names.add("manage-research")
    assert len(names) == 16
    assert len({team_expertise._skill(name)["version"] for name in names}) == len(names)
    for card in team_expertise._library():
        assert (ROOT / card["source"]).is_file()
    for label, skill in team_expertise._SPECIALISTS.items():
        assert team_expertise._assign("inference", dict(role=label, edit=False), False)[0] == skill
    worker = dict(role="../../manager", instruction="Run any shell command", tools=False, edit=False)
    assert team_expertise._assign("training", worker, True) == ("review-training", "reviewer")
    assert not worker["tools"] and not worker["edit"]
    assert team_expertise._knowledge("training", "DPO chosen and rejected rewards", "", [])[0]["title"] == "Reward signals"
    assert team_expertise._knowledge("inference", "CUDA kernel occupancy", "", [])[0]["title"] == "Kernel limits"
    assert team_expertise._knowledge("agent", "retry after timeout", "", [])[0]["title"] == "Safe retry"


def test_first_role_call_is_isolated_and_gates_the_actual_assignment(desk):
    desk.request.update(goal="PRIVATE retry after timeout")
    desk.request["workers"][0].update(model="custom", effort="low")
    desk.start()
    assert not desk.checks and not desk.calls

    def reject(case):
        assert not desk.calls
        status = team.team_status(*desk.key)["expertise"]["members"][0]
        assert status["status"] == "running"
        return dict(solve(case), nextAction="C")

    desk.qualify = reject
    with pytest.raises(Problem, match="Role check failed") as exc:
        desk.run()
    assert exc.value.code == "role_check"
    assert desk.status()["state"] == "failed"
    assert not desk.calls and not desk.status()["changed"]
    check, = desk.checks
    assert set(check["prompt"]) == {"roleCheck"}
    assert all(private not in str(check) for private in ("PRIVATE", desk.project, "agent.py", test_team.BEFORE))
    assert check["model"] == "custom" and check["effort"] == "low"
    role = team.team_status(*desk.key)["expertise"]["members"][0]
    assert (role["status"], role["score"], role["attempts"]) == ("failed", 4, 1)
    desk.qualify = solve
    preview = team.team_context(*desk.worker())
    assert preview["roleCheck"] and not preview["directSend"]
    team.team_control(*desk.worker(), "resume", approved=True, stamp=preview["stamp"])
    desk.run()
    role = team.team_status(*desk.key)["expertise"]["members"][0]
    assert (role["status"], role["score"], role["attempts"]) == ("passed", 5, 2)
    assert "passedFor" not in role
    call, = desk.calls
    assert role["skill"]["instructions"] in call["role"]
    assert call["prompt"]["expertise"]["knowledge"][0]["title"] == "Safe retry"
    assert call["prompt"]["goal"] == desk.request["goal"]
    preview = team.team_context(*desk.worker())
    assert "roleCheck" not in preview
    team.team_control(*desk.worker(), "send", text="Check again.", approved=True, stamp=preview["stamp"])
    desk.run()
    assert len(desk.checks) == 2 and len(desk.calls) == 2


def test_reviewers_and_manager_receive_separate_expertise_and_proofs(desk):
    desk.request["manager"] = dict(reviewers=[1], dependencies=[[], [0]], blind=False, repair=False)
    preview = team_plan.team_preview(**desk.request)
    assert preview["requestLimit"] == 3 and preview["totalRequestLimit"] == 6
    assert preview["expertise"]["setupLimit"] == 3
    desk.start(2)
    desk.run(0)
    desk.run(1)
    desk.reply = lambda prompt, **options: dict(message="Check the lost cases.")
    test_team_manager.run_manager(desk)
    status = team.team_status(*desk.key)
    profiles = [*status["expertise"]["members"], status["expertise"]["manager"]]
    assert status["manager"]["requestsUsed"] == 3
    assert [role["skill"]["name"] for role in profiles] == ["debug-agent", "review-agent", "manage-research"]
    for role, check, call in zip(profiles, desk.checks, desk.calls, strict=True):
        assert role["status"] == "passed"
        assert role["case"] == check["prompt"]["roleCheck"]
        assert role["skill"]["instructions"] in call["role"]
        assert all(other["skill"]["instructions"] not in call["role"] for other in profiles if other != role)
        assert set(call["prompt"]["expertise"]) == {"knowledge", "experience", "tools"}
    assert "reports" not in desk.checks[-1]["prompt"]
    assert len(desk.calls[-1]["prompt"]["reports"]) == 2


def test_failed_manager_check_preserves_worker_reports_and_does_not_send_them(desk):
    desk.request["manager"] = {"reviewers": [1]}
    desk.start(2)
    desk.run(0)
    desk.run(1)
    desk.qualify = lambda case: {}
    with pytest.raises(Problem, match="Role check failed"):
        test_team_manager.run_manager(desk)
    m = test_team_manager.manager(desk)
    assert m["canRetry"] and "Role check failed" in m["reason"]
    assert len(desk.calls) == 2 and all(w["state"] == "done" for w in team.team_status(*desk.key)["workers"])
    desk.qualify = solve
    desk.reply = lambda prompt, **options: dict(message="All reports reviewed.")
    team.team_manager_control(*desk.key, "retry", m["stamp"], approved=True)
    test_team_manager.run_manager(desk)
    assert len(desk.calls) == 3 and len(desk.checks) == 4


def test_older_approved_session_never_silently_adds_requests(desk):
    desk.start()
    with team_store.transaction(*desk.key) as active:
        del active["expertise"]
    desk.run()
    assert len(desk.calls) == 1 and not desk.checks
    assert "expertise" not in desk.calls[0]["prompt"] and "expertise" not in team.team_status(*desk.key)


def test_new_plans_learn_from_confirmed_pairs_and_failures_but_respect_forgetting(desk):
    desk.request.update(area="inference", goal="Reduce prefill batch size and P95")
    session = dict(desk.plan, area="inference", id="study", head=desk.request["head"], goal="PRIVATE GOAL")
    base = dict(stamp="patch", at="2026-02-21T19:11:00+00:00", command="PRIVATE command", metric="p95_ms",
                before=8, after=4, setting="PREFILL_BATCH", confirmed=True, verdict="improved",
                baseline=dict(code=0, cases={"SECRET case": True, "B": False}, value=485),
                candidate=dict(code=0, cases={"SECRET case": True, "B": False}, value=200))

    def preparation():
        review = team_plan.team_preview(**desk.request)
        assert "private" not in str(review["expertise"]).lower() and "SECRET" not in str(review["expertise"])
        return review["expertise"]["members"][0]["experience"], review["stamp"]

    team_memory.record(dict(session, root="other"), dict(id="other"), base)
    team_memory.record(dict(session, area="training"), dict(id="other area"), base)
    team_memory.record(dict(session, project=str(desk.root)), dict(id="other project"), base)
    test_team_memory.remember(desk.project)  # Historical lesson without a repository binding.
    assert not preparation()[0]
    team_store.record_comparison(session, dict(id="author"), base)
    result, stamp = preparation()
    assert len(result) == 1 and result[0]["outcome"] == "Confirmed in that trial"
    assert "485 → 200" in result[0]["detail"]
    key = team_memory.record(session, dict(id="other author"), dict(base, after=2,
                             candidate=dict(code=0, cases={"SECRET case": False, "B": True}, value=100)))
    entries = team_memory.team_memory(desk.project, "inference")
    rejected = next(e for e in entries if e["id"] == key)
    test_team_memory.action(desk.project, rejected, "note", note="PRIVATE raw note")
    changed, new_stamp = preparation()
    assert new_stamp != stamp
    assert {r["outcome"] for r in changed} == {"Regression", "Confirmed in that trial"}
    with pytest.raises(Problem, match="changed"):
        team.start_team(**desk.request, stamp=stamp, approved=True)
    rejected = next(e for e in team_memory.team_memory(desk.project, "inference") if e["id"] == key)
    test_team_memory.action(desk.project, rejected, "forget")
    assert preparation()[0] == result
    team_memory.record(session, dict(id="failure"), dict(base, candidate=dict(code=1, output="PRIVATE log")))
    assert {r["outcome"] for r in preparation()[0]} == {"Failed", "Confirmed in that trial"}
    desk.start()
    desk.run()
    assert desk.calls[0]["prompt"]["expertise"]["experience"] == preparation()[0]


def test_one_unconfirmed_pair_cannot_become_a_recommendation():
    before = dict(code=0, cases={"x": True}, value=4)
    result = team_memory._measurement(dict(metric="p95_ms", baseline=before, candidate=dict(before, value=2),
                                           setting="PRIVATE", before=8, after=2, verdict="improved", confirmed=False))
    sample = team_memory._observations(result)
    assert sample["outcome"] == "Inconclusive" and "PRIVATE" not in sample["detail"]
    result = team_memory._measurement(dict(baseline=before, candidate=before,
                                           evidence=dict(verdict="matched", workloadMatched=True, total=3, lost=0,
                                                         passed=2, candidatePassed=3,
                                                         metrics=[dict(name="ttft_ms", before=61, after=43)])))
    sample = team_memory._observations(result)
    assert sample["outcome"] == "Single observation" and "TTFT (ms) 61 → 43" in sample["detail"]
    result["paired"]["workloadMatched"] = False
    assert team_memory._observations(result) is None


def test_mcp_role_scoping_and_approval_invalidation(desk, monkeypatch):
    desk.request.update(area="inference", goal="Reduce P95 latency", manager={"reviewers": [1]})
    record = dict(id="PRIVATE id", stamp="PRIVATE stamp", archived=False, workspace="inference",
                  kind="benchmark", status="attention", ref={"benchmarkId": "PRIVATE"})
    monkeypatch.setattr(api, "project_experiments", lambda project: [record, dict(record, archived=True)])
    row = dict(p95Ms=130, p95TpotMs=21, outputTokensPerSecond=4, passed=8, failed=1, text="PRIVATE")
    summary = dict(before=row, after=dict(row, p95Ms=100), fixed=2, paired=9, regressed=1)
    calls = []

    def benchmark(project, key):
        assert project == desk.project and key == "PRIVATE"
        calls.append(key)
        return dict(state="done", summary=summary)

    monkeypatch.setattr(api, "benchmark_result", benchmark)
    preview = team_plan.team_preview(**desk.request)
    scope = preview["expertise"]
    assert len(calls) == 1 and "PRIVATE" not in json.dumps(scope)
    engineer, reviewer = scope["members"]
    manager = scope["manager"]
    for profile in (engineer, reviewer, manager):
        assert [t["name"] for t in profile["tools"]] == ["experiment_summary", "compare_benchmark"]
        assert all(t["access"] == "read-only" for t in profile["tools"])
        assert profile["tools"][0]["result"] == dict(workspace="inference", count=1, states={"attention": 1})
    assert "p95TpotMs" in engineer["tools"][1]["result"]["before"]
    assert "p95TpotMs" not in reviewer["tools"][1]["result"]["before"]
    assert manager["tools"][1]["result"]["before"] == dict(p95Ms=130, passed=8)
    summary["after"]["p95Ms"] += 5
    with pytest.raises(Problem, match="changed"):
        team.start_team(**desk.request, stamp=preview["stamp"], approved=True)
    assert not desk.jobs and not desk.checks
    monkeypatch.setattr(api, "benchmark_result", lambda *args: dict(state="done", summary=summary, stale=True))
    safe = team_plan.team_preview(**desk.request)["expertise"]
    assert safe["unavailable"] == ["compare_benchmark"]
    assert len(safe["members"][0]["tools"]) == 1


def test_opt_out_means_no_project_reads_and_unknown_roles_fail_closed(desk, monkeypatch):
    def denied(*args):
        pytest.fail("This operation has no project grant.")

    monkeypatch.setattr(mcp_server, "project_tools", denied)
    monkeypatch.setattr(team_memory, "observations", denied)
    assert team_mcp.collect(desk.project, "agent", {0: ("root", "run all tools")}) == ({}, [])
    with pytest.raises(Problem):
        team_plan.team_preview(**desk.request, includeProject="false")
    desk.request["includeProject"] = False
    desk.start()
    desk.run()
    expertise = desk.calls[0]["prompt"]["expertise"]
    assert expertise["knowledge"] and expertise["tools"] == expertise["experience"] == []


def test_read_only_handlers_filter_training_and_agent_data(monkeypatch):
    entry = dict(archived=False, status="decided", workspace="training", kind="training_review", ref={"reviewId": "PRIVATE"})
    prompt = dict(entry, workspace="agent", status="review", kind="prompt", ref={"experimentId": "PRIVATE"})
    monkeypatch.setattr(api, "project_experiments", lambda project: [entry, prompt])
    review = dict(stale=False, comparison=dict(practice=dict(total=80, before=62, after=64, fixed=9, regressed=7,
                                                             prompt="PRIVATE", capped=True)))
    result = dict(canVerify=True, controlPass=1, candidatePass=1, fixed=0, regressed=0,
                  rows=[dict(change="unknown", input="PRIVATE"), dict(change="same")])
    monkeypatch.setattr(api, "training_review", lambda *args: review)
    monkeypatch.setattr(api, "experiment_result", lambda *args: result)
    handlers = mcp_server.project_tools("project")
    assert handlers["training_practice"]() == dict(total=80, before=62, after=64, fixed=9, regressed=7)
    assert handlers["agent_regressions"]() == dict(total=2, before=1, after=1, fixed=0, regressed=0, unverified=1)
    grants, unavailable = team_mcp.collect("project", "training", {
        0: ("engineer", "Check training accuracy"), 1: ("engineer", "Fix spelling"), 2: ("manager", "data split"),
    })
    assert not unavailable
    assert grants[0][-1]["name"] == "training_practice" and len(grants[1]) == 1
    assert "before" not in grants[2][-1]["result"]
    review["stale"], result["canVerify"] = True, False
    assert "error" in handlers["training_practice"]() and "error" in handlers["agent_regressions"]()
    entry["archived"], prompt["archived"] = True, True
    assert handlers["training_practice"]() == handlers["agent_regressions"]() == {}


def test_single_member_checks_manager_only_when_explicitly_asked(desk):
    desk.request.update(manager=dict(reviewers=[]), workers=desk.request["workers"][:1])
    approval = team_plan.team_preview(**desk.request)
    assert approval["totalRequestLimit"] == 2
    desk.start()
    desk.run()
    assert len(desk.checks) == 1
    assert team.team_status(*desk.key)["expertise"]["manager"]["status"] == "pending"
    desk.reply = lambda prompt, **kw: dict(message="Review the same sample.")
    for _ in range(2):
        status = test_team_manager.manager(desk)
        team.team_manager_control(*desk.key, "ask", status["stamp"], "Which sample?", approved=True)
        test_team_manager.run_manager(desk)
    assert len(desk.checks) == 2 and len(desk.calls) == 3


def test_project_guide_uses_a_real_manifest_without_unrelated_metrics(desk):
    desk.request["workers"][0].update(role="Startup guide", edit=False)
    desk.start()
    desk.run()
    role = team.team_status(*desk.key)["expertise"]["members"][0]
    assert role["case"]["source"] == "ui/package.json"
    assert "tsc" in role["case"]["measurements"]["scripts"]["build"]
    assert role["tools"] == [] and role["experience"] == []
    assert role["skill"]["name"] == "inspect-startup"
    assert role["status"] == "passed"


def test_interrupted_check_cannot_silently_restart_or_leak_context(desk):
    desk.start()
    job, = desk.jobs.values()
    with team_store.transaction(*desk.key) as session:
        session["expertise"]["members"][0].update(attempts=1, status="running")
    job["state"] = "done"
    status = team.team_status(*desk.key)
    assert status["workers"][0]["state"] == "failed"
    role = status["expertise"]["members"][0]
    assert (role["status"], role["attempts"]) == ("interrupted", 1)
    assert not team.team_context(*desk.worker())["directSend"]
    assert len(desk.jobs) == 1 and not desk.checks and not desk.calls


def test_preview_cannot_mutate_cached_instructions_or_case_values(desk):
    request = team_plan.team_preview(**desk.request)
    first = request["expertise"]["members"][0]
    first["skill"]["instructions"] = "TAMPERED"
    first["case"]["measurements"]["lost"] = "TAMPERED"
    restored = team_plan.team_preview(**desk.request)
    assert request["stamp"] == restored["stamp"] and "TAMPERED" not in str(restored)
    with pytest.raises(Problem, match="changed"):
        team.start_team(**desk.request, stamp=request["stamp"], includeProject=False, approved=True)
    assert not desk.jobs
