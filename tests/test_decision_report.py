"""Release guidance stays local, deliberately aggregate and conservative."""

import json

import pytest

from bluefold import agents, api, traces
from bluefold.decision_report import report
from bluefold.engine import Problem

BASE = "PRIVATE_BASE"
NEXT = "PRIVATE_NEXT"
GOLD = "PRIVATE_GOLD"


def add(project, version, name="PRIVATE_CASE", actual=GOLD, expected=GOLD, status="ok", **usage):
    data = dict(type="result", subtype="success", is_error=status == "error", result="PRIVATE_LOG", **usage)
    if status == "unknown":
        data = dict(type="system", subtype="init")
    t = api.import_trace(project, json.dumps(data), name, version)
    return api.label_trace(project, t["id"], t["revision"], "PRIVATE_PROMPT " + name, expected, actual, "regression")


def plan(project, source, metric="correctness", threshold=None):
    return api.plan_trace_change(project, source["id"], source["revision"], "prompt",
                                 "PRIVATE_INSTRUCTION", "PRIVATE_TARGET", metric=metric, threshold=threshold)


def test_read_only_and_no_identity_or_case_text_in_export(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "ask", lambda *a, **k: pytest.fail("Unexpected request"))
    project = tmp_path / "PRIVATE_PATH"
    source = add(project, BASE, actual="PRIVATE_WRONG")
    other = add(project, NEXT)
    active = plan(project, source, threshold=95)
    db = project / "eval" / "traces.sqlite3"
    previous = db.read_bytes()
    result = report(project, BASE, NEXT, active["id"])
    assert db.read_bytes() == previous
    assert result == report(project, BASE, NEXT, active["id"])
    assert result["status"] == "review" and result["reasons"]
    assert result["cases"] == result["fixed"] == 1
    assert result["regressed"] == result["unknown"] == result["excluded"] == 0
    assert "Ready for human review" in result["markdown"] and "95%" in result["markdown"]
    raw = json.dumps(result)
    for forbidden in ("PRIVATE", str(tmp_path), source["id"], other["id"], "stamp", "rows"):
        assert forbidden not in raw


def test_empty_or_mismatched_cases_cannot_be_reviewed(tmp_path):
    assert report(tmp_path, BASE, NEXT)["status"] == "incomplete"
    assert not (tmp_path / "eval").exists()
    add(tmp_path, BASE)
    add(tmp_path, NEXT, expected="PRIVATE_CHANGED")
    add(tmp_path, BASE, "PRIVATE_MISSING")
    add(tmp_path, NEXT, "PRIVATE_EXTRA")
    result = report(tmp_path, BASE, NEXT)
    assert result["status"] == "incomplete" and result["cases"] == 0 and result["excluded"] == 3
    assert "PRIVATE" not in json.dumps(result)
    add(tmp_path, BASE, "PRIVATE_MATCHED")
    add(tmp_path, NEXT, "PRIVATE_MATCHED")
    partial = report(tmp_path, BASE, NEXT)
    assert partial["cases"] == 1 and partial["status"] == "incomplete"
    assert "1 of 4" in partial["markdown"]


def test_regressions_block_even_if_total_pass_rate_rises_or_a_case_is_missing(tmp_path):
    api.example_traces(tmp_path)
    result = report(tmp_path, "1.7", "1.8")
    assert (result["status"], result["fixed"], result["regressed"]) == ("blocked", 2, 1)
    assert "RF-" not in result["markdown"] and "simulated" in result["markdown"]
    add(tmp_path, "1.7")
    assert report(tmp_path, "1.7", "1.8")["status"] == "blocked"


def test_sample_only_never_indicates_real_verification(tmp_path):
    api.example_traces(tmp_path)
    with traces.store(tmp_path) as db:
        cases = traces.regression(db, "1.7")
    api.score_traces(tmp_path, "1.7", NEXT, traces.suite_stamp(cases),
                     [dict(id=t["name"], response=t["expected"]) for t in cases.values()])
    result = report(tmp_path, "1.7", NEXT)
    assert result["fixed"] == 2 and result["status"] == "incomplete"
    assert "real executions" in result["markdown"]


def test_prompt_trial_staleness_checked_even_without_a_numerical_goal(tmp_path):
    active = plan(tmp_path, add(tmp_path, BASE))
    traces.score(tmp_path, BASE, NEXT, api.regression_suite(tmp_path, BASE)["stamp"],
                 [{"id": active["name"], "response": GOLD}], simulation=True,
                 trial_source=(active["id"], active["revision"]))
    result = report(tmp_path, BASE, NEXT, active["id"])
    assert result["status"] == "incomplete" and "simulated" in result["markdown"]
    updated = plan(tmp_path, active)
    stale = report(tmp_path, BASE, NEXT, updated["id"])
    assert stale["status"] == "incomplete" and "changed" in stale["markdown"]
    api.plan_trace_change(tmp_path, updated["id"], updated["revision"], "", "")
    assert report(tmp_path, BASE, NEXT, updated["id"])["status"] == "incomplete"


def test_unknown_outcomes_checks_and_runtime_status(tmp_path):
    add(tmp_path, BASE)
    add(tmp_path, NEXT, actual="")
    result = report(tmp_path, BASE, NEXT)
    assert result["status"] == "incomplete" and result["unknown"] == 1
    add(tmp_path, "verified")
    assert report(tmp_path, BASE, "verified", require_checks=True)["status"] == "incomplete"
    add(tmp_path, "interrupted", status="unknown")
    assert report(tmp_path, BASE, "interrupted")["status"] == "incomplete"
    add(tmp_path, "errored", status="error")
    assert report(tmp_path, BASE, "errored")["status"] == "blocked"


def test_supplied_checks_override_exact_match_and_proven_failures_are_decisive(tmp_path):
    add(tmp_path, BASE)
    stamp = api.regression_suite(tmp_path, BASE)["stamp"]
    for verdict in ("pass", "fail", "unknown"):
        api.score_traces(tmp_path, BASE, verdict, stamp, [
            dict(id="PRIVATE_CASE", response=GOLD, verdict=verdict, check=dict(id="save@1", fingerprint="read-back"))
        ])
    result = report(tmp_path, "pass", "fail", require_checks=True)
    assert result["status"] == "blocked" and result["regressed"] == 1
    assert report(tmp_path, "fail", "pass", require_checks=True)["status"] == "review"
    assert report(tmp_path, "pass", "unknown")["status"] == "incomplete"


def test_cost_and_deadline_are_inclusive_but_known_overruns_block(tmp_path):
    add(tmp_path, BASE, duration_ms=100, total_cost_usd=0.25)
    add(tmp_path, NEXT, duration_ms=100, total_cost_usd=0.25)
    result = report(tmp_path, BASE, NEXT, deadline_ms=100, budget_usd=.25)
    assert result["status"] == "review"
    assert "100 ms per request" in result["markdown"] and "0.25 USD per request" in result["markdown"]
    assert report(tmp_path, BASE, NEXT, deadline_ms=99)["status"] == "blocked"
    assert report(tmp_path, BASE, NEXT, budget_usd=.24)["status"] == "blocked"
    add(tmp_path, "late", duration_ms=101)
    assert report(tmp_path, BASE, "late", budget_usd=1)["status"] == "incomplete"
    mixed = report(tmp_path, BASE, "late", deadline_ms=100, budget_usd=1)
    assert mixed["status"] == "blocked" and "deadline" in mixed["markdown"]
    add(tmp_path, "free", duration_ms=0, total_cost_usd=0)
    assert report(tmp_path, BASE, "free", deadline_ms=0, budget_usd=0)["status"] == "review"


def test_partial_measurements_only_show_coverage_never_projected_gains(tmp_path):
    for version in (BASE, NEXT):
        add(tmp_path, version, duration_ms=12345, total_cost_usd=456.78, usage={"input_tokens": 98765, "output_tokens": 1})
        add(tmp_path, version, "PRIVATE_SECOND")
    result = report(tmp_path, BASE, NEXT)
    assert "1/2" in result["markdown"]
    for missing in ("12345", "456.78", "98766"):
        assert missing not in json.dumps(result)
    for metric in ("latency", "tokens", "cost", "reliability"):
        t = next(t for t in api.traces(tmp_path) if t["version"] == BASE)
        active = plan(tmp_path, t, metric)
        assert report(tmp_path, BASE, NEXT, active["id"])["status"] == "incomplete"


def test_suite_goal_and_limits_are_separate(tmp_path):
    source = add(tmp_path, BASE, duration_ms=200)
    add(tmp_path, NEXT, duration_ms=100)
    active = plan(tmp_path, source, "latency", 50)
    assert report(tmp_path, BASE, NEXT, active["id"])["status"] == "review"
    assert report(tmp_path, BASE, NEXT, active["id"], deadline_ms=99)["status"] == "blocked"
    updated = plan(tmp_path, active, "latency", 51)
    missed = report(tmp_path, BASE, NEXT, updated["id"])
    assert missed["status"] == "blocked" and "suite goal" in missed["markdown"]
    incomplete = plan(tmp_path, updated, "cost", 0)
    assert report(tmp_path, BASE, NEXT, incomplete["id"])["status"] == "incomplete"


@pytest.mark.parametrize("bad", [dict(deadline_ms=-1), dict(budget_usd=float("nan")), dict(require_checks="yes")])
def test_invalid_rules_follow_scorecard_validation(tmp_path, bad):
    with pytest.raises(Problem):
        report(tmp_path, BASE, NEXT, **bad)


def save_workflow(project, source, versions, durations=None):
    from bluefold import workflows

    with traces.store(project, writing=True) as db:
        cases = traces.regression(db, BASE)
        for attempt, version in enumerate(versions, 1):
            duration = 100 if durations is None else durations[attempt - 1]
            meta = dict(workflowId="PRIVATE_WORKFLOW", workflowAttempt=attempt, workflowAttempts=len(versions),
                        workflowCases=len(cases), workflowBaseline=traces.suite_stamp(cases),
                        trialSource=source["id"], trialRevision=source["revision"])
            for case in cases.values():
                workflows._save(db, case, dict(durationMs=duration, response=GOLD, toolCalls=1, toolErrors=0), version, meta)


def test_workflow_rechecks_the_whole_original_suite_without_an_explicit_plan(tmp_path):
    source = plan(tmp_path, add(tmp_path, BASE))
    second = add(tmp_path, BASE, "PRIVATE_SECOND")
    save_workflow(tmp_path, source, [NEXT])
    current = report(tmp_path, BASE, NEXT)
    assert current["status"] == "review"
    assert "PRIVATE" not in json.dumps(current)
    plan(tmp_path, second)
    for link in (source["id"], None):
        stale = report(tmp_path, BASE, NEXT, plan_id=link)
        assert stale["status"] == "incomplete" and "changed" in stale["markdown"]


def test_repeated_workflow_requires_all_sibling_attempts_and_a_stability_note(tmp_path):
    source = plan(tmp_path, add(tmp_path, BASE))
    save_workflow(tmp_path, source, [NEXT, "PRIVATE_SIBLING"])
    result = report(tmp_path, BASE, NEXT)
    assert result["status"] == "review"
    assert "one attempt" in result["markdown"] and "full stability report" in result["markdown"]
    assert "PRIVATE" not in json.dumps(result)
    sibling = next(t for t in api.traces(tmp_path) if t["version"] == "PRIVATE_SIBLING")
    api.remove_trace(tmp_path, sibling["id"], sibling["revision"])
    for link in (None, source["id"]):
        stale = report(tmp_path, BASE, NEXT, link)
        assert stale["status"] == "incomplete" and "changed" in stale["markdown"]


def test_preview_rejects_a_changed_comparison(tmp_path):
    api.example_traces(tmp_path)
    stamp = api.agent_scorecard(tmp_path, "1.7", "1.8")["stamp"]
    assert api.decision_report(tmp_path, "1.7", "1.8", stamp=stamp)["status"] == "blocked"
    with pytest.raises(Problem, match="comparison changed"):
        api.decision_report(tmp_path, "1.7", "1.8", deadline_ms=20, stamp=stamp)


def test_other_attempt_failure_cannot_be_hidden_by_selecting_the_best(tmp_path):
    source = plan(tmp_path, add(tmp_path, BASE))
    save_workflow(tmp_path, source, [NEXT, "PRIVATE_OTHER"])
    with traces.store(tmp_path, writing=True) as db:
        other = next(iter(traces.regression(db, "PRIVATE_OTHER").values()))
        other.update(actual="incorrect", outcome="fail")
        traces.persist(db, other)
    report = api.decision_report(tmp_path, BASE, NEXT)
    assert report["status"] == "blocked" and report["regressed"] == 0
    assert "1 of 2 executions" in report["markdown"] and "PRIVATE" not in report["markdown"]


@pytest.mark.parametrize(("duration", "expected"), [(100, "review"), (101, "blocked"), (None, "incomplete")])
def test_other_attempt_deadline_checked_when_selected_run_passed(tmp_path, duration, expected):
    source = plan(tmp_path, add(tmp_path, BASE, duration_ms=100))
    save_workflow(tmp_path, source, [NEXT, "PRIVATE_OTHER"], durations=[100, duration])
    result = report(tmp_path, BASE, NEXT, source["id"], deadline_ms=100)
    assert result["status"] == expected
    assert "PRIVATE" not in result["markdown"]


def test_correct_answer_with_runtime_error_remains_blocked_after_keep(tmp_path):
    source = plan(tmp_path, add(tmp_path, BASE, actual="PRIVATE_MISS"), threshold=100)
    candidate = add(tmp_path, NEXT, status="error")
    card = api.agent_scorecard(tmp_path, BASE, NEXT, plan_id=source["id"])
    assert card["goal"]["status"] == "met" and card["fixed"] == 1
    assert card["evidence"]["status"] == "blocked"
    assert "runtime errors" in card["evidence"]["reasons"][0]
    api.record_iteration(tmp_path, source["id"], source["revision"], candidate["id"], candidate["revision"],
                         "keep", "Investigate runtime.", stamp=card["stamp"])
    saved = api.iterations(tmp_path)[0]["suite"]
    assert saved["evidence"] == card["evidence"]
    assert "PRIVATE" not in json.dumps(saved)


def test_sibling_checks_have_the_same_scope_in_the_card_report_and_stability_panel(tmp_path):
    source = plan(tmp_path, add(tmp_path, BASE, actual="PRIVATE_MISS"))
    save_workflow(tmp_path, source, [NEXT, "PRIVATE_OTHER"])
    initial = api.agent_scorecard(tmp_path, BASE, NEXT, plan_id=source["id"])
    assert initial["evidence"]["status"] == "review"
    with traces.store(tmp_path, writing=True) as db:
        other = next(iter(traces.regression(db, "PRIVATE_OTHER").values()))
        other["verdict"] = "pass"
        traces.persist(db, other)
    with pytest.raises(Problem, match="comparison changed"):
        api.decision_report(tmp_path, BASE, NEXT, plan_id=source["id"], stamp=initial["stamp"])
    card = api.agent_scorecard(tmp_path, BASE, NEXT, plan_id=source["id"])
    assert card["unknown"] == card["checkGaps"] == 1 and card["fixed"] == 0
    assert card["evidence"]["status"] == "incomplete"
    assert card["evidence"]["repeats"] == dict(selected=1, attempts=2, passed=1, total=2)
    assert "PRIVATE" not in json.dumps(card["evidence"])
    assert api.workflow_stability(tmp_path, NEXT)["passAllK"] is None
    assert report(tmp_path, BASE, "PRIVATE_OTHER")["status"] == "incomplete"


def test_workflow_does_not_lose_the_original_check_when_reused_as_a_baseline(tmp_path):
    source = add(tmp_path, "origin")
    stamp = api.regression_suite(tmp_path, "origin")["stamp"]
    api.score_traces(tmp_path, "origin", BASE, stamp, [dict(id=source["name"], response=GOLD, verdict="fail")])
    active = plan(tmp_path, next(t for t in api.traces(tmp_path) if t["version"] == BASE))
    save_workflow(tmp_path, active, [NEXT, "PRIVATE_SECOND"])
    card = api.agent_scorecard(tmp_path, BASE, NEXT, plan_id=active["id"])
    assert card["unknown"] == card["checkGaps"] == 1 and not card["fixed"]
    assert card["evidence"]["repeats"]["passed"] == 0
    assert api.workflow_stability(tmp_path, NEXT)["eligible"] == 0
    assert api.agent_scorecard(tmp_path, NEXT, "origin")["before"]["unverified"] == 1
