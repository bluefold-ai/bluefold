"""The investigation gets benchmark aggregates only, with a separate local decision check."""

import json

import pytest

from bluefold import agent_tools, agents, api, benchmark_transport, platforms, traces
from bluefold.engine import Problem, tasks

from .test_home_inference import saved


def checks(report):
    return {name: agent_tools.read(report, name) for name in agent_tools.tools(report)}


def supports(report, evidence, verdict):
    return agent_tools.verify(report, evidence, verdict)["accepted"]


def candidate_wins():
    # Synthetic control. Only the second load preserves all passes on the candidate.
    report = agent_tools.snapshot("example")
    report["rows"][2].update(recommended=False)
    report["rows"][3].update(lost=0, passed=8, failed=0, recommended=True)
    return report


def test_example_early_stop_and_ranking(monkeypatch):
    monkeypatch.setattr(traces, "store", lambda *args: pytest.fail("Example accessed a project"))
    report = agent_tools.snapshot("example")
    evidence = checks(report)
    assert set(evidence) == {"quality", "performance", "ranking"}
    assert all(v["data"]["simulated"] for v in evidence.values())
    ranking = evidence["ranking"]["data"]
    assert ranking["goal"] == "throughput"
    assert ranking["choice"] == dict(endpoint="baseline", concurrency=2, requestsPerSecond=12.5)
    assert {r["concurrency"] for r in evidence["quality"]["data"]["rows"]} == {1, 2, 4}
    assert "p95Ms" not in evidence["quality"]["data"]["rows"][0]
    assert "passed" not in evidence["performance"]["data"]["rows"][0]
    assert supports(report, {"quality": evidence["quality"]}, "keep_baseline")
    assert not supports(report, evidence, "consider_candidate")
    assert not supports(report, evidence, "insufficient")
    with pytest.raises(Problem):
        agent_tools.snapshot("example", "unrelated")


@pytest.mark.parametrize("sweep", [True, False])
def test_saved_checks_no_side_effects_or_private_fields(place, monkeypatch, sweep):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    key = saved(place, monkeypatch, sweep)

    def unexpected(*args, **kwargs):
        pytest.fail("A check must not start work or contact a provider")

    monkeypatch.setattr(benchmark_transport, "open_target", unexpected)
    monkeypatch.setattr(tasks, "begin", unexpected)
    monkeypatch.setattr(agents, "ask", unexpected)
    db = place / "eval" / "traces.sqlite3"
    original = db.read_bytes()
    report = agent_tools.snapshot(key, str(place))
    evidence = checks(report)
    assert ("ranking" in evidence) is sweep
    assert not report["simulated"]
    assert supports(report, evidence, "keep_baseline")
    assert db.read_bytes() == original
    wire = json.dumps([report, evidence], allow_nan=False)
    assert not any(label in wire for label in ("PRIVATE", key, str(place)))
    if not sweep:
        with pytest.raises(Problem):
            agent_tools.read(report, "ranking")
    trace = api.traces(place)[0]
    api.label_trace(place, trace["id"], trace["revision"], "PRIVATE_edit", "new", "changed", "regression")
    with pytest.raises(Problem, match="unchanged"):
        agent_tools.snapshot(key, str(place))


def test_candidate_gated_by_full_evidence_and_recorded_goal():
    report = candidate_wins()
    evidence = checks(report)
    assert supports(report, evidence, "consider_candidate")
    assert not supports(report, evidence, "keep_baseline")
    for omitted in evidence:
        partial = dict(evidence)
        partial.pop(omitted)
        result = agent_tools.verify(report, partial, "consider_candidate")
        assert not result["accepted"] and omitted in result["summary"]
    evidence["quality"]["data"]["rows"][3]["passed"] = 7
    assert not supports(report, evidence, "consider_candidate")
    assert report["rows"][3]["passed"] == 8


@pytest.mark.parametrize("changes", [
    {"p95Ms": 251}, {"p95Ms": None}, {"passed": 7},
    {"goodputPerSecond": None}, {"requestsPerSecond": None}, {"requestsPerSecond": 1},
    {"recommended": False},
])
def test_missing_records_or_invalid_winner_cannot_justify_adoption(changes):
    report = candidate_wins()
    report["rows"][3].update(changes)
    evidence = checks(report)
    assert evidence["ranking"]["data"]["choice"] is None
    assert not supports(report, evidence, "consider_candidate")
    assert supports(report, evidence, "insufficient")


def test_ranking_cannot_override_a_new_regression():
    report = candidate_wins()
    report["rows"][3].update(passed=7, failed=1, lost=1)
    evidence = checks(report)
    assert evidence["ranking"]["data"]["choice"] is None
    assert not supports(report, evidence, "consider_candidate")
    assert supports(report, evidence, "keep_baseline")


def test_baseline_beats_the_only_candidate_that_preserves_correctness():
    report = candidate_wins()
    report["rows"][3].update(requestsPerSecond=12, goodputPerSecond=12, recommended=False)
    report["rows"][2].update(recommended=True)
    evidence = checks(report)
    assert evidence["ranking"]["data"]["choice"]["endpoint"] == "baseline"
    assert supports(report, evidence, "keep_baseline")


def test_unranked_pair_cannot_invent_a_goal():
    report = candidate_wins()
    report.update(goal=None, rows=report["rows"][2:4])
    evidence = checks(report)
    assert not supports(report, evidence, "consider_candidate")
    assert supports(report, evidence, "insufficient")


@pytest.mark.parametrize("name", ["run_command", "deploy", "", [], None])
def test_unavailable_tools(name):
    report = agent_tools.snapshot("example")
    with pytest.raises(Problem, match="available"):
        agent_tools.read(report, name)


def test_no_evidence_or_an_unavailable_tool_result_is_not_a_verdict():
    report = agent_tools.snapshot("example")
    assert not supports(report, {}, "keep_baseline")
    assert not supports(report, dict(deploy={}), "insufficient")
