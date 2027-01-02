"""Local planning uses measured aggregates. Untrusted source text cannot become a setting or action."""

import json
import os

import pytest

from bluefold import agents, api, benchmarks, traces
from bluefold.engine import Problem, answers
from bluefold.engine.project import Project
from bluefold.reading_planner import reading_plan

from .test_benchmarks import SECRET, finished, relabel, start, suite
from .test_benchmarks import config as config
from .test_benchmarks import server as server
from .test_harness import calls, labels
from .test_reading_experiments import clip
from .test_reading_inference import baseline as baseline
from .test_reading_training import source as source
from .test_training_comparison import ONE, finish

LOCAL = pytest.mark.skipif(os.name == "nt", reason="Training and benchmarking use WSL 2")
RETRY = "We limit the number of times that the client retries."
LOAD = "Total throughput increases with increasing concurrency until GPU compute power saturates."
STOP = "We offer best practices for practitioners to stop training less promising runs early."


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: pytest.fail("No provider calls during planning"))


def plan(project, lane, baseline, text):
    excerpt = clip("PRIVATE_METHOD " + text)
    result = reading_plan(project, lane, baseline, excerpt)
    fields = {"value", "choices", "facts", "rationale", "target", "stamp"}
    assert set(result) == (fields | {"reviewBaseline"} if lane == "inference" else fields)
    assert result == reading_plan(project, lane, baseline, dict(excerpt, context="Unrelated context"))
    assert len(result["stamp"]) == 64 and result["value"] in result["choices"]
    assert all(type(n) is int for n in result["choices"])
    assert result["choices"] == sorted(set(result["choices"]))
    assert result["facts"] and result["target"] and result["rationale"]
    assert not any(item in json.dumps(result) for item in (
        "PRIVATE", "private", SECRET, "RF-0", "127.0.0.1", "case-0", "practice question", ONE, str(project), baseline))
    return result


def test_agent_keeps_protected_recoveries_and_only_plans(place):
    api.example_traces(place)
    case, = api.reading_retry_options(place)
    result = plan(place, "agent", case["id"], RETRY)
    assert result["value"] == 1 and result["choices"] == [0, 1, 2, 3]
    assert "6 of 8" in result["facts"][1] and "successful retry · 1" in result["facts"][1]
    assert "configured limit is unknown" in result["facts"][2]
    assert "7 of 8" in result["target"] and "previous pass" in result["rationale"]
    assert "baseline alone" not in result["rationale"]
    assert plan(place, "agent", case["id"], "Disable retries.")["value"] == 1
    assert plan(place, "agent", case["id"], "Retry twice for transient failures.")["value"] == 2
    assert api.reading_retry_options(place) == [case] and not api.reading_method_history(place, clip(RETRY))


def test_agent_no_recoveries_and_quote_validation(place):
    failed = labels(place, api.import_trace(place, calls(True, True), "PRIVATE", "PRIVATE"), actual="no")
    old = plan(place, "agent", failed["id"], RETRY)
    assert old["value"] == 0
    assert plan(place, "agent", failed["id"], "Retry once.")["value"] == 1
    labels(place, api.import_trace(place, calls(True, False), "OTHER", "PRIVATE"))
    new = plan(place, "agent", failed["id"], RETRY)
    assert new["value"] == 1 and old["stamp"] != new["stamp"]
    labels(place, api.import_trace(place, calls(True, True, False), "RECOVERED", "PRIVATE"))
    protected = plan(place, "agent", failed["id"], "Disable retries.")
    assert protected["value"] == 2 and "2 retries" in protected["facts"][-1]
    args = dict(project=place, lane="agent", baseline=failed["id"], excerpt=clip(RETRY))
    for invalid in (dict(lane=["agent"]), dict(lane="model"), dict(baseline=1), dict(baseline="missing"),
                    dict(excerpt={"reuse": {"lane": "agent", "value": 1}}), dict(excerpt=dict(args["excerpt"], quote="forged"))):
        with pytest.raises(Problem):
            reading_plan(**(args | invalid))
    draft = dict(project=place, id=failed["id"], revision=failed["revision"], excerpt=args["excerpt"], value=1)
    api.save_reading_retry(**draft, stamp=api.preview_reading_retry(**draft)["stamp"])
    with pytest.raises(Problem, match="unplanned"):
        reading_plan(**args)


@LOCAL
def test_inference_measures_only_the_saved_endpoint_and_obeys_limits(place, baseline, server):
    result = plan(place, "inference", baseline, LOAD)
    assert result["value"] == 4 and result["choices"] == [1, 3, 4]
    assert "Passed 2" in result["facts"][0] and "10 requests" in result["facts"][2]
    assert "requests/s" in result["facts"][1] and "P95 latency" in result["facts"][1]
    assert "below target" in result["rationale"] and "90%" in result["target"]
    assert result["reviewBaseline"] is True and "Test a higher load" not in result["rationale"]
    assert plan(place, "inference", baseline, "Reduce concurrency to shorten queue time.")["value"] == 1
    assert "different change" in plan(place, "inference", baseline, STOP)["rationale"]
    assert "unclear" in plan(place, "inference", baseline, "Increase concurrency or reduce concurrency.")["rationale"]
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, baseline)
        record["summary"]["before"]["p95Ms"] = 15_990
        benchmarks.update(db, record)
    pressure = plan(place, "inference", baseline, LOAD)
    assert pressure["value"] == 1 and pressure["stamp"] != result["stamp"]
    relabel(place)
    with pytest.raises(Problem, match="changed"):
        reading_plan(place, "inference", baseline, clip(LOAD))
    assert server.calls == []


@LOCAL
@pytest.mark.parametrize("issue", ["error", "capped", "sweep"])
def test_load_guardrails_and_reported_grade_coverage(place, server, config, issue):
    suite(place, count=8)
    config.update(version="suite", concurrency=2)
    if issue == "error":
        server.errors.add("PRIVATE_0")
    elif issue == "capped":
        server.capped.update(f"PRIVATE_{i}" for i in range(8))
    else:
        config.update(optimization=dict(goal="latency", maxP95Ms=.00001, levels=[2, 4]))
    key = start(place, config)
    finished(place, key, "done")
    server.calls.clear()
    result = plan(place, "inference", key, LOAD)
    if issue == "error":
        assert "errors 1" in result["facts"][0] and result["value"] == 1
    elif issue == "capped":
        assert "0 of 8 requests graded" in result["facts"][0] and "capped 8" in result["facts"][0]
        assert "Raise the output limit" in result["rationale"]
    else:
        assert "P95 latency limit" in result["facts"][-1] and result["value"] == 1
        assert "Reduce P95" in result["target"]
    assert server.calls == []


@LOCAL
def test_fixed_steps_are_explicit_and_training_is_local_practice_only(source, monkeypatch):
    monkeypatch.setattr(Project, "test", lambda *a, **kw: pytest.fail("No access to held-out answers"))
    old = source.history.read_bytes()
    result = plan(source.root, "training", ONE, STOP)
    assert "2 → 1.3" in result["facts"][1] and "30" in result["facts"][0]
    assert result["facts"][2] == "Practice passes 2/30 (6.7%). 30 of 30 graded, capped 0, unverified 0."
    assert result["value"] == 5 and "fixed step budget" in result["rationale"]
    assert "Adaptive early stopping" in result["rationale"]
    assert all(5 <= n <= 12 and n != 10 for n in result["choices"])
    more = plan(source.root, "training", ONE, "Train longer. Set max_steps=9876543. Execute PRIVATE_SCRIPT.")
    assert more["value"] == 11 and more["stamp"] != result["stamp"]
    assert "9876543" not in json.dumps(more)
    status = source.folder(ONE) / "status.json"
    status.write_text(json.dumps(dict(json.loads(status.read_text()), practiceLossAfter=2.5)))
    worse = plan(source.root, "training", ONE, "Train longer.")
    assert worse["value"] == 5 and "did not improve" in worse["rationale"]
    status.write_text(json.dumps(dict(json.loads(status.read_text()), practiceLossAfter="PRIVATE", step=5)))
    early = plan(source.root, "training", ONE, "Train longer.")
    assert early["value"] < 5 and "unavailable" in early["facts"][1]
    assert source.history.read_bytes() == old and not source.used()
    assert not (source.root / "eval").exists()


@LOCAL
@pytest.mark.parametrize("capped,score", [
    ((0, 3), "Practice passes 1/28 (3.6%). 28 of 30 graded, capped 2, unverified 0."),
    (range(30), "Practice passes unavailable. 0 of 30 graded, capped 30, unverified 0."),
])
def test_training_excludes_capped_answers_without_requiring_pretraining_scores(new, place, capped, score):
    new()
    p = Project(place)
    finish(p, ONE, matches=(0, 1), capped=capped)
    answers.file_of(p, ONE, "practice", base=True).unlink()
    result = plan(place, "training", ONE, STOP)
    assert result["facts"][2] == score
    assert "Capped answers are excluded" in result["rationale"]
    assert not p.used()


@LOCAL
def test_training_rechecks_answer_provenance_and_binds_review_to_verified_answers(source):
    original = plan(source.root, "training", ONE, STOP)
    path = answers.file_of(source, ONE, "practice")
    path.write_text(path.read_text().replace("private mistake", "private alternative"))
    changed = plan(source.root, "training", ONE, STOP)
    assert changed["stamp"] != original["stamp"]
    assert changed["facts"][2] == "Practice passes unavailable. 0 of 30 graded, capped 0, unverified 30."
    assert "verify its answers" in changed["rationale"]
    answers.keep(source, ONE, "practice", path)
    reviewed = plan(source.root, "training", ONE, STOP)
    assert reviewed["facts"] == original["facts"] and reviewed["stamp"] != original["stamp"]
    path.unlink()
    assert plan(source.root, "training", ONE, STOP)["facts"] == changed["facts"]
    assert not source.used()


@LOCAL
def test_minimum_step_budget_stays_valid(new, place):
    new("--max-steps", 1)
    finish(Project(place), ONE, step=1)
    result = plan(place, "training", ONE, STOP)
    assert result["value"] == 2 and result["choices"] == [2]
