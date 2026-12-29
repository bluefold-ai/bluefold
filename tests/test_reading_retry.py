"""A passage can support a bounded retry test. The test runner never sees the passage."""

import json
import os
from collections import OrderedDict

import pytest

from bluefold import agents, api, papers, reading_retry
from bluefold.engine import Problem

from .test_harness import calls, labels
from .test_harness_workflow import configure
from .test_reading_experiments import clip, proposal
from .test_studies import unexpected
from .test_traces import ref


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(papers, "_recent", OrderedDict())
    monkeypatch.setattr(agents, "ask", unexpected)


@pytest.fixture
def request_args(place):
    api.example_traces(place)
    case, = api.reading_retry_options(place)
    assert case["example"] and case["name"] == "RF-018" and case["version"] == "1.7"
    return dict(project=place, **ref(case), excerpt=clip("PRIVATE_METHOD retry once."), value=0)


@pytest.mark.skipif(os.name == "nt", reason="Local workflows use WSL 2")
def test_review_and_run_with_receipts_then_link_decision(place, request_args):
    preview = api.preview_reading_retry(**request_args)
    assert not api.trace(place, request_args["id"]).get("changeKind")
    assert preview["successfulRetries"] == 1 and preview["recoveryCases"][0]["name"] == "RF-016"
    assert preview["passes"] == 6 and preview["count"] == 8 and preview["threshold"] == 87.5
    saved = api.save_reading_retry(**request_args, stamp=preview["stamp"])
    patch = dict(schema=1, op="limit_retries", value=0)
    assert saved["changeHarness"] == dict(finding="retry", patch=patch)
    assert saved["changeReading"]["excerpt"] == dict(request_args["excerpt"], context="")
    assert "baseline" not in saved["changeReading"]
    assert api.reading_retry_options(place) == []
    assert not any(row.get("workflowId") for row in api.traces(place))
    excerpt = request_args["excerpt"]
    row, = api.reading_method_history(place, excerpt)
    assert row["module"] == "agent" and row["route"] == ["cycle", "verify", saved["id"]]
    assert not reading_retry.history(place / "other", excerpt)
    assert not reading_retry.history(place, dict(excerpt, quote="Another excerpt"))
    assert not reading_retry.history(place, dict(excerpt, offset=1))
    assert not reading_retry.history(place, dict(excerpt, sourceId="other"))
    configure(place / "home/workflows.json", True)
    run = dict(project=place, **ref(saved), workflow="test", version="candidate")
    packet = api.workflow_preview(**run)
    assert packet["patch"] == patch and packet["count"] == 8
    assert "PRIVATE_" not in json.dumps([packet, row, preview, api.project_experiments(place)])
    with pytest.raises(Problem, match="approve"):
        api.run_workflow(**run, stamp=packet["stamp"], approved=False)
    job = api.run_workflow(**run, stamp=packet["stamp"], approved=True)
    assert api.task(job["id"], wait=30)["state"] == "done"
    score = api.agent_scorecard(place, "1.7", "candidate", plan_id=saved["id"])
    assert score["goal"]["status"] == "met" and score["after"]["pass"] == 8
    candidate = next(t for t in api.traces(place) if t["version"] == "candidate" and t["name"] == saved["name"])
    assert candidate["harnessApplied"] and candidate["toolCalls"] == 1
    decision = api.record_iteration(place, **ref(saved), candidate_id=candidate["id"], candidate_revision=candidate["revision"],
                                    decision="keep", note="Checked the receipts.", stamp=score["stamp"])
    assert decision["reading"]["excerpt"] == saved["changeReading"]["excerpt"]
    assert decision["harness"]["patch"] == patch
    history, = api.reading_method_history(place, excerpt)
    assert history["route"] == ["cycle", "repeat", decision["id"]] and "Keep" in history["detail"]


def test_only_measured_unplanned_failures_and_bounded_values(place):
    assert not api.reading_retry_options(place)
    passed = labels(place, api.import_trace(place, calls(True, False), "lookup", "a"))
    failed = labels(place, api.import_trace(place, calls(False, False), "lookup", "b"), actual="no")
    retry = labels(place, api.import_trace(place, calls(True, True), "lookup", "c"), actual="no")
    choice, = api.reading_retry_options(place)
    assert not choice["example"] and choice["id"] == retry["id"]
    excerpt = clip()
    for case in (passed, failed):
        with pytest.raises(Problem):
            api.preview_reading_retry(place, **ref(case), excerpt=excerpt, value=1)
    for value in (True, 1.5, "2", -1, 4):
        with pytest.raises(Problem):
            api.preview_reading_retry(place, **ref(retry), excerpt=excerpt, value=value)
    assert api.preview_reading_retry(place, **ref(retry), excerpt=excerpt, value=3)["threshold"] == 100
    planned = api.save_reading_experiment(place, **proposal(place, retry, excerpt))
    assert not api.reading_retry_options(place)
    with pytest.raises(Problem, match="already"):
        api.preview_reading_retry(place, **ref(planned), excerpt=excerpt, value=2)
    row, = reading_retry.history(place, excerpt)
    assert row["route"] == ["cycle", "verify", planned["id"]]


def test_review_pins_passage_patch_and_entire_suite(place, request_args):
    preview = api.preview_reading_retry(**request_args)
    for change in (dict(value=1), dict(excerpt=clip("A different passage."))):
        with pytest.raises(Problem):
            api.save_reading_retry(**dict(request_args, **change), stamp=preview["stamp"])
    protected = next(t for t in api.traces(place) if t["version"] == "1.7" and t["name"] == "RF-016")
    api.remove_trace(place, **ref(protected))
    with pytest.raises(Problem, match="changed"):
        api.save_reading_retry(**request_args, stamp=preview["stamp"])
    preview = api.preview_reading_retry(**request_args)
    papers._recent.clear()
    with pytest.raises(Problem):
        api.save_reading_retry(**request_args, stamp=preview["stamp"])
    assert not api.trace(place, request_args["id"]).get("changeKind")


@pytest.mark.skipif(os.name == "nt", reason="Local workflows use WSL 2")
def test_workflow_rechecks_saved_baseline(place, request_args):
    preview = api.preview_reading_retry(**request_args)
    saved = api.save_reading_retry(**request_args, stamp=preview["stamp"])
    protected = next(t for t in api.traces(place) if t["version"] == "1.7" and t["name"] == "RF-016")
    api.remove_trace(place, **ref(protected))
    with pytest.raises(Problem, match="baseline changed"):
        api.workflow_preview(place, **ref(saved), workflow="test", version="candidate")
