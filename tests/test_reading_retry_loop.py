"""No automatic adoption. Count all dispatches and verify every workflow receipt."""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bluefold import api, reading_retry_loop, traces, workflow_runner
from bluefold.engine import Problem, tasks
from bluefold.reading_retry_loop import preview_reading_retry_loop as preview
from bluefold.reading_retry_loop import run_reading_retry_loop as run

from .test_harness_workflow import configure
from .test_reading_experiments import clip
from .test_traces import ref

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Workflows require WSL 2")


@pytest.fixture
def args(place):
    api.example_traces(place)
    configure(place / "home/workflows.json", True)
    case, = api.reading_retry_options(place)
    draft = dict(project=place, **ref(case), excerpt=clip("PRIVATE_METHOD keep retries bounded."), value=1)
    saved = api.save_reading_retry(**draft, stamp=api.preview_reading_retry(**draft)["stamp"])
    return dict(project=place, **ref(saved), workflow="test", version="candidate",
                budget=dict(limits=[0, 1, 2, 3], rounds=3, seconds=60))


def test_adaptive_rounds_keep_only_the_reviewed_plan_as_verification_evidence(args, place):
    review = preview(**args)
    assert review["maxCalls"] == 24 and review["rounds"] == 3
    assert [v["patch"]["value"] for v in review["variants"]] == [1, 0, 2, 3]
    assert "PRIVATE_" not in json.dumps(review)
    assert all(str(v["patch"]["value"]) in v["instruction"] for v in review["variants"])
    job = run(**args, approved=True, stamp=review["stamp"])
    status = api.task(job["id"], wait=30)
    assert status["state"] == "done", status
    result = status["result"]
    assert result["calls"] == 16 and result["version"] == "candidate"
    assert [row["limit"] for row in result["rounds"]] == [1, 0]
    assert all(row["met"] for row in result["rounds"])
    assert api.reading_retry_results(place, **ref(args)) == [result]
    assert "PRIVATE_" not in json.dumps(result) and "RF-018" not in json.dumps(result)
    assert api.trace(place, args["id"])["changeHarness"]["patch"]["value"] == 1
    candidates = [t for t in api.traces(place) if t.get("workflowId")]
    assert len(candidates) == 8
    assert next(t for t in candidates if t["name"] == "RF-018")["toolCalls"] == 2
    score = api.agent_scorecard(place, "1.7", "candidate", plan_id=args["id"])
    assert score["goal"]["status"] == "met"
    api.remove_trace(place, **ref(candidates[0]))
    stale, = api.reading_retry_results(place, **ref(args))
    assert "version" not in stale and stale["stale"] is True


def test_approval_covers_every_variant_limit_and_workflow(args, place):
    stamp = preview(**args)["stamp"]
    for approved in (False, 1, None):
        with pytest.raises(Problem, match="approve"):
            run(**args, stamp=stamp, approved=approved)
    for budget in (dict(limits=[1]), dict(limits=[0, 2]), dict(limits=[1, True, 3]), dict(limits=[1, 2, 2]),
                   dict(limits=[1, 2, 5]), dict(seconds=0), dict(seconds=True), dict(seconds=3601),
                   dict(rounds=5), dict(rounds=1), dict(freeform="retry")):
        with pytest.raises(Problem):
            preview(**dict(args, budget=args["budget"] | budget))
    for updated in (dict(seconds=59), dict(rounds=2), dict(limits=[1, 2, 3])):
        with pytest.raises(Problem, match="changed"):
            run(**dict(args, budget=args["budget"] | updated), stamp=stamp, approved=True)
    configure(place / "home/workflows.json", True, "new")
    with pytest.raises(Problem, match="changed"):
        run(**args, stamp=stamp, approved=True)
    assert not api.reading_retry_results(place, **ref(args))


def _task(check=lambda: None):
    return SimpleNamespace(check=check, tell=lambda *a, **k: None)


def test_stop_on_regression_without_partial_workflow_or_further_calls(args, place):
    # Try the saved limit then a lower one. RF-016's first lookup needs a retry.
    script = Path(__file__).resolve().parent.parent / "examples/harness_workflow/refund.py"
    (place / "home/workflows.json").write_text(json.dumps({"test": dict(
        name="Refund", command=[sys.executable, "-I", str(script)], harness=True)}))
    review = preview(**args)
    result = reading_retry_loop.work(_task(), **args, stamp=review["stamp"])
    assert result["calls"] == 14 and len(result["rounds"]) == 2
    assert "regressed" in result["stop"]
    assert result["rounds"][1]["checked"] == 6
    assert len([row for row in api.traces(place) if row.get("workflowId")]) == 8
    api.remove_trace(place, **ref(args))
    with traces.store(place) as db:
        assert not db.execute("SELECT * FROM reading_retry_loops").fetchall()


@pytest.mark.parametrize("reason", ["timeout", "cancel", "receipt", "unknown", "regression", "changed", "higher"])
def test_guard_every_dispatch(args, place, monkeypatch, reason):
    stamp = preview(**args)["stamp"]
    seen = []
    clock = [10]
    monkeypatch.setattr(reading_retry_loop, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def check():
        if seen and reason == "cancel":
            raise tasks.Cancelled

    def execute(command, payload, folder, check):
        request = json.loads(payload)
        assert set(request) == {"task", "instruction", "patch"} and b"PRIVATE_" not in payload
        patch = request["patch"]
        seen.append(patch["value"])
        if reason == "timeout":
            clock[0] += 60
        if reason == "changed":
            configure(place / "home/workflows.json", False)
        check()
        response = request["task"].partition("Lookup result: ")[2].partition(".")[0]
        if response == "unavailable":
            response = "unknown"
        if reason == "regression" or (reason == "higher" and patch["value"] == 1 and "RF-018" in request["task"]):
            response = "mistake"
        reply = dict(response=response, appliedPatch={} if reason == "receipt" else patch)
        if reason == "unknown":
            reply["verdict"] = "unknown"
        return json.dumps(reply).encode(), 1

    monkeypatch.setattr(workflow_runner, "_execute", execute)
    if reason in ("receipt", "cancel", "changed"):
        with pytest.raises(tasks.Cancelled if reason == "cancel" else Problem):
            reading_retry_loop.work(_task(check), **args, stamp=stamp)
        assert not api.reading_retry_results(place, **ref(args))
    else:
        result = reading_retry_loop.work(_task(check), **args, stamp=stamp)
        if reason == "higher":
            assert seen == [1] * 8 + [2] * 8 + [0] * 8
            assert result["calls"] == result["maxCalls"] == 24
            return
        assert result["calls"] == 1 and "version" not in result
        assert {"timeout": "Time", "unknown": "incomplete", "regression": "regressed"}[reason] in result["stop"]
    assert seen == [1] and not any(t.get("workflowId") for t in api.traces(place))


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_interrupted_worker_consumes_approval_before_dispatch(args, place, state):
    calls = place / "calls"
    program = """
import json, sys, time
from pathlib import Path
request = json.load(sys.stdin)
calls = Path(sys.argv[1])
first = not calls.exists()
with calls.open("a") as stream:
    stream.write("x")
if first:
    if sys.argv[2] == "cancelled":
        time.sleep(30)
    sys.exit(1)
print(json.dumps(dict(response="mistake", appliedPatch=request["patch"])))
"""
    command = [sys.executable, "-I", "-c", program, str(calls), state]
    (place / "home/workflows.json").write_text(json.dumps({"test": dict(name="Refund", command=command, harness=True)}))
    stamp = preview(**args)["stamp"]
    job = run(**args, approved=True, stamp=stamp)
    if state == "cancelled":
        deadline = time.monotonic() + 10
        while not calls.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        try:
            assert calls.exists()
            with pytest.raises(Problem, match="already used"):
                run(**args, approved=True, stamp=stamp)
        finally:
            api.cancel(job["id"])
    status = api.task(job["id"], wait=15)
    assert status["state"] == state, status
    if state == "failed":
        assert status["code"] == "agent_failed"
    assert not api.reading_retry_results(place, **ref(args))
    assert not any(t.get("workflowId") for t in api.traces(place))
    # A duplicate request and a duplicate worker launched before the first claim both fail closed.
    with pytest.raises(Problem, match="already used"):
        run(**args, approved=True, stamp=stamp)
    with pytest.raises(Problem, match="already used"):
        reading_retry_loop.work(_task(), **args, stamp=stamp)
    assert calls.read_text() == "x"

    fresh = preview(**args)["stamp"]
    assert fresh != stamp
    with pytest.raises(Problem, match="approve"):
        run(**args, approved=False, stamp=fresh)
    retry = run(**args, approved=True, stamp=fresh)
    done = api.task(retry["id"], wait=15)
    assert done["state"] == "done" and "regressed" in done["result"]["stop"], done
    assert calls.read_text() == "xx"
    assert api.reading_retry_results(place, **ref(args)) == [done["result"]]
    for used in (stamp, fresh):
        with pytest.raises(Problem, match="already used"):
            run(**args, approved=True, stamp=used)
