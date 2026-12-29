"""Only an opt-in operation and an integer may cross projects, never a verified result."""

import json
import os

import pytest

from bluefold import api, benchmarks, traces
from bluefold.engine import Problem
from bluefold.engine.files import home
from bluefold.engine.project import Project

from .test_benchmarks import config as config
from .test_benchmarks import finished, start, suite
from .test_benchmarks import server as server
from .test_harness import calls
from .test_harness_workflow import configure
from .test_reading_experiments import clip
from .test_traces import ref
from .test_training_comparison import ONE, TWO, finish


def share(project, lane, value):
    row, = api.reading_methods(project)["verified"]
    assert row["lane"] == lane and row["value"] == value and not row["shared"]
    args = dict(project=project, lane=lane, id=row["id"], stamp=row["stamp"])
    with pytest.raises(Problem):
        api.share_reading_method(**args)
    with pytest.raises(Problem):
        api.share_reading_method(**dict(args, stamp="changed"), approved=True)
    for _ in range(2):
        api.share_reading_method(**args, approved=True)
    method = dict(lane=lane, value=value)
    assert api.reading_methods(project / "other") == dict(available=[method], verified=[])
    assert json.loads((home() / "reading-methods.json").read_text()) == [method]
    return dict(reuse=method)


def test_training_reuses_only_steps_on_a_new_baseline_and_can_revoke(place, new):
    new()
    p = Project(place)
    finish(p, ONE)
    excerpt = clip("PRIVATE research")
    plan = api.preview_reading_training(place, ONE, 5, excerpt)
    api.draft_reading_training(place, ONE, 5, excerpt, plan["stamp"], True)
    assert api.reading_methods(place)["verified"] == []
    finish(p, TWO, matches=(0, 1, 2), step=5)
    method = share(place, "training", 5)
    other = place / "other"
    src = p.made(ONE)
    with pytest.raises(Problem):
        api.preview_reading_training(other, ONE, 5, method)
    api.create_run(other, place / "train.jsonl", place / "practice.jsonl", model=src["model"],
                   revision=src["revision"], settings={"maxSteps": 25})
    next_project = Project(other)
    finish(next_project, ONE, step=25)
    fresh = api.preview_reading_training(other, ONE, 5, method)
    assert fresh["before"] == 25 and fresh["after"] == 5
    for forged in (dict(method, quote="private"), {"reuse": dict(lane="training", value=5.0)},
                   {"reuse": dict(lane="agent", value=5)}):
        with pytest.raises(Problem):
            api.preview_reading_training(other, ONE, 5, forged)
    with pytest.raises(Problem):
        api.preview_reading_training(other, ONE, 4, method)
    with pytest.raises(Problem):
        api.draft_reading_training(other, ONE, 5, method, plan["stamp"], True)
    api.draft_reading_training(other, ONE, 5, method, fresh["stamp"], True)
    assert api.reading_training_source(other, TWO)["excerpt"] == method
    with pytest.raises(Problem):
        api.remove_reading_method("training", 5)
    api.remove_reading_method("training", 5, True)
    with pytest.raises(Problem):
        api.draft_reading_training(other, ONE, 5, method, fresh["stamp"], True)
    assert next_project.runs()[-1]["state"] == "ready" and not p.used()
    (p.folder(TWO) / "job.json").unlink()
    assert not api.reading_methods(place)["verified"]


@pytest.mark.skipif(os.name == "nt", reason="Local workflows use WSL 2")
def test_agent_only_kept_verified_retry_receipts_with_current_evidence(place):
    for i in range(2):
        trace = api.import_trace(place, calls(True, True), f"PRIVATE_{i}", "base")
        api.label_trace(place, trace["id"], trace["revision"], f"PRIVATE_{i} Lookup result: yes.", "yes",
                        "no" if i else "yes", "regression")
    source, = api.reading_retry_options(place)
    args = dict(project=place, **ref(source), excerpt=clip("PRIVATE retry."), value=0)
    saved = api.save_reading_retry(**args, stamp=api.preview_reading_retry(**args)["stamp"])
    configure(home() / "workflows.json", True)
    run = dict(project=place, **ref(saved), workflow="test", version="candidate")
    job = api.run_workflow(**run, stamp=api.workflow_preview(**run)["stamp"], approved=True)
    assert api.task(job["id"], wait=30)["state"] == "done"
    pairs = api.agent_scorecard(place, "base", "candidate", plan_id=saved["id"])
    candidate = next(t for t in api.traces(place) if t["version"] == "candidate" and t["name"] == saved["name"])
    assert not api.reading_methods(place)["verified"]
    api.record_iteration(place, **ref(saved), candidate_id=candidate["id"], candidate_revision=candidate["revision"],
                         decision="keep", note="PRIVATE review", stamp=pairs["stamp"])
    share(place, "agent", 0)
    api.remove_trace(place, **ref(candidate))
    assert not api.reading_methods(place)["verified"]


def test_inference_requires_paired_repeated_measurements_and_stable_quality(place, config, server):
    suite(place, count=30)
    config.update(version="suite", concurrency=1, repeats=2)
    base = start(place, config)
    finished(place, base, "done")
    args = dict(project=place, baseline=base, concurrency=2, excerpt=clip("PRIVATE throughput."))
    preview = api.preview_reading_inference(**args)
    draft = api.save_reading_inference(**args, stamp=preview["stamp"], approved=True)["id"]
    review = api.review_reading_inference(place, draft)
    key = api.run_benchmark(place, review["config"], review["preview"]["stamp"], approved=True, reading_draft=draft)["id"]
    finished(place, key, "done")
    # Replace loopback timings with deterministic measurements.
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, key)
        for side, ms in (("before", 20), ("after", 10)):
            db.execute("UPDATE benchmark_answers SET answer=json_set(answer,'$.elapsedMs',?) WHERE benchmark=? AND side=?",
                       (ms, key, side))
            record["summary"][side].update(activeSeconds=ms / 10, requestsPerSecond=600 / ms, p95Ms=ms)
        benchmarks.update(db, record)
    share(place, "inference", 2)
    with traces.store(place, writing=True) as db:
        db.execute("DELETE FROM benchmark_answers WHERE benchmark=? AND attempt=1", (key,))
    assert not api.reading_methods(place)["verified"]
