"""Measure controlled trials against real job manifests and synthetic practice records."""

import json
import subprocess

import pytest

from bluefold.engine import job
from bluefold.engine.project import Project
from bluefold.training_policy import assess, proposal

from .conftest import REVISION, write
from .test_training_comparison import ONE, TWO, finish


@pytest.fixture
def reference(place, new, monkeypatch):
    new("--system", "PRIVATE")
    project = Project(place)
    finish(project, ONE)
    monkeypatch.setattr(Project, "test", lambda *a: pytest.fail("test data opened"))
    monkeypatch.setattr(Project, "use_test", lambda *a: pytest.fail("test released"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("no training, agent or SSH"))
    return project


def candidate(p, matches=(0, 1, 2), **settings):
    model = p.root / "models--some--model/snapshots" / REVISION
    config = {**p.runs()[0]["settings"], "batch": 2, **settings}
    trial = job.create(p, ("train.jsonl", "practice.jsonl", "test.jsonl"), "trl", "sft",
                       model_dir=model, system="PRIVATE", settings_=config)["run"]
    finish(p, trial, matches=matches)
    return trial


def samples(p, run, **metrics):
    series = [dict(step=i + 1, loss=2 / (i + 1), **{key: values[i] for key, values in metrics.items()})
              for i in range(len(next(iter(metrics.values()))))]
    write(p.folder(run) / "metrics.jsonl", series)


def test_quality_requires_matching_evidence_and_no_regressions(reference):
    candidate(reference, timeLimitMinutes=1)
    result = assess(".", ONE, TWO, "quality", "batch")
    assert result["status"] == "candidate" and result["fixed"] == 1 and result["paired"] == 30
    assert (result["before"], result["after"]) == (2, 3)
    assert assess(".", ONE, TWO, "quality", "maxSteps")["status"] == "inconclusive"
    other = candidate(reference, matches=(0, 2, 3, 4))
    assert assess(".", ONE, other, "quality", "batch")["status"] == "regressed"
    twin = candidate(reference, matches=(0, 1))
    assert assess(".", ONE, twin, "quality", "batch")["status"] == "unchanged"
    changed = candidate(reference, seed=33)
    assert assess(".", ONE, changed, "quality", "batch")["status"] == "inconclusive"
    (reference.folder(TWO) / "answers/practice.jsonl").unlink()
    assert assess(".", ONE, TWO, "quality", "batch")["status"] == "inconclusive"


@pytest.mark.parametrize(("fixed", "status", "chance"), [(1, "candidate", "50.0%"), (4, "candidate", "6.2%"), (5, "improved", "3.1%")])
def test_a_gain_that_can_be_luck_is_a_candidate(reference, fixed, status, chance):
    trial = candidate(reference, matches=range(2 + fixed))
    result = assess(".", ONE, trial, "quality", "batch")
    assert (result["status"], result["fixed"], result["regressed"]) == (status, fixed, 0) and chance in result["reason"]
    # An agent reads the same word for the same trial in the history and in the rounds.
    plan = proposal(".", ONE, "quality", "batch", [8], [dict(run=trial, changed=dict(batch=2), result=result)])
    facts = json.loads(plan["message"].split("\n\n", 1)[1])
    assert [facts[k][0]["status"] for k in ("practiceHistory", "rounds")] == [status, status]


def test_remote_context_and_replanning(reference):
    candidate(reference, matches=(0, 2, 3, 4))
    address = dict(host="PRIVATE_REMOTE", index="1", name="box", nameOfGPU="GPU", memory=24000)
    with reference.lock():
        for run in (ONE, TWO):
            reference.add("sent", run, to="box", target=address)
    assert assess(".", ONE, TWO, "quality", "batch")["status"] == "regressed"
    plan = proposal(".", ONE, "quality", "auto", None, [])
    assert plan["candidates"][0]["after"] == 3 and plan["candidates"][0]["setting"] == "batch"
    assert all(word not in plan["message"] for word in ("PRIVATE", ONE, TWO, "test question", "practice question 1"))
    grid = [2, 2, 3, 4, 8]
    earlier = [dict(run=TWO, changed=dict(batch=3), result=dict(reason="PRIVATE", status="unchanged"))]
    plan = proposal(".", ONE, "quality", "batch", grid, earlier)
    assert [x["after"] for x in plan["candidates"]] == [8]
    assert "PRIVATE" not in plan["message"]
    with reference.lock():
        reference.add("sent", TWO, to="box", target=dict(address, index="2"))
    assert assess(".", ONE, TWO, "quality", "batch")["status"] == "inconclusive"
    assert [c["after"] for c in proposal(".", ONE, "quality", "batch", grid, earlier)["candidates"]] == [2, 8]


@pytest.mark.parametrize("goal", ["memory", "speed"])
def test_missing_baseline_hardware_stops_unless_fresh_reference(reference, goal):
    assert not proposal(".", ONE, goal, "auto", None, [])["candidates"]
    first = proposal(".", ONE, goal, "auto", None, [], fresh=True)
    assert first["candidates"][0]["after"] == (2 if goal == "memory" else 8)
    assert "2%" in first["diagnosis"] and "practiceHistory" in first["message"]
    assert "evalLoss" not in first["message"]
    candidate(reference)
    assert assess(".", ONE, TWO, goal, "batch")["status"] == "inconclusive"


def test_memory_requires_peak_coverage_and_no_practice_regression(reference):
    other = candidate(reference, matches=(0, 2, 3, 4))
    samples(reference, ONE, **{"gpu/memory_gib": [10, 9, 10, 11]})
    samples(reference, other, **{"gpu/memory_used_mib": [5000, 6000, 4000, 6000]})
    assert assess(".", ONE, other, "memory", "batch")["status"] == "regressed"
    trial = candidate(reference)
    samples(reference, trial, **{"gpu/memory_used_mib": [5000, 6000, 4000]})
    assert assess(".", ONE, trial, "memory", "batch")["status"] == "inconclusive"
    samples(reference, trial, **{"gpu/memory_used_mib": [5000, 6144, 4000, 5000]})
    result = assess(".", ONE, trial, "memory", "batch")
    assert result["status"] == "improved" and result["samples"] == 4
    assert (result["before"], result["after"], result["unit"]) == (11, 6, "GiB")


def test_speed_uses_matched_steps_and_median(reference):
    candidate(reference)
    samples(reference, ONE, **{"train/tokens_per_second": [100, 100, 100, 9]})
    for rate, status in ((101, "unchanged"), (102, "improved"), (97, "regressed")):
        samples(reference, TWO, tokens_per_second=[rate, rate, 100000])
        verdict = assess(".", ONE, TWO, "speed", "batch")
        assert verdict["status"] == status and verdict["after"] == rate and verdict["samples"] == 3
    samples(reference, TWO, **{"eval/tokens_per_second": [400, 500, 600]})
    assert assess(".", ONE, TWO, "speed", "batch")["status"] == "inconclusive"


def test_elapsed_rates_require_matched_monotonic_counters(reference):
    candidate(reference)
    samples(reference, ONE, tokens=[20, 40, 60, 80], seconds=[1, 2, 3, 4])
    samples(reference, TWO, tokens=[40, 80, 120, 160], seconds=[1, 2, 3, 4])
    result = assess(".", ONE, TWO, "speed", "batch")
    assert result["status"] == "improved" and result["samples"] == 3
    assert result["before"] == 20 and result["after"] == 40
    samples(reference, TWO, tokens=[40, 80, 120, 160, 5], seconds=[1, 2, 3, 4, 5])
    assert assess(".", ONE, TWO, "speed", "batch")["status"] == "inconclusive"


def test_oom_retries_smaller_batch_and_never_sends_failure_text(reference):
    with reference.lock():
        row = reference.runs()[0]
        reference.add("created", TWO, settings={**row["settings"], "batch": 8}, set=row["set"])
        reference.add("ended", TWO, state="failed", endedBy="out_of_memory", reason="PRIVATE")
    result = assess(".", ONE, TWO, "quality", "batch")
    assert result["status"] == "failed" and result["code"] == "out_of_memory"
    plan = proposal(".", ONE, "quality", "auto", None, [dict(run=TWO, result=result, changed={"batch": 8})])
    one, *others = plan["candidates"]
    assert one["setting"] == "batch" and one["after"] == 2
    assert all(c["setting"] != "batch" or c["after"] < 8 for c in others)
    assert "PRIVATE" not in json.dumps(plan)


def test_perfect_practice_set_blocks_quality_trials(reference):
    perfect = candidate(reference, matches=range(30))
    (reference.folder(perfect) / "answers/practice-before.jsonl").unlink()
    plan = proposal(".", perfect, "quality", "auto", None, [])
    assert not plan["candidates"] and "correct" in plan["diagnosis"]
    assert proposal(".", perfect, "quality", "auto", None, [], fresh=True)["candidates"]


@pytest.mark.parametrize(("right", "said"), [
    (25, None), (26, "Only 4 practice answers are still wrong"), (29, "Only 1 practice answer is still wrong")])
def test_too_few_wrong_answers_are_said_and_trials_stay_open(reference, right, said):
    run = candidate(reference, matches=range(right))
    samples(reference, run, tokens_per_second=[100, 100, 100])
    plan = proposal(".", run, "quality", "auto", None, [])
    # The window looks for the first suggestion at the start of this text.
    assert plan["candidates"] and plan["diagnosis"].startswith(plan["candidates"][0]["reason"])
    assert said in plan["diagnosis"] if said else "still wrong" not in plan["diagnosis"]
    assert "still wrong" not in plan["message"]
    # A new GPU reference has no answers yet, and hardware goals are not judged by new right answers.
    for goal, fresh in (("quality", True), ("speed", False)):
        other = proposal(".", run, goal, "auto", None, [], fresh=fresh)
        assert other["candidates"] and "still wrong" not in other["diagnosis"]


def test_ambiguous_hardware_or_mismatched_capacity_is_inconclusive(reference):
    candidate(reference)
    samples(reference, ONE, gpu_memory_used_gib=[6, 8, 10], gpu_memory_total_gib=[12] * 3)
    samples(reference, TWO, gpu_memory_used_gib=[5, 6, 7], gpu_memory_total_gib=[8] * 3)
    assert assess(".", ONE, TWO, "memory", "batch")["status"] == "inconclusive"
    samples(reference, TWO, gpu_memory_used_gib=[5, 6, 7], gpu_memory_total_gib=[12] * 3,
            gpu_memory_used_pct=[90, 90, 90])
    assert assess(".", ONE, TWO, "memory", "batch")["status"] == "inconclusive"
    samples(reference, TWO, gpu_memory_used_gib=[5, 6, 9.8], gpu_memory_total_gib=[12] * 3)
    assert assess(".", ONE, TWO, "memory", "batch")["status"] == "improved"


def test_validation_rise_guides_next_step_and_incomplete_schedule_cannot_win(reference):
    write(reference.folder(ONE) / "metrics.jsonl",
          [dict(step=i, evalLoss=v) for i, v in ((0, 2), (4, 1), (6, 1.1), (10, 1.3))])
    selected = proposal(".", ONE, "quality", "auto", None, [])["candidates"][0]
    assert selected["setting"] == "maxSteps" and selected["after"] == 4
    candidate(reference, maxSteps=24)
    assert assess(".", ONE, TWO, "quality", "batch")["status"] == "inconclusive"


def test_after_oom_only_offer_a_smaller_batch_or_stop(reference):
    tried = [dict(changed=dict(learningRate=.0001), result=dict(status="failed", code="out_of_memory"))]
    plan = proposal(".", ONE, "quality", "auto", None, tried)
    assert plan["candidates"]
    assert all(row["setting"] == "batch" and row["after"] < 4 for row in plan["candidates"])
    limited = proposal(".", ONE, "quality", "learningRate", [.0004], tried)
    assert not limited["candidates"] and "out of memory" in limited["diagnosis"]
