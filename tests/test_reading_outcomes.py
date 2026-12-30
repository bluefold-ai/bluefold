"""Recommendations use current, local measurements and never quote private project content."""

import json
import os

import pytest

from bluefold import (
    api,
    benchmark_metrics,
    benchmarks,
    reading_retry_loop,
    traces,
    workflow_runner,
)
from bluefold.engine import tasks
from bluefold.engine.project import Project
from bluefold.reading_outcomes import reading_outcome

from .conftest import write
from .test_benchmarks import REFERENCE, WRONG, relabel, start, suite
from .test_harness import calls
from .test_harness_workflow import configure
from .test_reading_experiments import clip
from .test_reading_retry_loop import _task
from .test_traces import ref
from .test_training_comparison import ONE, TWO, finish


def check(place, lane, key, status, value):
    result = reading_outcome(place, lane, key)
    assert result == reading_outcome(place, lane, key)
    assert set(result) == {"value", "status", "summary", "nextStep", "facts", "stamp"}
    assert result["status"] == status and result["value"] == value and len(result["stamp"]) == 64
    public = json.dumps(result).lower()
    assert all(term.lower() not in public for term in ("PRIVATE", key, str(place), "RF-018", "case-", "question 2"))
    return result


def test_only_linked_results(place):
    for lane in ("inference", "training", "agent", "other"):
        assert reading_outcome(place, lane, "missing") is None
    assert not (place / "eval").exists()


@pytest.mark.parametrize(("matches", "status"), [(tuple(range(7)), "improved"), ((0, 1, 2), "review"), ((0, 1), "review"), ((0, 2, 3), "regressed")])
def test_practice_only_even_when_loss_goes_down(place, new, matches, status, monkeypatch):
    new("--system", "PRIVATE instruction")
    p = Project(place)
    finish(p, ONE)
    excerpt = clip("PRIVATE number of steps")
    review = api.preview_reading_training(place, ONE, 5, excerpt)
    api.draft_reading_training(place, ONE, 5, excerpt, review["stamp"], True)
    assert reading_outcome(place, "training", ONE) is None
    assert reading_outcome(place, "training", TWO) is None
    finish(p, TWO, matches, step=5, loss=.812345)
    monkeypatch.setattr(Project, "test", lambda *args: pytest.fail("Must never open the test set"))
    result = check(place, "training", TWO, status, 5)
    assert result["facts"] == ["Steps 10 → 5", f"Practice passes 2/30 → {len(matches)}/30",
                               ("2 fixed · 1 regressed" if status == "regressed" else f"{len(matches)-2} fixed · No regressions"),
                               "Practice loss 1.3 → 0.8123"]
    if status == "regressed":
        assert "7 steps" in result["nextStep"]
    assert ("luck" in result["summary"]) == (matches == (0, 1, 2))  # one fix with nothing lost
    (p.folder(ONE) / "job.json").unlink()
    stale = check(place, "training", TWO, "inconclusive", 5)
    assert stale["stamp"] != result["stamp"] and not stale["facts"]


def test_capped_practice_answers_show_only_the_graded_subset(place, new):
    write(place / "practice.jsonl", [dict(prompt=f"PRIVATE practice {i}", response="yes") for i in range(40)])
    new()
    project = Project(place)
    finish(project, ONE, matches=(0, 1, 2))
    excerpt = clip("PRIVATE early stopping")
    review = api.preview_reading_training(place, ONE, 5, excerpt)
    api.draft_reading_training(place, ONE, 5, excerpt, review["stamp"], True)
    finish(project, TWO, matches=(), step=5, capped=(36, 37, 38, 39))
    result = check(place, "training", TWO, "inconclusive", 5)
    assert result["facts"] == ["Steps 10 → 5", "36/40 pairs graded · 4 capped · 0 unverified",
                               "Practice passes 3/36 → 0/36", "0 fixed · 3 regressed"]
    assert result["nextStep"] == "Raise the answer token limit equally on both sides and repeat."


@pytest.fixture
def benchmark(place, monkeypatch):
    # The approvals and project bindings are real. Install deterministic timing
    # and reply records in place of a worker, with no network access.
    monkeypatch.setattr(tasks, "begin", lambda *a, **kw: None)
    suite(place, count=30)
    server = api.add_model_server("PRIVATE endpoint", "http://127.0.0.1:12345/v1", "PRIVATE-model")
    side = dict(target=dict(server=server["id"]), maxTokens=32)
    key = start(place, dict(version="suite", before=side, after=side, repeats=2))
    with traces.store(place, writing=True) as db:
        base = benchmarks.get(db, key)
        benchmarks.update(db, dict(base, state="done", done=base["total"]))
    assert reading_outcome(place, "inference", key) is None
    args = dict(project=place, baseline=key, concurrency=2, excerpt=clip("PRIVATE method."))
    plan = api.preview_reading_inference(**args)
    draft = api.save_reading_inference(**args, stamp=plan["stamp"], approved=True)["id"]
    review = api.review_reading_inference(place, draft)
    key = api.run_benchmark(place, review["config"], review["preview"]["stamp"], True, draft)["id"]
    assert reading_outcome(place, "inference", key) is None
    return key


def measure(place, key, baseline=30, candidate=30, latency=15, *, follow_up=False, wrong=WRONG):
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, key)
        rows = []
        for side, passed, ms in (("before", baseline, 20), ("after", candidate, latency)):
            for item in range(30):
                for attempt in range(2):
                    answer = dict(response=REFERENCE if item < passed else wrong,
                                  status="passed" if item < passed else "failed", elapsedMs=ms)
                    rows.append(dict(answer, case=item, attempt=attempt, side=side))
                    db.execute("INSERT OR REPLACE INTO benchmark_answers VALUES (?,?,?,?,?)",
                               (key, item, attempt + (2 if follow_up else 0), side, json.dumps(answer)))
        report = benchmark_metrics.summarize(rows, 30, 2, 1.2, .9)
        if follow_up:
            record["readingLoop"] = dict(settings=dict(rounds=2, levels=[2, 3]),
                                         rounds=[dict(level=2, summary=record["summary"]),
                                                 dict(level=3, summary=report, reason="PRIVATE reason")],
                                         stop="PRIVATE forged stop")
            record["total"] *= 2
            report = record["summary"]
        benchmarks.update(db, dict(record, summary=report, state="done", done=record["total"], reason="PRIVATE error"))


def test_inference_flags_wordy_answers_but_never_exposes_their_content(place, benchmark):
    measure(place, benchmark, baseline=0, candidate=0)
    first = check(place, "inference", benchmark, "review", 2)
    measure(place, benchmark, baseline=0, candidate=0, wrong="PRIVATE multi word reply")
    result = check(place, "inference", benchmark, "review", 2)
    assert "one-word reference format" in result["summary"]
    assert "60 → 60" in result["facts"][-2]
    assert result["stamp"] != first["stamp"]


def test_inference_tradeoffs_quality_and_stale_workload(place, benchmark):
    key = benchmark
    measure(place, key)
    result = check(place, "inference", key, "improved", 2)
    assert result["facts"] == ["Concurrency 1 → 2 · 30 cases × 2 attempts", "Throughput 50 → 66.67 requests/s", "P95 latency 20 → 15 ms",
                               "Passed 60/60 → 60/60 · Target 90%", "0 fixed · No regressions"]
    measure(place, key, latency=25)
    tradeoff = check(place, "inference", key, "review", 2)
    assert "higher P95" in tradeoff["summary"] and tradeoff["stamp"] != result["stamp"]
    measure(place, key, 25, 25)
    missed = check(place, "inference", key, "review", 2)
    assert "quality target" in missed["summary"] and "No regressions" in missed["facts"][-1]
    measure(place, key, candidate=29)
    regressed = check(place, "inference", key, "regressed", 2)
    assert "2 regressed" in regressed["facts"][-1]
    relabel(place)
    assert not check(place, "inference", key, "inconclusive", 2)["facts"]


def test_loop_rechecks_follow_up_on_its_own_attempts_and_rebuilds_stop_reason(place, benchmark):
    measure(place, benchmark)
    measure(place, benchmark, candidate=29, follow_up=True)
    result = check(place, "inference", benchmark, "review", 2)
    assert result["facts"][0] == "First round · Concurrency 1 → 2 · 30 cases × 2 attempts"
    assert result["facts"][3].startswith("Passed 60/60 → 60/60")
    assert result["facts"][-2].startswith("Round 2 · Concurrency 3 · Passed 60 → 58 of 60")
    assert "A baseline pass regressed" in result["facts"][-1]
    assert "Concurrency 3 lost a previous pass" in result["summary"]
    with traces.store(place, writing=True) as db:
        db.execute("DELETE FROM benchmark_answers WHERE benchmark=? AND attempt=3", (benchmark,))
    assert not check(place, "inference", benchmark, "inconclusive", 2)["facts"]


def test_do_not_trust_a_summary_without_matching_replies(place, benchmark):
    measure(place, benchmark)
    with traces.store(place, writing=True) as db:
        db.execute("""UPDATE benchmark_answers SET answer=json_set(answer,'$.response','PRIVATE rewritten')
                      WHERE benchmark=? AND item=0 AND side='after'""", (benchmark,))
    assert not check(place, "inference", benchmark, "inconclusive", 2)["facts"]


@pytest.mark.skipif(os.name == "nt", reason="Local workflows require WSL 2")
@pytest.mark.parametrize("adaptive", [False, True])
def test_only_the_applied_retry_patch_and_current_suite_count(place, adaptive):
    for i in range(2):
        row = api.import_trace(place, calls(True, True), f"PRIVATE_{i}", "base")
        api.label_trace(place, **ref(row), prompt=f"PRIVATE_{i} Lookup result: yes.", expected="yes",
                        actual="no" if i else "yes", use="regression")
    source, = api.reading_retry_options(place)
    args = dict(project=place, **ref(source), excerpt=clip("PRIVATE retry."), value=1)
    saved = api.save_reading_retry(**args, stamp=api.preview_reading_retry(**args)["stamp"])
    key = saved["id"]
    assert reading_outcome(place, "agent", key) is None
    assert api.reading_method_history(place, args["excerpt"])[0]["detail"].endswith("Planned")
    configure(place / "home/workflows.json", True)
    run = dict(project=place, **ref(saved), workflow="test", version="PRIVATE trial")
    if adaptive:
        run["budget"] = dict(limits=[0, 1], rounds=2, seconds=30)
        preview = api.preview_reading_retry_loop(**run)
        task = api.run_reading_retry_loop(**run, stamp=preview["stamp"], approved=True)
    else:
        task = api.run_workflow(**run, stamp=api.workflow_preview(**run)["stamp"], approved=True)
    assert api.task(task["id"], wait=15)["state"] == "done"
    result = check(place, "agent", key, "improved", 1)
    assert api.reading_method_history(place, args["excerpt"])[0]["detail"].endswith("Review results")
    label = "First round · Retry limit 1" if adaptive else "Retry limit 1"
    assert result["facts"][:2] == [label, "Passed 1/2 → 2/2 · Target 2/2"]
    assert result["facts"][2].startswith("1 fixed · No regressions")
    if adaptive:
        assert result["facts"][3] == "Round 2 · Retry limit 0 · 2/2 passed"
        assert result["facts"][-1] == "Stopped · No lower approved limit remains."
    candidate = next(t for t in api.traces(place) if t["version"] == run["version"] and t["name"] == saved["name"])
    if not adaptive:
        card = api.agent_scorecard(place, "base", run["version"], plan_id=key)
        api.record_iteration(place, **ref(saved), candidate_id=candidate["id"], candidate_revision=candidate["revision"],
                             decision="keep", note="PRIVATE notes", stamp=card["stamp"])
        assert check(place, "agent", key, "improved", 1)["stamp"] != result["stamp"]
    api.remove_trace(place, **ref(candidate))
    if adaptive:
        assert not check(place, "agent", key, "inconclusive", 1)["facts"]
    else:
        assert reading_outcome(place, "agent", key) is None


@pytest.mark.skipif(os.name == "nt", reason="Local workflows require WSL 2")
@pytest.mark.parametrize("later", [False, True])
def test_stop_on_regression_distinguishes_partial_exploration(place, monkeypatch, later):
    api.example_traces(place)
    case, = api.reading_retry_options(place)
    args = dict(project=place, **ref(case), excerpt=clip("PRIVATE retry."), value=1)
    saved = api.save_reading_retry(**args, stamp=api.preview_reading_retry(**args)["stamp"])
    configure(place / "home/workflows.json", True)
    run = dict(project=place, **ref(saved), workflow="test", version="PRIVATE trial",
               budget=dict(limits=[0, 1], rounds=2, seconds=30))

    def fail(command, payload, folder, check):
        request = json.loads(payload)
        answer = request["task"].partition("Lookup result: ")[2].partition(".")[0]
        if answer == "unavailable":
            answer = "unknown"
        if not later or request["patch"]["value"] == 0 and "RF-016" in request["task"]:
            answer = "PRIVATE mistake"
        return json.dumps(dict(response=answer, appliedPatch=request["patch"])).encode(), 1

    monkeypatch.setattr(workflow_runner, "_execute", fail)
    reading_retry_loop.work(_task(), **run, stamp=api.preview_reading_retry_loop(**run)["stamp"])
    result = check(place, "agent", saved["id"], "review" if later else "regressed", 1)
    if later:
        assert result["facts"][1] == "Passed 6/8 → 8/8 · Target 7/8"
        assert result["facts"][3] == "Round 2 · Retry limit 0 · 5/6 passed · 6/8 checked"
        assert result["facts"][4] == "Stopped · A previously passing case regressed."
        assert "Avoid limit 0" in result["nextStep"]
    else:
        assert result["facts"] == ["Retry limit 1"]
