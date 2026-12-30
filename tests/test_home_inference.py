"""Ask Yoomi can inspect one local benchmark without disclosing the workload."""

import json

import pytest

from bluefold import agents, api, benchmark_transport, benchmarks, platforms, traces
from bluefold.engine import Problem, tasks
from bluefold.home_inference import inference_report


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Inspecting a benchmark cannot make requests or start jobs")

    monkeypatch.setattr(platforms, "WINDOWS", False)
    monkeypatch.setattr(agents, "ask", unexpected)
    monkeypatch.setattr(benchmark_transport, "open_target", unexpected)
    monkeypatch.setattr(tasks, "begin", unexpected)


def saved(project, monkeypatch, sweep):
    """Persist the built-in measurements under private labels in the real project store."""
    api.open_project(project)
    sample = api.benchmark_example()["optimization"]
    api.import_agent_run(project, "PRIVATE_suite", [
        dict(id=f"PRIVATE_{i}", prompt=f"PRIVATE_prompt_{i}", expected="PRIVATE_label", response="PRIVATE_prior")
        for i in range(8)
    ])
    side = dict(target={}, servingNote="PRIVATE_note")
    config = dict(version="PRIVATE_suite", before=side, after=side)
    if sweep:
        config["optimization"] = sample["settings"]
    with monkeypatch.context() as patch:
        patch.setattr(benchmark_transport, "describe", lambda _: dict(model="PRIVATE_model", host="PRIVATE_host"))
        patch.setattr(tasks, "begin", lambda *args, **kwargs: None)
        key = api.run_benchmark(project, config, api.benchmark_preview(project, config)["stamp"], approved=True)["id"]
    with pytest.raises(Problem, match="completed"):
        inference_report(key, project)
    with traces.store(project, writing=True) as db:
        record = benchmarks.get(db, key)
        record.update(state="done", done=record["total"])
        sample["levels"][0]["summary"]["before"].update(p95TpotMs="PRIVATE_metric", gpu={"name": "PRIVATE_gpu"})
        if sweep:
            record["optimization"] = sample
            for slot, level in enumerate(sample["settings"]["levels"]):
                for i in range(8):
                    pair = api.benchmark_example(level=level, case=i)
                    for name in ("before", "after"):
                        answer = dict(pair[name], response="PRIVATE_reply")
                        db.execute("INSERT INTO benchmark_answers VALUES(?,?,?,?,?)", (key, i, slot, name, json.dumps(answer)))
        else:
            record["summary"] = sample["levels"][0]["summary"]
            record["summary"]["nextStep"] = "PRIVATE_instruction"
        benchmarks.update(db, record)
    return key


def test_example_uses_actual_offline_sweep_without_project(monkeypatch):
    monkeypatch.setattr(traces, "store", lambda *args: pytest.fail("Example accessed a project"))
    facts = inference_report("example")
    assert facts["simulated"] and facts["limits"]["maxP95Ms"] == 250
    assert facts["cases"] == 8 and facts["repeats"] == 1 and facts["goal"] == "throughput"
    assert facts["suggestedLoad"] == 3 and len(facts["insights"]) == 3
    rows = facts["rows"]
    assert len(rows) == 6 and rows[2]["recommended"] and rows[2]["concurrency"] == 2
    assert rows[4]["endpoint"] == "baseline" and rows[4]["latePasses"] == 2
    assert rows[5]["endpoint"] == "candidate" and rows[5]["lost"] == 1
    assert rows[4]["goodputPerSecond"] == pytest.approx(11.86, abs=.01)
    assert not any(text in json.dumps(facts) for text in ["RF-001", "refund", "settled", "Receipt", "BF16", "INT4"])


@pytest.mark.parametrize("sweep", [False, True])
def test_saved_report_is_read_only_and_omits_identifiers(place, monkeypatch, sweep):
    key = saved(place, monkeypatch, sweep)
    db = place / "eval" / "traces.sqlite3"
    original = db.read_bytes()
    facts = inference_report(key, str(place))
    assert db.read_bytes() == original
    assert not facts["simulated"] and facts["cases"] == 8
    assert facts["rows"][0]["p95TpotMs"] is None
    assert facts["rows"][1]["lost"] == 1
    assert len(facts["rows"]) == (6 if sweep else 2)
    assert not any(text in json.dumps(facts, allow_nan=False) for text in [str(place), key, "PRIVATE"])
    if sweep:
        assert facts["rows"][4]["latePasses"] == 2 and facts["suggestedLoad"] == 3
        # Goodput must be recomputed from saved timings rather than trusted from the aggregate.
        with traces.store(place, writing=True) as conn:
            conn.execute("DELETE FROM benchmark_answers WHERE benchmark=? AND side='before' AND attempt=2", (key,))
        assert inference_report(key, place)["rows"][4]["goodputPerSecond"] is None
    else:
        assert facts["goal"] is None and not any(row["recommended"] for row in facts["rows"])
    row = api.traces(place)[0]
    api.label_trace(place, row["id"], row["revision"], "PRIVATE_edited", "changed", "different", "regression")
    with pytest.raises(Problem, match="unchanged"):
        inference_report(key, place)


def test_rejects_unknown_project_and_invalid_id(place, monkeypatch):
    key = saved(place, monkeypatch, False)
    for run in ("../elsewhere", "", False, None, [], "benchmark-" + "f" * 32):
        with pytest.raises(Problem):
            inference_report(run, place)
    api.forget_project(place)
    with pytest.raises(Problem, match="Open the project"):
        inference_report(key, place)
    with pytest.raises(Problem, match="Open the project"):
        inference_report(key)


@pytest.mark.parametrize("tampered", [True, -1, 9, "PRIVATE", None])
def test_rejects_invalid_aggregate_counts(place, monkeypatch, tampered):
    key = saved(place, monkeypatch, False)
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, key)
        record["summary"]["before"]["passed"] = tampered
        benchmarks.update(db, record)
    with pytest.raises(Problem, match="valid measurements"):
        inference_report(key, place)


def test_recalculate_and_refine_example_without_accessing_projects(monkeypatch):
    monkeypatch.setattr(traces, "store", lambda *args: pytest.fail("Example accessed a project"))
    latency = inference_report("example", goal="latency")
    assert latency["goal"] == "latency" and latency["rows"][0]["recommended"]
    goodput = inference_report("example", goal="goodput", refine=True)
    assert len(goodput["rows"]) == 8 and goodput["suggestedLoad"] is None
    best = [r for r in goodput["rows"] if r["recommended"]]
    assert len(best) == 1 and best[0]["concurrency"] == 3 and best[0]["endpoint"] == "baseline"
    assert best[0]["goodputPerSecond"] == pytest.approx(14.29, abs=.01)
    for args in (dict(goal="PRIVATE"), dict(goal=[]), dict(goal=""), dict(refine=1)):
        with pytest.raises(Problem):
            inference_report("example", **args)


def test_rerank_saved_sweep_without_writing_or_simulating_new_levels(place, monkeypatch):
    key = saved(place, monkeypatch, True)
    facts = inference_report(key, place, goal="latency")
    assert not facts["simulated"] and facts["goal"] == "latency"
    assert len(facts["rows"]) == 6 and facts["rows"][0]["recommended"]
    assert inference_report(key, place)["goal"] == "throughput"
    with pytest.raises(Problem, match="only in the example"):
        inference_report(key, place, refine=True)
    with pytest.raises(Problem, match="prices"):
        inference_report(key, place, goal="cost")


def test_single_benchmark_cannot_be_reranked(place, monkeypatch):
    key = saved(place, monkeypatch, False)
    with pytest.raises(Problem, match="optimization"):
        inference_report(key, place, goal="goodput")


def test_reading_loop_keeps_each_candidate_paired_with_the_repeated_original_load(place, monkeypatch):
    key = saved(place, monkeypatch, False)
    # Original concurrency 4, first proposal 2, second proposal 3.
    points = api.benchmark_example(refine=True)["optimization"]["levels"]
    rounds = points[1:3]
    for point in rounds:
        point["summary"]["before"] = points[3]["summary"]["before"]
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, key)
        record["config"]["concurrency"] = 2
        record.update(readingMethod=dict(original=4, concurrency=2, excerpt="PRIVATE_text"),
                      summary=rounds[0]["summary"], readingLoop=dict(rounds=rounds, stop="PRIVATE_stop"))
        benchmarks.update(db, record)
    facts = inference_report(key, place)
    assert [row["concurrency"] for row in facts["rows"]] == [4, 2, 4, 3]
    assert [row["p95Ms"] for row in facts["rows"]] == [255, 107, 255, 123]
    assert [row["lost"] for row in facts["rows"]] == [0, 1, 0, 1]
    assert facts["goal"] is None and "PRIVATE" not in json.dumps(facts)
    partial = dict(rounds[1]["summary"], after={"count": 2})
    for invalid in ([], rounds * 4, [rounds[0], dict(level=3, summary=None)], [rounds[0], dict(level=3, summary=partial)]):
        with traces.store(place, writing=True) as db:
            benchmarks.update(db, dict(record, readingLoop=dict(rounds=invalid)))
        with pytest.raises(Problem, match="full benchmark"):
            inference_report(key, place)
