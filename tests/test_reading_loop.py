"""Automatic comparisons still require approval for the full prompt snapshot and budget."""

import json
import time

import pytest

from bluefold import api, reading_inference, reading_loop
from bluefold.engine import Problem
from bluefold.reading_loop import preview_reading_loop as preview
from bluefold.reading_loop import run_reading_loop as run

from .test_benchmarks import Chat, finished, relabel, start, suite
from .test_benchmarks import config as config
from .test_benchmarks import server as server
from .test_reading_experiments import clip

BUDGET = dict(rounds=2, limit=4, seconds=120)


@pytest.fixture
def draft(place, server, config):
    suite(place)
    config.update(version="suite", concurrency=1)
    for i in range(4):
        server.overrides["baseline", f"PRIVATE_{i}"] = True
    key = start(place, config)
    finished(place, key, "done")
    server.calls.clear()
    excerpt = clip()
    plan = reading_inference.preview_reading_inference(place, key, 2, excerpt)
    return reading_inference.save_reading_inference(place, key, 2, excerpt, plan["stamp"], True)["id"]


def test_no_run_until_exact_approval_and_same_workload(place, server, draft):
    plan = preview(place, draft, BUDGET)
    assert plan["settings"]["maxRequests"] == 16 and plan["settings"]["maxOutputTokens"] == 512
    assert plan["settings"]["outputCostUsd"] == 512 * 2 / 1_000_000
    assert "PRIVATE_" not in json.dumps(plan)
    for bad in (dict(rounds=0), dict(rounds=4), dict(rounds=True), dict(limit=5), dict(seconds=30),
                dict(seconds=3601), dict(levels=[2, 8])):
        with pytest.raises(Problem):
            preview(place, draft, BUDGET | bad)
    with pytest.raises(Problem):
        run(place, draft, BUDGET, plan["stamp"])
    for changed in (dict(seconds=60), dict(limit=3), dict(rounds=3)):
        with pytest.raises(Problem):
            run(place, draft, BUDGET | changed, plan["stamp"], True)
    review = reading_inference.review_reading_inference(place, draft)
    with pytest.raises(Problem):
        run(place, draft, BUDGET, review["preview"]["stamp"], True)
    with pytest.raises(Problem):
        api.run_benchmark(place, review["config"], plan["stamp"], True, draft)
    relabel(place)
    with pytest.raises(Problem):
        run(place, draft, BUDGET, plan["stamp"], True)
    assert not server.calls


def test_real_worker_adjusts_load_and_keeps_each_round(place, server, draft, monkeypatch):
    original = Chat.do_POST

    def delayed(self):
        time.sleep(.04)
        original(self)

    monkeypatch.setattr(Chat, "do_POST", delayed)
    plan = preview(place, draft, BUDGET)
    result = run(place, draft, BUDGET, plan["stamp"], True)
    assert run(place, draft, BUDGET, plan["stamp"], True) == result
    record = finished(place, result["id"], "done")
    loop = record["readingLoop"]
    assert loop["settings"] == plan["settings"] and loop["stop"]
    assert [r["level"] for r in loop["rounds"]] == [2, 3]
    assert loop["rounds"][0]["summary"] == record["summary"]
    assert loop["best"] in (2, 3)
    assert loop["usage"]["outputTokens"] == 32
    assert loop["usage"]["tokenCostUsd"] == pytest.approx(16 * 14 / 1_000_000)
    assert record["total"] == record["done"] == len(server.calls) == 16
    assert "PUBLIC_METHOD" not in json.dumps(server.calls)
    for level in (2, 3):
        pair = api.benchmark_case(place, record["id"], 0, 0, level)
        assert pair["before"]["status"] == pair["after"]["status"] == "passed"
    with pytest.raises(Problem):
        api.benchmark_case(place, record["id"], 0, 0, 4)
    entry = next(r for r in api.project_experiments(place) if r["id"] == record["id"])
    assert "2 rounds" in entry["detail"] and "PUBLIC_METHOD" not in json.dumps(entry)


def test_regression_stops_before_next_round(place, server, draft, monkeypatch):
    original = Chat.do_POST

    def regressing(self):
        if server.calls:
            server.overrides["baseline", "PRIVATE_0"] = False
        original(self)

    monkeypatch.setattr(Chat, "do_POST", regressing)
    key = run(place, draft, BUDGET, preview(place, draft, BUDGET)["stamp"], True)["id"]
    record = finished(place, key, "done")
    loop = record["readingLoop"]
    assert len(server.calls) == 8 and loop["best"] is None
    assert "regressed" in loop["stop"] and record["summary"]["regressed"] == 1


def test_cancellation_stops_follow_up_batches(place, server, draft):
    server.started.clear()
    server.gate.clear()
    key = run(place, draft, BUDGET, preview(place, draft, BUDGET)["stamp"], True)["id"]
    try:
        assert server.started.wait(10)
        api.cancel_benchmark(place, key)
    finally:
        server.gate.set()
    record = finished(place, key, "cancelled")
    assert len(server.calls) == 1 and record["readingLoop"]["best"] is None


def test_dispatch_reserves_timeout_requests_and_output_tokens():
    row = dict(done=6, config=dict(timeout=30, before=dict(maxTokens=12)),
               readingLoop=dict(settings=dict(maxRequests=8, maxOutputTokens=96)))
    deadline = time.monotonic() + 60
    reading_loop.reserve(row, deadline, 2)
    with pytest.raises(reading_loop.BudgetReached):
        reading_loop.reserve(row, time.monotonic() + 29, 1)
    with pytest.raises(reading_loop.BudgetReached):
        reading_loop.reserve(row, deadline, 3)
    row["readingLoop"]["settings"]["maxOutputTokens"] -= 1
    with pytest.raises(reading_loop.BudgetReached):
        reading_loop.reserve(row, deadline, 2)


def test_unpriced_plan_counts_warmups_and_stops_on_overrun(place, server, config):
    suite(place)
    config.update(version="suite", concurrency=1, warmup=1)
    config["before"].update(inputPrice=None, outputPrice=None, maxTokens=1)
    baseline = start(place, config)
    finished(place, baseline, "done")
    server.calls.clear()
    excerpt = clip()
    proposal = reading_inference.preview_reading_inference(place, baseline, 2, excerpt)
    draft = reading_inference.save_reading_inference(place, baseline, 2, excerpt, proposal["stamp"], True)["id"]
    plan = preview(place, draft, BUDGET)
    settings = plan["settings"]
    assert settings["maxOutputTokens"] == settings["maxRequests"] == 20
    assert settings["outputCostUsd"] is settings["activeCostUsd"] is None
    key = run(place, draft, BUDGET, plan["stamp"], True)["id"]
    record = finished(place, key, "failed")
    assert len(server.calls) == 1 and record["done"] == 1
    assert "exceeded" in record["reason"]
    assert record["readingLoop"]["usage"] == dict(tokenCostUsd=None, outputTokens=2)


def test_probe_narrows_the_interval_without_losing_a_fixed_case():
    options = dict(goal="throughput", minPassRate=50)
    loop = dict(settings=dict(levels=[2, 3, 4, 5]), rounds=[], best=None)

    def measure(level, rate, fixes):
        pairs = [dict(before=1, after=1), dict(before=0, after=fixes)]
        candidate = dict(requestsPerSecond=rate, passed=1 + fixes, failed=1 - fixes)
        summary = dict(before=dict(requestsPerSecond=5), after=candidate, expected=2, paired=2,
                       unstable=0, regressed=0, cases=pairs)
        loop["rounds"].append(dict(level=level, summary=summary))
        return reading_loop._next(loop, 1, options)

    assert measure(5, 4, 0) == (3, None)
    assert measure(3, 6, 1) == (4, None)
    assert loop["best"] == 3
    level, reason = measure(4, 7, 0)
    assert level is None and "regressed" in reason and loop["best"] == 3


def test_worker_rechecks_workload_between_batches(place, server, draft):
    server.started.clear()
    server.gate.clear()
    key = run(place, draft, BUDGET, preview(place, draft, BUDGET)["stamp"], True)["id"]
    try:
        assert server.started.wait(10)
        relabel(place)
    finally:
        server.gate.set()
    record = finished(place, key, "failed")
    assert len(server.calls) == 1 and record["stale"] and "workload changed" in record["reason"]


def test_worker_rejects_unapproved_direction_or_extra_state(place, draft):
    review = reading_inference.review_reading_inference(place, draft)
    settings = preview(place, draft, BUDGET)["settings"]
    loop = dict(settings=settings, rounds=[], best=None, stop=None)
    record = dict(readingMethod=review["readingMethod"], config=review["config"], done=0, readingLoop=loop)
    assert reading_loop.deadline(record, review["preview"], 123) == 243
    with pytest.raises(Problem):
        reading_loop.deadline(dict(record, readingLoop=dict(loop, boundary=4)), review["preview"], 123)
    with pytest.raises(Problem):
        reading_loop.deadline(dict(record, readingMethod=dict(record["readingMethod"], concurrency=3)), review["preview"], 123)
    with pytest.raises(Problem):
        reading_loop.deadline(record, dict(review["preview"], requests=251), 123)
