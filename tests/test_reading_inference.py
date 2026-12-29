"""Concurrency proposals use project measurements and require separate approval to send."""

import json

import pytest

from bluefold import api, benchmark_runner, papers, reading_inference, traces
from bluefold.engine import Problem
from bluefold.reading_inference import (
    preview_reading_inference,
    reading_inference_options,
    review_reading_inference,
    save_reading_inference,
)

from .test_benchmarks import KEY_ENV, finished, relabel, start, suite
from .test_benchmarks import config as config
from .test_benchmarks import server as server
from .test_reading_experiments import clip


@pytest.fixture
def baseline(place, server, config):
    suite(place)
    config.update(version="suite", concurrency=2, warmup=1, timeout=16)
    key = start(place, config)
    finished(place, key, "done")
    server.calls.clear()
    return key


@pytest.fixture
def proposal(place, baseline):
    args = dict(baseline=baseline, concurrency=4, excerpt=clip("PUBLIC_METHOD uses concurrency 4."))
    plan = preview_reading_inference(place, **args)
    assert plan["requests"] == 10 and plan["outputLimit"] == 32
    assert plan["optimization"]["levels"] == [2, 4]
    assert "PRIVATE_" not in json.dumps(plan)
    return dict(**args, stamp=plan["stamp"])


def test_checked_draft_and_result_do_not_send_the_passage(place, server, proposal):
    excerpt = proposal["excerpt"]
    option, = reading_inference_options(place)
    assert option["id"] == proposal["baseline"] and option["levels"] == [1, 3, 4]
    assert "PRIVATE_" not in json.dumps(option)
    assert reading_inference.history(place, excerpt) == []
    with pytest.raises(Problem):
        save_reading_inference(place, **proposal)
    key = save_reading_inference(place, **proposal, approved=True)["id"]
    assert key == save_reading_inference(place, **proposal, approved=True)["id"]
    row, = reading_inference.history(place, excerpt)
    assert row["route"] == ["benchmark", key]
    assert reading_inference.history(place, dict(excerpt, offset=1)) == []
    items = api.project_experiments(place)
    assert items[0]["status"] == "planned" and items[0]["ref"]["benchmarkId"] == key
    assert "PUBLIC_METHOD" not in json.dumps(items)
    papers._recent.clear()
    review = review_reading_inference(place, key)
    settings, preview = review["config"], review["preview"]
    assert settings["before"] == settings["after"]
    assert settings["before"]["temperature"] == .2 and settings["before"]["inputPrice"] == 1
    assert settings["timeout"] == 16 and settings["warmup"] == 1
    assert preview["before"]["model"] == preview["after"]["model"] == "baseline"
    assert review["readingMethod"]["excerpt"] == dict(excerpt, context="")
    assert "PRIVATE_CONTEXT" not in json.dumps(review)
    assert server.calls == []
    with pytest.raises(Problem):
        api.run_benchmark(place, settings, preview["stamp"], reading_draft=key)
    with pytest.raises(Problem):
        api.run_benchmark(place, settings, preview["stamp"], approved=True)
    with pytest.raises(Problem):
        api.run_benchmark(place, dict(settings, timeout=20), preview["stamp"], approved=True, reading_draft=key)
    assert server.calls == []
    second = review_reading_inference(place, key)
    run = api.run_benchmark(place, settings, preview["stamp"], approved=True, reading_draft=key)["id"]
    assert api.run_benchmark(place, settings, second["preview"]["stamp"], approved=True, reading_draft=key)["id"] == run
    result = finished(place, run, "done")
    assert result["readingMethod"] == review["readingMethod"]
    assert result["summary"]["paired"] == 4 and result["done"] == result["total"] == 10
    pair = api.benchmark_case(place, run, 0, 0)
    assert pair["before"] and pair["after"]
    with pytest.raises(Problem):
        api.benchmark_case(place, run, 0, 0, level=2)
    assert len(server.calls) == 10 and "PUBLIC_METHOD" not in json.dumps(server.calls)
    assert all(body["model"] == "baseline" for _, _, body in server.calls)
    assert reading_inference.history(place, excerpt)[0]["route"] == ["benchmark", run]
    assert review_reading_inference(place, key) == dict(result=run)
    items = api.project_experiments(place)
    assert len(items) == 2 and "PUBLIC_METHOD" not in json.dumps(items)
    api.remove_benchmark(place, run)
    assert reading_inference.history(place, excerpt) == []


def test_preflight_rejects_forged_or_stale_drafts(place, proposal, server, monkeypatch):
    for value in (0, True, 2, 4.0, 5, 9):
        with pytest.raises(Problem):
            preview_reading_inference(place, proposal["baseline"], value, proposal["excerpt"])
    for changes in (dict(concurrency=3), dict(stamp="old"), dict(excerpt=dict(proposal["excerpt"], quote="forged"))):
        with pytest.raises(Problem):
            save_reading_inference(place, **(proposal | changes), approved=True)
    with traces.store(place) as db:
        assert not reading_inference._exists(db)
    key = save_reading_inference(place, **proposal, approved=True)["id"]
    review = review_reading_inference(place, key)
    with monkeypatch.context() as patch:
        patch.delenv(KEY_ENV)
        assert reading_inference_options(place) == []
        with pytest.raises(Problem):
            review_reading_inference(place, key)
    relabel(place)
    assert reading_inference_options(place) == []
    assert api.project_experiments(place)[0]["status"] == "stale"
    with pytest.raises(Problem):
        save_reading_inference(place, **proposal, approved=True)
    with pytest.raises(Problem):
        review_reading_inference(place, key)
    with pytest.raises(Problem):
        api.run_benchmark(place, review["config"], review["preview"]["stamp"], approved=True, reading_draft=key)
    assert server.calls == []


def test_missing_baseline_or_project_cannot_run(place, server, proposal):
    key = save_reading_inference(place, **proposal, approved=True)["id"]
    review = review_reading_inference(place, key)
    other = place / "other"
    other.mkdir()
    assert reading_inference_options(other) == []
    assert reading_inference.history(other, proposal["excerpt"]) == []
    with pytest.raises(Problem):
        review_reading_inference(other, key)
    api.remove_benchmark(place, proposal["baseline"])
    assert api.reading_method_history(place, proposal["excerpt"]) == []
    with pytest.raises(Problem, match="baseline was removed"):
        review_reading_inference(place, key)
    with pytest.raises(Problem):
        api.run_benchmark(place, review["config"], review["preview"]["stamp"], approved=True, reading_draft=key)
    assert server.calls == []


def test_existing_sweep_keeps_limits_prices_and_can_probe_a_lower_load(place, server, config):
    suite(place)
    config["before"].update(quantization="fp16", servingNote="2 replicas")
    config.update(version="suite", concurrency=2, repeats=2, optimization=dict(
        levels=[2, 4], goal="cost", minPassRate=75, maxP95Ms=800, minRequestsPerSecond=1))
    key = start(place, config)
    source = finished(place, key, "done")["config"]
    server.calls.clear()
    excerpt = clip()
    plan = preview_reading_inference(place, key, 1, excerpt)
    assert plan["optimization"] == dict(source["optimization"], levels=[1, 2])
    draft = save_reading_inference(place, key, 1, excerpt, plan["stamp"], approved=True)["id"]
    review = review_reading_inference(place, draft)
    assert review["config"] == dict(source, concurrency=1, optimization=plan["optimization"], after=source["before"])
    assert review["readingMethod"]["original"] == 2 and review["readingMethod"]["concurrency"] == 1
    assert server.calls == []
    job = api.run_benchmark(place, review["config"], review["preview"]["stamp"], approved=True, reading_draft=draft)
    result = finished(place, job["id"], "done")
    assert result["summary"]["paired"] == 8 and result["done"] == 16
    assert reading_inference_options(place)[0]["original"] == 2


@pytest.mark.parametrize("before,after", [(1, 4), (3, 1), (4, 4), (2, 3)])
def test_every_case_runs_once_per_load_and_attempt(before, after):
    limits = dict(before=before, after=after)
    for attempt in range(2):
        waves = list(benchmark_runner._waves(7, limits, attempt))
        assert waves[0][0] == ("before" if not attempt else "after")
        for side, limit in limits.items():
            assert [(start, width) for key, start, width in waves if key == side] == [
                (start, limit) for start in range(0, 7, limit)]
