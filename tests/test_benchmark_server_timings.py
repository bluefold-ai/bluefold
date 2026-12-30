"""Server-reported measurements stay separate from client observations and grading."""

import json

import pytest

from bluefold import api, benchmark_transport, platforms
from bluefold.benchmark_metrics import summarize

from .test_benchmark_stream import DONE, KEY, chunk, event, request, server  # noqa: F401 - loopback fixture
from .test_benchmark_transport import completion
from .test_benchmarks import REFERENCE, finished, start, suite


def reply(metrics):
    return benchmark_transport._reply(json.dumps(dict(completion(), metrics=metrics)).encode(), KEY)


def test_non_streaming_metrics_are_independent_and_already_in_ms():
    metrics = dict(queue_time_ms=0, time_to_first_token_ms=12.75, time_to_first_content_token_ms=88, private=KEY)
    assert reply(metrics) == dict(response="response", capped=False, inputTokens=None, outputTokens=None,
                                  serverQueueMs=0, serverTtftMs=12.75)
    assert reply(dict(queue_time_ms=None, time_to_first_token_ms=0)) == dict(
        response="response", capped=False, inputTokens=None, outputTokens=None, serverTtftMs=0,
    )
    assert reply(dict(prefill_time_ms=3.75, decode_time_ms=0, private=KEY)) == dict(
        reply(None), prefillMs=3.75, decodeMs=0,
    )
    assert reply(dict(prefill_time=1, decode_time_seconds=2)) == reply(None)


def test_generation_and_cached_prompt_coverage():
    metrics = dict(generation_time_ms=17, mean_itl_ms=8.5, tokens_per_second=42)
    assert reply(metrics) == dict(reply(None), decodeMs=17, serverMeanItlMs=8.5, serverTokensPerSecond=42)
    assert reply(dict(metrics, decode_time_ms=0))["decodeMs"] == 0
    for cached in (0, 12, -1, 99, True, KEY, None):
        usage = dict(prompt_tokens=12, prompt_tokens_details=dict(cached_tokens=cached, private=KEY))
        record = benchmark_transport._reply(json.dumps(dict(completion(), usage=usage)).encode(), KEY)
        if cached in (0, 12):
            assert record["cachedTokens"] == cached
        else:
            assert "cachedTokens" not in record
        assert KEY not in json.dumps(record)


@pytest.mark.parametrize("bad", [None, KEY, [], {}, True, -1, float("nan"), float("inf"), 10**400])
def test_bad_metadata_never_invalidates_an_answer_or_appears_in_it(bad):
    assert reply(bad) == reply(None)
    assert reply(dict(queue_time_ms=0.125, time_to_first_token_ms=bad)) == dict(reply(None), serverQueueMs=0.125)
    assert reply(dict(queue_time_ms=bad, time_to_first_token_ms=0.5)) == dict(reply(None), serverTtftMs=0.5)
    assert reply(dict(prefill_time_ms=bad, decode_time_ms=2)) == dict(reply(None), decodeMs=2)
    assert reply(dict(prefill_time_ms=0, decode_time_ms=bad)) == dict(reply(None), prefillMs=0)


def test_only_final_usage_chunk_counts(server):  # noqa: F811
    first = event([dict(delta=dict(content="Good"))], metrics=dict(queue_time_ms=123, prefill_time_ms=20), usage={})
    usage = event([], usage=dict(completion_tokens=2), metrics=dict(time_to_first_token_ms=1.5, queue_time_ms=KEY))
    server.parts = [(0, first + chunk(" morning", "stop") + usage + DONE)]
    answer = request(server)
    assert answer["response"] == "Good morning" and answer["outputTokens"] == 2
    assert "serverQueueMs" not in answer and "prefillMs" not in answer and KEY not in json.dumps(answer)
    assert answer["serverTtftMs"] == 1.5
    server.parts = [(0, first + chunk(" morning", "stop") + DONE)]
    assert "serverQueueMs" not in request(server)


def test_percentiles_require_full_coverage_per_metric_and_ignore_network_errors():
    rows = [dict(side="before", case=i, attempt=0, status="passed", elapsedMs=2,
                 serverQueueMs=i, serverTtftMs=100 + i) for i in range(20)]

    def point():
        return summarize(rows, 20, 1, 1, 1, options=dict(maxTtftMs=150))["before"]

    full = point()
    assert full["serverQueueCount"] == full["serverTtftCount"] == 20
    assert full["p95ServerQueueMs"] == 18 and full["p95ServerTtftMs"] == 118
    assert full["p95TtftMs"] is full["goodputPerSecond"] is None
    rows[0]["serverTtftMs"] = False
    partial = point()
    assert partial["serverTtftCount"] == 19 and partial["p95ServerTtftMs"] is None
    assert partial["p95ServerQueueMs"] == 18
    rows[1]["status"] = "error"
    missing = point()
    assert missing["serverTtftCount"] == 18 and missing["serverQueueCount"] == 19
    assert missing["p95ServerQueueMs"] is missing["p95ServerTtftMs"] is None


@pytest.mark.skipif(platforms.WINDOWS, reason="The benchmark worker requires local training support.")
def test_worker_keeps_server_metrics_without_requesting_them(place, server):  # noqa: F811
    suite(place, count=2)
    side = dict(target=dict(server=server.target["server"]))
    config = dict(before=side, after=side, version="suite", optimization=dict(stream=True, levels=[1, 2]))
    metrics = dict(queue_time_ms=0, time_to_first_token_ms=17.25, prefill_time_ms=12.5, decode_time_ms=0, private=KEY)
    usage = event([], usage=dict(prompt_tokens=7, completion_tokens=1), metrics=metrics)
    server.parts = [(0, chunk(REFERENCE, "stop") + usage + DONE)]
    result = finished(place, start(place, config), "done")
    assert len(server.calls) == 8
    for _, body, _, _ in server.calls:
        assert set(body) == {"messages", "model", "max_tokens", "temperature", "stream", "stream_options"}
        assert body["stream_options"] == dict(include_usage=True)
    for level in result["optimization"]["levels"]:
        for name in ("before", "after"):
            point = level["summary"][name]
            assert point["serverQueueCount"] == point["serverTtftCount"] == point["passed"] == 2
            assert point["p95ServerQueueMs"] == 0 and point["p95ServerTtftMs"] == 17.25
    case = api.benchmark_case(place, result["id"], 0, 0, level=2)
    assert case["before"]["serverQueueMs"] == 0 and case["after"]["serverTtftMs"] == 17.25
    for name in ("before", "after"):
        assert case[name]["prefillMs"] == 12.5 and case[name]["decodeMs"] == 0
    assert KEY not in json.dumps([result, case])
