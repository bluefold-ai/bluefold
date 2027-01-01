"""Server metrics are interval observations. Never infer rates or settings from missing data."""

import json

import pytest

from bluefold.inference_engine import inspect_metrics, prometheus_samples


def test_prometheus_handles_escaped_labels_timestamps_exemplars_and_bad_rows():
    text = r'''
# HELP x any text
# TYPE x counter
DCGM_FI_DEV_GPU_UTIL{gpu="0", device="cuda \"A\", \\ GPU\n2"} 1.25e+1 147000
empty{} -0.25
a:b_c{a="}",b=","} +3. # {trace_id="PRIVATE"} 4.8
duplicate{x="a",x="b"} 10
bad{q="\a"} 1
cut{unterminated=" 1
bad_number 3.4.5
bad_value +Inf
bad_value NaN
bad_value 1e999
bad_trailer 3.4 plain
'''
    assert list(prometheus_samples(text)) == [
        ("DCGM_FI_DEV_GPU_UTIL", {"gpu": "0", "device": 'cuda "A", \\ GPU\n2'}, 12.5),
        ("empty", {}, -.25),
        ("a:b_c", {"a": "}", "b": ","}, 3),
    ]


def test_bounded_scrapes():
    with pytest.raises(ValueError):
        list(prometheus_samples("é" * (2 * 1024**2 + 1)))
    with pytest.raises(ValueError):
        inspect_metrics("#\n" * 40_001)
    assert list(prometheus_samples('a{k="' + "x" * 20_000 + '"} 1\nb 2')) == [("b", {}, 2)]


def vllm(i):
    base = f"""
vllm:num_requests_running{{model_name="tiny",engine="0"}} 3
vllm:num_requests_waiting{{model_name="tiny",engine="0"}} 0
vllm:kv_cache_usage_perc{{model_name="tiny",engine="0"}} 0.75
vllm:cache_config_info{{engine="0",enable_prefix_caching="True",block_size="16",cache_dtype="fp8",secret="PRIVATE"}} 1
vllm:prompt_tokens_total{{model_name="tiny",engine="0"}} {120 * i}
vllm:generation_tokens_total{{model_name="tiny",engine="0"}} {40 * i}
vllm:iteration_tokens_total_sum{{model_name="tiny",engine="0"}} {150 * i}
vllm:iteration_tokens_total_count{{model_name="tiny",engine="0"}} {6 * i}
vllm:request_success_total{{model_name="tiny",engine="0",finished_reason="stop"}} {16 * i}
vllm:request_success_total{{model_name="tiny",engine="0",finished_reason="length"}} {4 * i}
"""
    for prefix in ("time_to_first_token", "request_queue_time", "request_prefill_time", "request_decode_time",
                   "request_time_per_output_token", "inter_token_latency", "e2e_request_latency"):
        # The earlier scrape is intentionally dominated by fast requests.
        for limit, count in (("0.05", 200 + 17 * i), ("0.1", 200 + 20 * i), ("+Inf", 200 + 20 * i)):
            base += f'vllm:{prefix}_seconds_bucket{{model_name="tiny",le="{limit}",engine="0"}} {count}\n'
    return base


def test_vllm_identifies_engine_reports_instant_gauges_and_estimates_interval_p95():
    meta = {"/version": {"version": "0.11.1"}, "/v1/models": {"data": [
        {"id": "other", "max_model_len": 1024}, {"id": "tiny", "max_model_len": 8192, "path": "PRIVATE"}]}}
    first = inspect_metrics(vllm(1), "tiny", metadata=meta)
    assert first["framework"] == "vLLM" and first["version"] == "0.11.1"
    assert first["settings"] == {"maxModelLen": 8192, "prefixCaching": True, "blockSize": 16, "kvCacheDtype": "fp8"}
    assert "PRIVATE" not in json.dumps(first)
    m = first["metrics"]
    assert (m["inputTokens"], m["outputTokens"], m["running"], m["waiting"], m["kvCachePct"]) == (120, 40, 3, 0, 75)
    assert m["inputTokensPerSecond"] is m["tokensPerStep"] is m["ttftP95Ms"] is m["batchSize"] is None
    current = inspect_metrics(vllm(2), "tiny", previous=first["state"], seconds=2)
    m = current["metrics"]
    assert (m["inputTokensPerSecond"], m["outputTokensPerSecond"], m["requestsPerSecond"]) == (60, 20, 10)
    assert m["tokensPerStep"] == 25
    for name in ("ttft", "queue", "prefill", "decode", "tpot", "itl", "e2e"):
        assert m[name + "P95Ms"] == pytest.approx(50 + 100 / 3)
    idle = inspect_metrics(vllm(2), "tiny", previous=current["state"], seconds=.25)["metrics"]
    assert idle["requestsPerSecond"] == 0
    assert idle["tokensPerStep"] is idle["queueP95Ms"] is None


@pytest.mark.parametrize("path", ["/server_info", "/get_server_info"])
def test_sglang_without_metrics_extracts_only_allowlisted_runtime_fields(path):
    info = dict(model_path="PRIVATE_PATH", internal_states=[{"request": "PRIVATE"}], version="0.5.6",
                tp_size=2, pp_size=1, max_running_requests=16, max_prefill_tokens=1200, max_total_tokens=5000,
                disable_radix_cache=True, dtype="bfloat16", quantization="awq", launch_command="PRIVATE",
                api_key="PRIVATE", context_length=32768, kv_cache_dtype="PRIVATE")
    result = inspect_metrics("", metadata={path: info})
    assert result["framework"] == "SGLang" and result["version"] == "0.5.6"
    assert result["evidence"] == [path] and result["notes"]
    assert result["settings"] == dict(tensorParallel=2, pipelineParallel=1, maxSequences=16, maxPrefillTokens=1200,
                                      maxModelLen=32768, prefixCaching=False, dtype="bfloat16", quantization="awq")
    assert "PRIVATE" not in json.dumps(result)
    assert all(value is None for value in result["metrics"].values())


def sglang(streaming, regular):
    text = """
sglang:num_running_reqs{engine_type="unified",model_name="m",tp_rank="0"} 0
sglang:num_queue_reqs{engine_type="unified",model_name="m",tp_rank="0"} 5
sglang:token_usage{engine_type="unified",model_name="m",tp_rank="0"} 0.5
"""
    for kind, n in (("true", streaming), ("false", regular)):
        tags = f'is_streaming="{kind}",engine_type="unified",model_name="m"'
        text += f"""
sglang:prompt_tokens_total{{{tags}}} {n * 30}
sglang:generation_tokens_total{{{tags}}} {n * 5}
sglang:num_requests_total{{{tags}}} {n}
sglang:time_to_first_token_seconds_bucket{{{tags},le="0.1"}} {n}
sglang:time_to_first_token_seconds_bucket{{{tags},le="+Inf"}} {n}
"""
    return text


def test_sglang_streaming_partitions_do_not_mask_counter_resets():
    first = inspect_metrics(sglang(2, 3))
    assert first["framework"] == "SGLang"
    m = first["metrics"]
    assert (m["running"], m["waiting"], m["kvCachePct"], m["inputTokens"], m["outputTokens"]) == (0, 5, 50, 150, 25)
    next_sample = inspect_metrics(sglang(5, 4), previous=first["state"], seconds=2)
    m = next_sample["metrics"]
    assert (m["inputTokensPerSecond"], m["outputTokensPerSecond"], m["requestsPerSecond"]) == (60, 10, 2)
    assert m["ttftP95Ms"] == pytest.approx(95)
    reset = inspect_metrics(sglang(1, 23), previous=next_sample["state"], seconds=2)
    assert reset["notes"] and reset["metrics"]["inputTokens"] == 720
    assert reset["metrics"]["inputTokensPerSecond"] is reset["metrics"]["ttftP95Ms"] is None


def test_unrelated_services_comments_and_openai_compatible_responses_do_not_identify_engine():
    metadata = {"/version": {"version": "0.6.4"}, "/v1/models": {"data": [{"id": "test", "owned_by": "vllm"}]},
                "/server_info": {"model_path": "PRIVATE", "version": "0.5.0"}}
    text = '# vllm:prompt_tokens_total 99\nllm{framework="sglang"} 1\nvllm:not_a_known_metric 1'
    assert inspect_metrics(text, metadata=metadata)["framework"] is None
    assert inspect_metrics("vllm:num_requests_running 5\nsglang:num_queue_reqs 0")["framework"] is None
    info = {"framework": "vllm", "version": "0.1.PRIVATE", "quantization": "PRIVATE", "dtype": ["PRIVATE"],
            "tensor_parallel_size": "4", "max_num_batched_tokens": 4096, "max_num_seqs": True}
    result = inspect_metrics("", metadata={"/server_info": info})
    assert result["framework"] == "vLLM" and result["version"] is None
    assert result["settings"] == {"tensorParallel": 4, "maxBatchedTokens": 4096}
    assert "PRIVATE" not in json.dumps(result)


@pytest.mark.parametrize(("scrape", "engine", "field", "value"), [
    ("tgi_batch_current_size 12", "TGI", "batchSize", 12),
    ("tgi_request_generated_tokens_sum 931", "TGI", "outputTokens", 931),
    ("llamacpp:tokens_predicted_total 128", "llama.cpp", "outputTokens", 128),
    ("llamacpp:requests_deferred 3", "llama.cpp", "waiting", 3),
    ("vllm:gpu_cache_usage_perc 0.5", "vLLM", "kvCachePct", 50),
    ("vllm:kv_cache_usage_perc 90", "vLLM", "kvCachePct", None),
    ("vllm:num_requests_running -1", "vLLM", "running", None),
])
def test_unambiguous_names_and_units(scrape, engine, field, value):
    result = inspect_metrics(scrape)
    assert result["framework"] == engine and result["metrics"][field] == value


def test_no_mixing_different_models_or_replicas():
    text = 'vllm:prompt_tokens_total{model_name="PRIVATE",engine="0"} 20\nvllm:prompt_tokens_total{model_name="b",engine="1"} 80'
    assert inspect_metrics(text)["metrics"]["inputTokens"] is None
    assert inspect_metrics(text, "something_else")["metrics"]["inputTokens"] is None
    a = inspect_metrics(text, "PRIVATE")
    assert a["metrics"]["inputTokens"] == 20 and "PRIVATE" not in json.dumps(a)
    b = inspect_metrics(text, "b", previous=a["state"], seconds=2)
    assert b["metrics"]["inputTokens"] == 80 and b["metrics"]["inputTokensPerSecond"] is None
    mixed = inspect_metrics(text.replace("PRIVATE", "b"), "b")
    assert mixed["notes"] and mixed["metrics"]["inputTokens"] is None
    repeated = inspect_metrics('vllm:prompt_tokens_total 5\nvllm:prompt_tokens_total 6')
    assert repeated["metrics"]["inputTokens"] is None


@pytest.mark.parametrize("seconds", [None, -1, 0, float("nan"), float("inf")])
def test_invalid_interval_cannot_generate_rates_or_p95(seconds):
    result = inspect_metrics(vllm(2), previous=inspect_metrics(vllm(1))["state"], seconds=seconds)
    assert result["metrics"]["inputTokensPerSecond"] is result["metrics"]["queueP95Ms"] is None


@pytest.mark.parametrize("bounds", [
    {"0.01": 5, "+Inf": 10},  # an unbounded tail
    {"0.01": 10},  # missing +Inf
    {"0.01": 9, "0.05": 8, "+Inf": 10},  # non-monotone
    {"foo": 10, "+Inf": 10},
])
def test_invalid_or_incomplete_histograms_withheld(bounds):
    def scrape(multiplier):
        return "\n".join(f'sglang:queue_time_seconds_bucket{{le="{le}"}} {value * multiplier}' for le, value in bounds.items())
    result = inspect_metrics(scrape(2), previous=inspect_metrics(scrape(1))["state"], seconds=1)
    assert result["metrics"]["queueP95Ms"] is None


def test_vllm_structured_info_and_text_fallback_ignore_environment_and_credentials():
    config = dict(model_config=dict(dtype="torch.float16", max_model_len=8192, hf_token="PRIVATE"),
                  parallel_config=dict(tensor_parallel_size=8, pipeline_parallel_size=2),
                  scheduler_config=dict(max_num_batched_tokens=4096, max_num_seqs=256),
                  cache_config=dict(enable_prefix_caching=False, cache_dtype="fp8_e4m3"))
    metadata = {"/server_info?config_format=json": dict(vllm_config=config, vllm_env={"VLLM_API_KEY": "PRIVATE"},
                                                       system_env={"hostname": "PRIVATE"}),
                "/version": {"version": "0.16.0"}}
    result = inspect_metrics("", metadata=metadata)
    assert result["framework"] == "vLLM" and result["version"] == "0.16.0"
    assert result["settings"] == dict(dtype="float16", maxModelLen=8192, tensorParallel=8, pipelineParallel=2,
                                      maxBatchedTokens=4096, maxSequences=256, prefixCaching=False, kvCacheDtype="fp8_e4m3")
    assert "PRIVATE" not in json.dumps(result)
    text = {"vllm_config": "model='PRIVATE', dtype=torch.float16, max_seq_len=2048", "vllm_env": {}}
    result = inspect_metrics("", metadata={"/server_info": text})
    assert result["framework"] == "vLLM" and result["settings"] == {} and "PRIVATE" not in json.dumps(result)


@pytest.mark.parametrize(("model", "start"), [("m2", 100), ("m1", 103)])
def test_changed_model_or_process_drops_interval_even_with_increasing_unlabeled_counters(model, start):
    def scrape(name, timestamp, value):
        return f'vllm:num_requests_running{{model_name="{name}"}} 1\nprocess_start_time_seconds {timestamp}\nvllm:prompt_tokens_total {value}'
    previous = inspect_metrics(scrape("m1", 100, 20))
    result = inspect_metrics(scrape(model, start, 100), previous=previous["state"], seconds=1,
                             metadata={"/v1/models": {"data": [{"id": "other", "max_model_len": 2048}]}})
    assert result["metrics"]["inputTokensPerSecond"] is None and not result["settings"]
    assert (previous["state"]["workload"] == result["state"]["workload"]) == (model == "m1")


def test_aggregate_plus_partition_does_not_double_count():
    overlap = 'sglang:prompt_tokens_total 25\nsglang:prompt_tokens_total{is_streaming="true"} 12'
    assert inspect_metrics(overlap)["metrics"]["inputTokens"] is None


def test_untrusted_fields_and_nonfinite_measurements_are_never_reflected():
    for value in (None, False, 2.5, float("inf"), float("nan"), [], {"name": "PRIVATE"}, "\ud800"):
        fields = dict.fromkeys(("version", "framework", "engine", "backend", "internal_states", "tp_size", "dtype",
                               "max_model_len", "enable_prefix_caching", "quantization", "vllm_config", "data"), value)
        metadata = dict.fromkeys(("/server_info", "/version", "/v1/models"), fields)
        result = inspect_metrics("vllm:prompt_tokens_total 1e999\nvllm:num_requests_running 1", metadata=metadata)
        assert result["metrics"]["inputTokens"] is None and result["settings"] == {}
        assert "PRIVATE" not in json.dumps(result, allow_nan=False)


def _triton(scale, version="1", failed=0):
    tags = f'model="demo",version="{version}"'
    return f"""
nv_inference_request_success{{{tags}}} {scale * 20}
nv_inference_request_failure{{{tags},reason="OTHER"}} {failed}
nv_inference_request_failure{{{tags},reason="CANCELED"}} 0
nv_inference_count{{{tags}}} {scale * 40}
nv_inference_exec_count{{{tags}}} {scale * 5}
nv_inference_pending_request_count{{{tags}}} 3
nv_inference_request_duration_us{{{tags}}} {scale * 100000}
nv_inference_queue_duration_us{{{tags}}} {scale * 40000}
"""


def test_triton_separates_executions_examples_and_requests():
    state = inspect_metrics(_triton(1))
    assert state["framework"] == "Triton" and state["metrics"]["waiting"] == 3
    assert state["metrics"]["requestMeanMs"] is state["metrics"]["batchMean"] is None
    current = inspect_metrics(_triton(2), previous=state["state"], seconds=2)["metrics"]
    assert current["requestsPerSecond"] == 10
    assert current["inferencesPerSecond"] == 20
    assert current["executionsPerSecond"] == 2.5
    assert current["batchMean"] == 8
    assert current["requestMeanMs"] == 5 and current["queueMeanMs"] == 2
    assert current["e2eP95Ms"] is current["queueP95Ms"] is current["batchSize"] is None
    failed = inspect_metrics(_triton(2, failed=4), previous=state["state"], seconds=2)["metrics"]
    assert failed["failedPerSecond"] == 2 and failed["requestMeanMs"] is failed["queueMeanMs"] is None


def test_triton_refuses_mixed_versions_and_restarts_rates_on_version_change():
    mixed = inspect_metrics(_triton(1) + _triton(2, version="2"))
    assert mixed["notes"] and not any(mixed["metrics"].values())
    before = inspect_metrics(_triton(1))["state"]
    changed = inspect_metrics(_triton(2, version="2"), previous=before, seconds=2)
    assert changed["metrics"]["requestsPerSecond"] is None
    assert changed["metrics"]["waiting"] == 3


@pytest.mark.parametrize("suffix", ["", "_total"])
def test_vllm_prefix_uses_window_deltas_not_lifetime_ratios(suffix):
    def sample(hits, queries, preemptions, worker="w"):
        return f"""
vllm:prefix_cache_hits{suffix}{{model_name="tiny",worker="{worker}"}} {hits}
vllm:prefix_cache_queries{suffix}{{model_name="tiny",worker="{worker}"}} {queries}
vllm:num_preemptions{suffix}{{model_name="tiny",worker="{worker}"}} {preemptions}
"""
    before = inspect_metrics(sample(10, 100, 3))["state"]
    current = inspect_metrics(sample(40, 140, 8), previous=before, seconds=2)["metrics"]
    assert current["prefixCacheHitPct"] == 75 and current["preemptionsPerSecond"] == 2.5 and current["preemptions"] == 5
    for data in (sample(10, 100, 3), sample(50, 110, 3), sample(40, 140, 8, worker="other")):
        assert inspect_metrics(data, previous=before, seconds=2)["metrics"]["prefixCacheHitPct"] is None
    reset = inspect_metrics(sample(40, 140, 1), previous=before, seconds=2)
    assert reset["state"]["counterReset"] and reset["metrics"]["prefixCacheHitPct"] is None


def test_serving_hints_are_bounded_and_only_use_public_fields():
    shape = dict(num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                 hidden_size=4096, name_or_path="PRIVATE")
    config = dict(model_config=dict(hf_config=dict(text_config=shape), enforce_eager=False),
                  attention_config=dict(backend="FLASH_ATTN", other="PRIVATE"),
                  cache_config=dict(gpu_memory_utilization="0.85"),
                  scheduler_config=dict(enable_chunked_prefill="True"))

    def read():
        result = inspect_metrics("", metadata={"/server_info": dict(vllm_config=config, system_env="PRIVATE")})
        assert "PRIVATE" not in json.dumps(result)
        return result["settings"]

    assert read() == dict(layers=32, queryHeads=32, kvHeads=8, headDim=128, attentionBackend="flash_attn",
                          enforceEager=False, gpuMemoryUtilization=.85, chunkedPrefill=True)
    for key, value in (("kv_lora_rank", 512), ("layer_types", ["sliding_attention"]), ("num_hidden_layers", True),
                       ("num_key_value_heads", 7), ("hidden_size", 4097), ("head_dim", -1), ("num_attention_heads", 0)):
        config["model_config"]["hf_config"] = {**shape, key: value}
        assert not {"kvHeads", "layers", "headDim", "queryHeads"}.intersection(read())
    config["attention_config"]["backend"] = "PRIVATE"
    config["model_config"]["enforce_eager"] = 1
    config["cache_config"]["gpu_memory_utilization"] = 1.01
    config["scheduler_config"]["enable_chunked_prefill"] = "PRIVATE"
    assert read() == {}
