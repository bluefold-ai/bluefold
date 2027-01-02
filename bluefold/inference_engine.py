"""Read inference server telemetry without importing a serving framework or doing I/O."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from itertools import pairwise

_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z_:0-9]*")
_LABEL = re.compile(r'[ \t]*([a-zA-Z_][a-zA-Z_0-9]*)[ \t]*=[ \t]*"((?:[^"\\]|\\["\\n])*)"[ \t]*([,}])')
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_VALUE = re.compile(rf"[ \t]+({_NUMBER})(?:[ \t]+{_NUMBER})?(?:[ \t]+# .*)?")
_ESCAPE = re.compile(r'\\(["\\n])')
_MAX_BYTES = 4 * 1024**2


def prometheus_samples(text: str) -> Iterator[tuple[str, dict[str, str], float]]:
    """Yield finite samples from Prometheus text, ignoring comments and malformed rows.

    Reject oversized scrapes as a whole. Truncation could hide other replicas or
    leave just part of a histogram. An exporter timestamp or exemplar is optional.
    """
    if not isinstance(text, str) or len(text) > _MAX_BYTES or len(text.encode("utf-8")) > _MAX_BYTES:
        raise ValueError("Metrics response exceeds the size limit.")
    if text.count("\n") + (not text.endswith("\n")) > 40_000:
        raise ValueError("Metrics response exceeds the line limit.")
    for line in text.split("\n"):
        line = line.strip()
        if len(line) > 16_384 or not (name := _NAME.match(line)):
            continue
        pos = name.end()
        labels = {}
        if line.startswith("{", pos):
            pos += 1
            while not line.startswith("}", pos):
                pair = _LABEL.match(line, pos)
                if not pair or len(labels) >= 64 or pair[1] in labels:
                    break
                labels[pair[1]] = _ESCAPE.sub(lambda m: "\n" if m[1] == "n" else m[1], pair[2])
                pos = pair.end() - (pair[3] == "}")
            if not line.startswith("}", pos):
                continue
            pos += 1
        match = _VALUE.fullmatch(line, pos)
        if match and math.isfinite(value := float(match[1])):
            yield name[0], labels, value


# Match complete series names. Gateways can expose unrelated labels, comments
# and OpenAI-compatible model lists without running the advertised backend.
_COMMON = {
    "prompt_tokens_total": "inputTokens",
    "generation_tokens_total": "outputTokens",
    "time_to_first_token_seconds_bucket": "ttftP95Ms",
    "request_time_per_output_token_seconds_bucket": "tpotP95Ms",
    "inter_token_latency_seconds_bucket": "itlP95Ms",
    "e2e_request_latency_seconds_bucket": "e2eP95Ms",
    "e2e_request_latency_seconds_count": "completed",
}
_SERIES = {
    "vLLM": {
        "vllm:" + key: field for key, field in {
            **_COMMON,
            "num_requests_running": "running",
            "num_requests_waiting": "waiting",
            "kv_cache_usage_perc": "kvCachePct",
            "gpu_cache_usage_perc": "kvCachePct",
            "cache_config_info": "config",
            "iteration_tokens_total_count": "steps",
            "iteration_tokens_total_sum": "stepTokens",
            "request_success_total": "requests",
            "prefix_cache_hits_total": "prefixHits",
            "prefix_cache_queries_total": "prefixQueries",
            "num_preemptions_total": "preemptions",
            "prefix_cache_hits": "prefixHits",
            "prefix_cache_queries": "prefixQueries",
            "num_preemptions": "preemptions",
            "request_queue_time_seconds_bucket": "queueP95Ms",
            "request_prefill_time_seconds_bucket": "prefillP95Ms",
            "request_decode_time_seconds_bucket": "decodeP95Ms",
        }.items()
    },
    "SGLang": {
        "sglang:" + key: field for key, field in {
            **_COMMON,
            "num_running_reqs": "running",
            "num_queue_reqs": "waiting",
            "token_usage": "kvCachePct",
            "num_requests_total": "requests",
            "queue_time_seconds_bucket": "queueP95Ms",
        }.items()
    },
    "llama.cpp": {
        "llamacpp:prompt_tokens_total": "inputTokens",
        "llamacpp:tokens_predicted_total": "outputTokens",
        "llamacpp:requests_processing": "running",
        "llamacpp:requests_deferred": "waiting",
    },
    "Triton": {
        "nv_inference_request_success": "requests",
        "nv_inference_request_failure": "failed",
        "nv_inference_count": "inferences",
        "nv_inference_exec_count": "executions",
        "nv_inference_pending_request_count": "waiting",
        "nv_inference_request_duration_us": "requestUs",
        "nv_inference_queue_duration_us": "queueUs",
    },
    "TGI": {
        "tgi_batch_current_size": "batchSize",
        "tgi_queue_size": "waiting",
        "tgi_request_input_length_sum": "inputTokens",
        "tgi_request_generated_tokens_sum": "outputTokens",
        "tgi_request_duration_bucket": "e2eP95Ms",
        "tgi_request_duration_count": "completed",
        "tgi_request_queue_duration_bucket": "queueP95Ms",
        "tgi_request_mean_time_per_token_duration_bucket": "tpotP95Ms",
        "tgi_request_success": "requests",
    },
}
_ENGINES = {name: engine for engine, series in _SERIES.items() for name in series}
_GAUGES = {"running", "waiting", "kvCachePct", "batchSize"}
_LATENCIES = {"ttftP95Ms", "queueP95Ms", "prefillP95Ms", "decodeP95Ms", "tpotP95Ms", "itlP95Ms", "e2eP95Ms"}
_OUTPUTS = _GAUGES | _LATENCIES | {
    "inputTokens", "outputTokens", "inputTokensPerSecond", "outputTokensPerSecond",
    "requestsPerSecond", "tokensPerStep", "prefixCacheHitPct", "preemptionsPerSecond", "preemptions",
    "failedPerSecond", "inferencesPerSecond", "executionsPerSecond", "batchMean", "requestMeanMs", "queueMeanMs",
}
_MODEL_KEYS = {"model", "model_name", "served_model_name", "model_id"}
_REPLICA_KEYS = {
    "engine", "engine_type", "engine_id", "instance", "replica", "replica_id", "pod",
    "worker", "worker_id", "rank", "dp_rank", "pp_rank", "tp_rank", "moe_ep_rank", "job",
}
_VERSION = re.compile(r"v?[0-9]{1,5}(?:\.[0-9]{1,5}){1,3}(?:(?:rc|a|b|\.dev|\.post)[0-9]{1,6})?")
_INTS = {
    "tp_size": "tensorParallel", "tensor_parallel_size": "tensorParallel",
    "pp_size": "pipelineParallel", "pipeline_parallel_size": "pipelineParallel",
    "max_num_seqs": "maxSequences", "max_running_requests": "maxSequences",
    "max_num_batched_tokens": "maxBatchedTokens", "max_prefill_tokens": "maxPrefillTokens",
    "max_model_len": "maxModelLen", "context_length": "maxModelLen", "block_size": "blockSize",
}
_DTYPES = {"float", "float32", "float16", "bfloat16", "half", "fp32", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2"}
_QUANT = {"awq", "gptq", "awq_marlin", "gptq_marlin", "marlin", "fp8", "gguf", "bitsandbytes",
          "int8", "int4", "compressed-tensors", "modelopt", "nvfp4", "mxfp4", "w8a8_int8", "w8a8_fp8"}


def _settings(data):
    """Server info can include the full launch command, paths and access tokens."""
    result = {}
    for key, field in _INTS.items():
        value = data.get(key)
        if type(value) is int and 0 < value <= 2**31 - 1:
            result[field] = value
        elif isinstance(value, str) and re.fullmatch("[1-9][0-9]{0,8}", value):
            result[field] = int(value)
    for key, field, choices in (("dtype", "dtype", _DTYPES), ("cache_dtype", "kvCacheDtype", _DTYPES),
                                ("kv_cache_dtype", "kvCacheDtype", _DTYPES), ("quantization", "quantization", _QUANT)):
        value = data.get(key)
        if key == "dtype" and isinstance(value, str):
            value = value.removeprefix("torch.")
        if isinstance(value, str) and value.lower() in choices:
            result[field] = value.lower()
    for key, field in (("enable_chunked_prefill", "chunkedPrefill"), ("enforce_eager", "enforceEager")):
        value = data.get(key)
        if isinstance(value, (str, bool)) and str(value).lower() in ("true", "false"):
            result[field] = str(value).lower() == "true"
    backend = data.get("attention_backend")
    if isinstance(backend, str) and backend.lower() in {
        "flash_attn", "flashinfer", "triton_attn", "torch_sdpa", "xformers", "flashmla", "fa3", "fa2", "triton",
    }:
        result["attentionBackend"] = backend.lower()
    fraction = data.get("gpu_memory_utilization")
    if isinstance(fraction, str) and re.fullmatch(r"(?:0?\.[0-9]{1,12}|1(?:\.0{1,12})?)", fraction):
        fraction = float(fraction)
    if type(fraction) in (float, int) and 0 < fraction <= 1:
        result["gpuMemoryUtilization"] = fraction
    for key in ("enable_prefix_caching", "disable_radix_cache"):
        value = data.get(key)
        if isinstance(value, (str, bool)) and str(value).lower() in ("true", "false"):
            result["prefixCaching"] = (str(value).lower() == "true") != (key == "disable_radix_cache")
    return result


def _attention_shape(info):
    """Hints for uniform full attention only. Never return arbitrary model configuration."""
    model = info.get("hf_config")
    if not isinstance(model, dict):
        return {}
    if isinstance(model.get("text_config"), dict):
        model = model["text_config"]
    if any(model.get(k) for k in ("sliding_window", "layer_types", "kv_lora_rank", "attention_chunk_size",
                                  "is_encoder_decoder", "use_mla", "mamba_d_state")):
        return {}
    layers, query, kv = (model.get(k) for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads"))
    if not all(type(v) is int and 0 < v <= 4096 for v in (layers, query, kv)) or query % kv:
        return {}
    dim, hidden = model.get("head_dim"), model.get("hidden_size")
    if dim is None and type(hidden) is int and hidden % query == 0:
        dim = hidden // query
    if type(dim) is not int or not 0 < dim <= 4096:
        return {}
    return dict(layers=layers, queryHeads=query, kvHeads=kv, headDim=dim)


def _identify(scraped, metadata):
    recognized = {name.lower(): name for name in _SERIES}
    evidence = {name: ["/metrics"] for name in scraped}
    info = {}
    for path in ("/server_info?config_format=json", "/server_info", "/get_server_info", "/version"):
        data = metadata.get(path)
        if not isinstance(data, dict):
            continue
        args = data.get("server_args")
        fields = {**data, **args} if isinstance(args, dict) else data
        explicit = {recognized[value.lower()] for key in ("framework", "backend", "engine")
                    if isinstance(value := fields.get(key), str) and value.lower() in recognized}
        config = data.get("vllm_config")
        if path.startswith("/server_info") and isinstance(config, dict):
            # The structured response also contains system_env and vllm_env.
            # Use model, parallel, scheduler and cache fields plus the named attention backend.
            sections = ("model_config", "parallel_config", "scheduler_config", "cache_config")
            parts = [config[name] for name in sections if isinstance(config.get(name), dict)]
            if parts:
                explicit.add("vLLM")
                fields = {"version": data.get("version"), **{k: v for part in parts for k, v in part.items()}}
                attention = config.get("attention_config")
                if isinstance(attention, dict) and "backend" in attention:
                    fields["attention_backend"] = attention["backend"]
        elif path.startswith("/server_info") and isinstance(config, str) and isinstance(data.get("vllm_env"), dict):
            # Some releases provide a free-form configuration string only.
            explicit.add("vLLM")
        if (path != "/version" and isinstance(data.get("internal_states"), list)
                and isinstance(fields.get("model_path"), str) and "tp_size" in fields
                and ("mem_fraction_static" in fields or "version" in data)):
            explicit.add("SGLang")
        for name in explicit:
            evidence.setdefault(name, []).append(path)
            info.setdefault(name, fields)
    if len(evidence) != 1:
        return None, [], {}, None
    framework = next(iter(evidence))
    fields = info.get(framework, {})
    version = fields.get("version")
    if not version and framework == "vLLM" and isinstance(metadata.get("/version"), dict):
        version = metadata["/version"].get("version")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        version = None
    return framework, evidence[framework], fields, version


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _select(rows, model, notes, framework=None):
    models = {v for _, labels, _ in rows for k, v in labels.items() if k in _MODEL_KEYS}
    selected = model or (next(iter(models)) if len(models) == 1 else None)
    if models and selected not in models:
        notes.append("Choose one model matching the exported model label to see its measurements.")
        return [], None, {}
    if models:
        rows = [(name, labels, value) for name, labels, value in rows
                if {v for k, v in labels.items() if k in _MODEL_KEYS} == {selected}
                or (len(models) == 1 and not labels.keys() & _MODEL_KEYS)]
    # Never combine different replicas, even if one exports only counters and
    # the other only gauges. The endpoint must expose one unambiguous replica.
    replicas = {}
    keys = _REPLICA_KEYS | {"version"} if framework == "Triton" else _REPLICA_KEYS
    for _, labels, _ in rows:
        for key in keys & labels.keys():
            if replicas.setdefault(key, labels[key]) != labels[key]:
                notes.append("Multiple Triton model versions detected. Choose one version." if key == "version" else
                             "Multiple replicas or ranks detected. Point the monitor at one replica.")
                return [], None, {}
    return rows, selected, replicas


def _series(rows, framework, notes):
    """Keep disjoint partitions separate so a reset cannot hide behind another partition."""
    result, scopes, invalid = {}, {}, set()
    for name, labels, value in rows:
        field = _SERIES[framework][name]
        if field == "config" or field in invalid:
            continue
        bound = ""
        if field in _LATENCIES:
            bound = labels.get("le", "")
            if bound != "+Inf" and (len(bound) > 32 or not re.fullmatch(_NUMBER, bound) or not 0 <= float(bound) < math.inf):
                invalid.add(field)
                continue
        if value < 0 or (field == "kvCachePct" and value > 1) or (field != "kvCachePct" and not value.is_integer()):
            invalid.add(field)
            continue
        # Only streaming/non-streaming requests and completion reasons are
        # known disjoint partitions. Unknown labels must agree for this field.
        identity = {k: v for k, v in labels.items() if k != "le"}
        scope = identity.copy()
        if framework == "SGLang" and field not in _GAUGES and "is_streaming" in scope:
            scope["is_streaming"] = None
        if field == "failed" and "reason" in scope:
            scope["reason"] = None
        if field == "requests" and "finished_reason" in scope:
            scope["finished_reason"] = None
        if scopes.setdefault(field, (name, scope)) != (name, scope):
            invalid.add(field)
            continue
        group = result.setdefault(field, {})
        series = group.setdefault(_fingerprint(identity), {})
        if bound in series or len(series) >= 1024 or len(group) > 64:
            invalid.add(field)
        else:
            series[bound] = value
    for field in _LATENCIES & result.keys():
        if not _bounds(result[field]):
            invalid.add(field)
    if invalid:
        notes.append("Some series were ambiguous or invalid and were skipped.")
        for field in invalid:
            result.pop(field, None)
    return result


def _bounds(group):
    """Require the same complete cumulative histogram in every partition."""
    if not group:
        return None
    bounds = set(next(iter(group.values())))
    if "+Inf" not in bounds or len(set(map(float, bounds))) != len(bounds):
        return None
    ordered = sorted(bounds, key=float)
    for series in group.values():
        if series.keys() != bounds or any(series[b] < series[a] for a, b in pairwise(ordered)):
            return None
    return ordered


def _p95(group):
    """Interpolate in cumulative Prometheus buckets. An open-ended tail has no upper estimate."""
    if not (ordered := _bounds(group)):
        return None
    target = 0.95 * sum(series["+Inf"] for series in group.values())
    if target <= 0:
        return None
    last, lower = 0, 0
    for bound in ordered[:-1]:
        count = sum(series[bound] for series in group.values())
        upper = float(bound)
        if count >= target and count > last:
            return (lower + (upper - lower) * ((target - last) / (count - last))) * 1000
        last, lower = count, upper
    return None


def _deltas(current, prior, notes):
    delta = {}
    for field, group in current.items():
        before = prior.get(field, {})
        if group.keys() != before.keys() or any(series.keys() != before[key].keys() for key, series in group.items()):
            continue
        change = {key: {b: v - before[key][b] for b, v in series.items()} for key, series in group.items()}
        if any(v < 0 for series in change.values() for v in series.values()):
            notes.append("The engine counters reset. Waiting for another sample.")
            return None
        delta[field] = change
    return delta


def _total(series, key):
    if key in series:
        return sum(part[""] for part in series[key].values())
    return None


def inspect_metrics(text: str, model: str | None = None, *, previous: dict | None = None,
                    seconds: float | None = None, metadata: dict | None = None) -> dict:
    """Inspect one scrape. Only pass back the opaque state for the same endpoint."""
    return inspect_samples(prometheus_samples(text), model, previous=previous, seconds=seconds, metadata=metadata)


def inspect_samples(samples, model=None, *, previous=None, seconds=None, metadata=None):
    """Use identical model selection, interval counters and histogram logic for live and range data."""
    metadata = metadata if isinstance(metadata, dict) else {}
    notes, rows, scraped, starts = [], [], set(), []
    for name, labels, value in samples:
        if name == "process_start_time_seconds":
            starts.append(value)
        if name in _ENGINES:
            scraped.add(_ENGINES[name])
            rows.append((name, labels, value))
    framework, evidence, info, version = _identify(scraped, metadata)
    metrics = dict.fromkeys(sorted(_OUTPUTS))
    result = dict(framework=framework, version=version, evidence=evidence, notes=notes,
                  settings={}, metrics=metrics, state={})
    if not framework:
        notes.append("Conflicting engine signatures." if scraped else "No supported engine signature found.")
        return result

    selected, model, replicas = _select(rows, model, notes, framework)
    if rows and not selected:
        return result
    if not rows:
        notes.append("No live measurements. Check that the engine exposes Prometheus metrics.")
    settings = result["settings"]
    settings.update(_settings(info))
    if framework == "vLLM":
        settings.update(_attention_shape(info))
    models = metadata.get("/v1/models")
    if isinstance(models, dict) and isinstance(models.get("data"), list):
        matches = [item for item in models["data"] if isinstance(item, dict) and (not model or model == item.get("id"))]
        if len(matches) == 1 and (limit := _settings(matches[0]).get("maxModelLen")):
            settings["maxModelLen"] = limit
    configs = [labels for name, labels, value in selected if _SERIES[framework][name] == "config" and value == 1]
    if len(configs) == 1:
        settings.update(_settings(configs[0]))

    series = _series(selected, framework, notes)
    for key in _GAUGES:
        if key in series:
            metrics[key] = _total(series, key) * (100 if key == "kvCachePct" else 1)
            del series[key]
    for key in ("inputTokens", "outputTokens"):
        metrics[key] = _total(series, key)

    source = _fingerprint([framework, model, replicas, sorted(starts)])
    # Workload continuity survives a worker restart. Counter continuity must not.
    result["state"] = dict(source=source, series=series, workload=_fingerprint([framework, model, replicas]))
    if previous and previous.get("source") == source and seconds and 0 < seconds < math.inf:
        delta = _deltas(series, previous["series"], notes)
        if delta is None:
            result["state"]["counterReset"] = True
            delta = {}
        for key in ("inputTokens", "outputTokens", "requests", "failed", "inferences", "executions", "preemptions"):
            count = _total(delta, key)
            if count is None and key == "requests":
                count = _total(delta, "completed")
            if count is not None:
                metrics[key + "PerSecond"] = count / seconds
        metrics["preemptions"] = _total(delta, "preemptions")
        if (queries := _total(delta, "prefixQueries")) and "prefixHits" in delta and delta["prefixHits"].keys() == delta["prefixQueries"].keys():
            hits = _total(delta, "prefixHits")
            if hits <= queries:
                metrics["prefixCacheHitPct"] = 100 * hits / queries
        if framework == "Triton":
            if (executions := _total(delta, "executions")) and "inferences" in delta and delta["inferences"].keys() == delta["executions"].keys():
                metrics["batchMean"] = _total(delta, "inferences") / executions
            if (successes := _total(delta, "requests")) and not _total(delta, "failed"):
                for counter, key in (("requestUs", "requestMeanMs"), ("queueUs", "queueMeanMs")):
                    if counter in delta and delta[counter].keys() == delta["requests"].keys():
                        metrics[key] = _total(delta, counter) / successes / 1000
        if (steps := _total(delta, "steps")) and "stepTokens" in delta and delta["steps"].keys() == delta["stepTokens"].keys():
            metrics["tokensPerStep"] = _total(delta, "stepTokens") / steps
        for key in _LATENCIES:
            metrics[key] = _p95(delta.get(key))
    for key, value in metrics.items():
        if value is not None and not math.isfinite(value):
            metrics[key] = None
    return result
