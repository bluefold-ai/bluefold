# Compare serving benchmarks

Open **Tools → Serving benchmarks**. Drop a summary on **Baseline** or **Candidate** to inspect it. Add the other run for a side-by-side comparison. Use the same JSONL file on both sides to inspect two runs from one sweep. The run selectors follow file order, starting at 1.

Use [Inference co-design](inference-codesign.md) to trace a slow stage to the serving configuration and GPU measurements before choosing a candidate.

## Test a change in Code

On supported platforms, choose **Edit serving code** after loading a baseline. The editable request includes baseline measurements and a verification plan. The selected candidate, file paths, model identifiers, prompts and completions stay out of the request. After reviewing and applying a patch, rerun the benchmark separately. Drop the new summary into **Compare against the original benchmark** in Code. The original baseline stays with the open task. A speed change alone cannot establish output quality.

## Export on the serving host

- For [NVIDIA AIPerf](https://docs.nvidia.com/aiperf/latest/reference/json-export-schema), open a single-phase `profile_export_aiperf.json`. Use the aggregate export with unit-labelled measurements. Unknown failure counts stay visible as missing. Mixed AIPerf and vLLM or SGLang comparisons hide relative changes because timing definitions may differ.
- For [vLLM bench serve](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py), add `--save-result` to the benchmark command. Use its JSON result. Detailed request arrays are unnecessary.
- For [SGLang server traffic](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/server_traffic.py) or [older bench_serving](https://github.com/sgl-project/sglang/blob/v0.5.4/python/sglang/bench_serving.py), pass `--output-file results.jsonl`. Each benchmark appends a summary.

Copy the file to the computer running Yoomi. Use UTF-8, up to 16 MiB per file and 128 summaries. Supply one JSON object or one object per nonempty JSONL line. An invalid record rejects the file.

Choose **Export evidence** to [preview and save a local comparison](lab-tools.md#compare-a-serving-or-training-change) with optional revisions and controls.

## Try two synthetic summaries

Save these two lines as `example.jsonl`. Choose run 1 for the baseline and run 2 for the candidate.

```jsonl
{"duration":2,"completed":10,"failed":0,"total_input_tokens":640,"total_output_tokens":320,"request_throughput":5,"output_throughput":160,"total_token_throughput":480,"p95_ttft_ms":100,"mean_tpot_ms":5,"mean_itl_ms":4,"request_rate":"inf","max_concurrency":4}
{"duration":2,"completed":10,"total_input_tokens":640,"total_output_tokens":320,"request_throughput":5,"output_throughput":160,"total_throughput":480,"p95_ttft_ms":75,"mean_tpot_ms":5,"mean_itl_ms":4,"request_rate":"inf","max_concurrency":4}
```

P95 time to first token drops from 100 to 75 ms (−25%). Output throughput stays at 160 tokens/s. Run 2 omits failed requests, so confirm its failure count before acting on the result.

## Reading the comparison

Each generation summary needs positive `duration` (seconds), `completed` and `request_throughput`, plus `total_input_tokens`, `total_output_tokens` and `output_throughput`. The format label refers to the exported fields. A benchmarking client can target different server implementations.

The table uses the exported mean, median/P50, P90, P95 and P99 in milliseconds where present. TTFT measures time to first token, TPOT measures per-request time per output token after the first and ITL measures inter-token gaps. End-to-end latency accepts both `e2el` and `e2e_latency`. Zero timing placeholders are omitted. Raw per-request arrays are never used to reconstruct percentiles.

Change is (candidate − baseline) / baseline. Missing or zero baselines have no percentage. A request failure, inconsistent request target, missing output, ramp-up or a known difference in model, dataset, rate, concurrency limit, completed count or token totals hides percentages. Missing failure counts remain unknown unless a consistent detailed error list supplies them. Matching totals cannot establish matching workloads. Verify hardware, prompts, decoding and output quality independently.

All parsing happens in the client. Only summary values and, when local Web Crypto is available, equality fingerprints of model and dataset names remain in memory. Raw prompts, generated responses, server metadata and errors are discarded. **Clear results** removes both selections.
