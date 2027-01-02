# Use a remote GPU

You can keep Yoomi on a laptop and run inference or training on hardware you control. Yoomi does not provision machines. Check the provider’s usage charges and stop rented resources when you finish.

| Goal | Where to start | What runs remotely |
| --- | --- | --- |
| [Follow an inference request](#follow-an-inference-request) | **Inference → Inference flow** | The example, saved requests and file analysis work offline |
| [Monitor a running server](#monitor-a-running-server) | **Inference → Live monitor** | Read-only engine metrics and optional NVIDIA GPU queries |
| [Inspect multiple GPUs](multi-gpu.md) | **Inference → Live monitor → GPU topology** | Approved topology query and optional DCGM traffic readings |
| [Analyze a kernel](kernel-profiling.md) | **Inference → Live monitor → CUDA kernel profile** | Saved Nsight exports are read locally |
| [Find a serving configuration](#optimize-inference) | **Inference → Optimize inference** | Several concurrency levels, with optional NVIDIA sampling |
| [Benchmark two models or settings](#run-an-inference-benchmark) | **Inference → Benchmark** | The same prompts on both endpoints |
| Ask a research question, review a trace or compare prompts | **Agents → Remote GPU** | Chat completions on a model server |
| [Run the paper experiment](../examples/paper-to-experiment/README.md#run-on-a-remote-gpu) | `record.py --base-url` | One greedy answer and seven samples for each of 16 questions |
| [Automate post-training experiments](post-training.md#auto-training) | **Post-training → Plan runs → Auto training** | A reference and controlled trials on one selected Linux NVIDIA GPU |
| [Fine-tune a model](#train-over-ssh) | **Computers → Connect one** | A training job on an SSH host |

On Windows, [switch to WSL 2](desktop.md#train-with-wsl-2) to run benchmarks, call agents or train models. The native app can open saved benchmark results. The [CLI](desktop.md#command-line) includes `yoomi servers`. The paper recorder runs separately with Python 3.11+.

See [post-training hardware analysis](training-hardware.md) for training logs and [experiment memory](experiment-memory.md) for follow-up experiments.

## Explore inference without a server

Open **Home → Inference → Explore an inference example** to compare two simulated deployments on eight refund questions. Select **Goodput** and inspect the baseline at concurrency 4. With a 250 ms limit, two correct replies arrive late. The service processes 15.81 requests/s but delivers only 11.86 correct replies/s on time. Choose **Try concurrency 3** to see 14.29 on-time passes/s. Inspect RF-001 to see why the faster candidate loses a baseline pass. These measurements are synthetic. The example uses no model, project or GPU and saves no runs.

### Analyze a vLLM report

Try the [simulated report](../examples/inference/vllm-simulated.json) in **Inference → Analyze vLLM report**. Set **Total time** to 400 ms and **Time per output token** to 70 ms. Only request 1 meets both limits. Request 2 is late, request 3 failed, and request 4 has one output token so TPOT is unavailable. Select **Server queue** to see where request 4 spent 280 ms.

Add `--save-result --save-detailed` to a [vLLM serving benchmark](https://docs.vllm.ai/en/stable/cli/bench/serve/). Copy the resulting single JSON file from your GPU host and open **Inference → Analyze vLLM report**. Yoomi reads up to 32 MiB and 100,000 requests locally. Keep the file private since [detailed results](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) can include generated text. The view retains only numeric data.

Set limits for total duration, time to first token (TTFT) or average time per subsequent output token (TPOT). TPOT needs a measured first token and at least two output tokens. The confirmed rate divides completions meeting all selected limits by the full run duration. Failed requests and completions missing a required measurement cannot qualify. This report has no correctness labels. Use a graded benchmark to check answer quality.

If present, **Client queue** shows time waiting at the load generator before dispatch. **Server queue** and **Server TTFT** use [optional server arrays in the detailed result](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py#L429-L441). Each column shows the number of readings and a P95 over that measured subset. Use the sort control to find requests with the longest waits.

Sort by **TTFT** or **TPOT** to inspect the slowest requests by original number. Compare similar prompt and output lengths. Check [server metrics](https://docs.vllm.ai/en/latest/design/metrics/) for queueing, prefill, decoding and cache pressure before attributing a delay to one cause.

## Follow an inference request

Open **Inference → Inference flow → Example**. Select **Prefill**, advance one step to see the first token, then step through **Decode**. The example uses simulated measurements. Playback illustrates a typical autoregressive decoder, with groups of tokens for long outputs. Its speed and the arrows are schematic. A stream event can contain several tokens.

![An example request at output token 33 of 64, with the GPU execution details open.](pictures/inference-flow.png)

| Evidence | How to inspect it |
| --- | --- |
| Recorded GPU execution | Open **GPU trace**. Choose the prompt length, trial and KV setting. Select a token and a decoder layer to see the work behind that step. The recording opens offline. |
| CUDA launches for one token | Open **CUDA kernels** to [trace a PyTorch operation to its GPU kernels](#trace-a-token-to-cuda-kernels). Inspect the included T4 recording or import a compact Kineto capture. |
| Individual request | Select **Saved run**, or open **Inference flow** on a benchmark result. Choose the load, case and attempt. Select **Baseline** or **Candidate** in the comparison to inspect its timings. Check both answers before accepting a speedup. **Plan with team** drafts a follow-up test for a current saved run. Review the goal before sending it. |
| Detailed serving benchmark | Open **vLLM JSON** and select a completed request, or choose **View flow** in the report analyzer. Try the [simulated file](../examples/inference/vllm-simulated.json). The longest completion appears first. The stream chart preserves the largest gap in each group of events. |
| Running server | In **Live monitor**, choose **View flow**. Select a GPU, step back through samples or follow the latest poll. **Open snapshot** pins the sample in the [co-design inspector](inference-codesign.md#review-and-verify-a-change). Polling continues during source inspection and verification. |
| Kernel or kernel group | Use **Open Nsight profile CSV** on the flow page. Choose a [Compute raw export or Systems kernel summary](kernel-profiling.md). The profile is independent of request timing. Systems totals cover multiple launches. |

**Read the timing strip.** Client time to first token includes transport and waiting. The remaining time includes delivery and any trailing overhead. Compare the server queue, prefill and decode readings separately. An endpoint can supply explicit `prefill_time_ms` and `decode_time_ms` in response metrics. For [vLLM per-request metrics](https://github.com/vllm-project/vllm/blob/main/docs/features/per_request_metrics.md), `generation_time_ms` measures the first-to-last output interval. Server TTFT starts at scheduling. A dash means that a measurement is unavailable. Each [live P95](https://docs.vllm.ai/en/stable/design/metrics/) may describe a different request, so the map never adds them into a timeline.

**Check memory pressure.** Select **KV cache**. Change the layer count, KV heads, head size, precision or block size to estimate one sequence. This local calculation assumes uniform full-attention layers. It counts K and V for each cached position, then rounds up to whole blocks. The latest sampled token enters KV on the next forward pass. Prefix sharing, sharding, replication, eviction and allocator overhead can change physical usage. The engine pool reading stays separate from this estimate.

**Inspect the GPU.** Select device memory, L2, L1/TEX or the SMs. Compare bytes transferred at each boundary, sector hit rates, registers and shared memory per block when the [Nsight Compute counters](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) are available. The same data can cross several boundaries. Check the suggested experiment on a matched workload before attributing a delay to any one component.

### Investigate with your agent

1. Select a stage, token or CUDA launch and choose **Investigate with agent**. Give a goal and a constraint, such as reducing decode latency while preserving the exact output tokens. Playback pauses. In Live monitor the sample stays selected while polling continues.
2. Choose **Review request** to inspect the measurements and the exact message. Select a connected agent, account and model. Approving **Ask agent** sends one request and may use your provider quota. The summary omits raw captures, paths, prompts, model names and kernel symbols. Check anything you type yourself.
3. The agent cites measurements, considers another explanation and can choose one local check. Use the crosshair next to a row to inspect the corresponding stage or launch. For a group it opens the longest launch. Select **View investigation** to return.
4. Choose **Review with agent** to challenge the proposal with the new results. You can switch from Codex to Claude Code here. Inspect and approve the new message separately. A separate Nsight profile has no automatic link to the selected request.
5. **Draft code change** and **Plan with team** carry the cited measurements and verification criteria into an editable draft. Team planning requires an open project. The investigation itself never changes files or launches a benchmark. Copy the brief before leaving the flow if you want to keep it.

Try the T4 recording at token 12, layer 9. Ask whether attention computation or data movement deserves investigation first. In the attention check, 1,288 decode copies took 59.08 ms in total. All have matching five-dimensional input shapes consistent with expanded groups. Of the 21.13 ms in concatenations, 14.75 ms have shapes consistent with appending a position. These subsets overlap the operator totals. Confirm the call sites before changing the implementation and compare unprofiled runs at the same workload.

### Inspect one token on a T4

Open **GPU trace**, choose **1,492 input tokens**, then click token 24. Use the arrow keys to step through tokens or decoder layers. Turn **KV off** and back on at the same position. The uncached pass processes 1,515 positions. With KV on, the model reuses 1,514 positions and processes one. Select **KV cache** to see the tensor payload, then **Device memory** to compare peak allocations. Temporary tensors also affect that peak.

The [recording](../ui/src/lib/modal-t4-sample.json) uses Qwen2.5-1.5B-Instruct in FP16, batch size one and 24 greedy outputs. For each synthetic prompt the script warms both settings, alternates their order across four timed pairs and checks token IDs against the first uncached trial. Matching IDs establish repeatability on that prompt. Evaluate answer quality separately on graded examples.

- **Median** compares full durations on the GPU host, from tokenization through final text decoding. This excludes model loading, the network and serving queues. The diagram shows the selected individual trial. The first token comes from prefill.
- **Forward pass by token** compares CUDA event intervals for the model call and greedy selection. Gray bars show the opposite KV setting for the same trial. Dispatch gaps can contribute. Host arrival times include synchronization.
- **Decoder layers** uses an additional instrumented run for each setting. Attention includes projections. Other time is block duration minus attention and MLP. Hooks add overhead, so this run stays out of the speed comparison.
- **Device limits** come from the GPU runtime. Capacity and maximum thread counts do not measure cache hit rates or occupancy. For those, open an independent Nsight Compute profile.

To repeat the [capture](../examples/inference/modal_flow.py), use a separate authenticated Python 3.12 environment with `modal==1.7.1`. Check your [Modal credits and rates](https://modal.com/pricing) first. This command starts a temporary T4 job and consumes compute credits.

```sh
python examples/inference/modal_flow.py t4.json --run-gpu
```

Choose **Open GPU trace JSON** and select the new file (up to 2 MiB). The reader validates the measurements locally. The script saves configuration, timing, memory and equality checks. It omits prompts, responses and token IDs.

### Trace a token to CUDA kernels

[Follow the T4 investigation](https://yoomi-labs.github.io/yoomi/#cuda-profile) with the KV cache on. Download [the batch-4 capture](https://yoomi-labs.github.io/yoomi/assets/runs/t4-long.json) and load it in **Inference flow → CUDA kernels → Open kernel JSON**. In **Compare operators**, select the Decode cell for `self_attn · aten::copy_`. Yoomi selects the slowest of 1,288 copies. At token 2, layer 5, the 535.385 µs launch has shape `[4, 2, 6, 4097, 128]`. The fourth dimension tracks the full context. The [offline example](../examples/inference/kv-profile/) runs the same operator analysis and tests a change to query layout separately.

Open **Inference flow → CUDA kernels**. In the offline recording, compare layer 2 of tokens 1 and 2. Find `self_attn.q_proj` and inspect the `aten::addmm` launch. The same PyTorch operation uses different CUDA kernels as the query shrinks to one position.

| Output token | Input to the query projection | Kernel | Grid | Threads per block | GPU duration |
| --- | --- | --- | --- | --- | --- |
| 1 · Prefill | 1,492 × 1,536 | GEMM | 12 × 6 × 1 | 256 | 175.261 µs |
| 2 · Decode | 1 × 1,536 | GEMV | 192 × 1 × 1 | 128 | 24.928 µs |

The T4 ran Qwen2.5-1.5B-Instruct in FP16 with KV caching. All 28,700 launches mapped to a token, with 1,169 in prefill and 1,197 in each of 23 decode steps. The 24 greedy token IDs matched the unprofiled run.

- **Compare operators.** Expand the comparison to see how much kernel time each module and operator accounts for in each phase. Under `self_attn`, `aten::copy_` and `aten::cat` together took 80.21 ms of the 598.85 ms GPU sum during decode. Select a cell to see the slowest launch in that group. Inspect the input shapes to distinguish KV growth from other concatenations.
- **Navigate.** From the built-in **GPU trace** with 1,492 input tokens and KV on, choose **Inspect CUDA kernels** to open the same token and layer in the separate Kineto recording. Focus the timeline and press **←** or **→** to move between launches, **+** or **−** to zoom and **0** to fit.
- **Read the timeline.** Each CPU API bar shows the call that submitted the GPU work. In this run 11,399 kernels started before that call returned. The interval between the two starts includes dispatch overhead. Summed kernel durations can double-count overlapping streams.
- **Check performance separately.** Hooks, shape recording and trace exports between four-token windows add overhead. Use the timed **GPU trace** trials for latency comparisons. Kineto estimates occupancy. For hardware counters and cache hit rates, see [Nsight Compute](kernel-profiling.md).

#### Repeat the T4 capture

Use a separate authenticated Python 3.12 environment with `modal==1.7.1`. The [capture script](../examples/inference/modal_kernels.py) starts a temporary T4 job, downloads a pinned model revision and uses a synthetic prompt. Check [Modal credits and rates](https://modal.com/pricing) before running it. Each invocation with `--run-gpu` consumes compute credits.

```sh
python examples/inference/modal_kernels.py kernels.json --run-gpu
```

Choose a new output filename for each run. Add `--short` for a shorter prompt or `--no-cache` to recompute the prefix. Open **Inference flow → CUDA kernels → Open kernel JSON** and select the compact file. Yoomi validates it locally, up to 16 MiB and 160,000 mapped launches.

#### Convert your own PyTorch trace offline

1. Record CPU and CUDA activities with `torch.profiler.profile`, CUPTI available and `record_shapes=True`. Wrap each output step in `record_function("flow.token.N")`, starting at 1 for prefill. Nest `flow.layer.L.module` ranges inside it, for example `flow.layer.2.self_attn.q_proj`. Layers start at 1. Use 0 for work outside decoder blocks, such as `flow.layer.0.lm_head`.
2. Export one profiler window with `export_chrome_trace`. Save the following fields in `metadata.json`, substituting your actual values. Use the full 40-character model revision. Set `sameTokens` to true only if the profiled and reference token IDs match.

```json
{
  "format": "yoomi.kineto.v1",
  "project": "Hugging Face Transformers",
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
  "torch": "2.7.1+cu126",
  "cuda": "12.6",
  "gpu": "Tesla T4",
  "framework": "4.53.3",
  "attention": "sdpa",
  "layers": 28,
  "inputTokens": 1492,
  "outputTokens": 24,
  "cache": true,
  "sameTokens": true
}
```

Run the [converter](../examples/inference/kineto_flow.py) from the repository root with Python 3.12. It also accepts `.json.gz` traces. Import the new `kernels.json` file as above.

```sh
python examples/inference/kineto_flow.py trace.json kernels.json --metadata metadata.json
```

The converter links CUDA correlation IDs to runtime or driver calls, then reads the enclosing token, innermost module and operator on that CPU thread. It never infers ownership from overlapping GPU times. Missing or ambiguous links, missing token ranges and incomplete launch geometry count toward `unmapped`. Missing module or operator labels appear as `other`. Keep raw traces private. The compact file retains names, tensor shapes and run metadata while omitting tensor values and stack traces.

## Monitor a running server

Use [Inference co-design](inference-codesign.md) to compare a service poll with GPU counters, inspect a launch setting in its source file and draft a controlled change.

Open **Inference → Live monitor**. No project or traffic generator is required.

1. Select **This computer** and the local server port, a saved model server, or a saved SSH computer and its remote loopback port. Use the exact model label if the endpoint serves several models. A saved profile uses its model ID. For an SSH connection use a known host with non-interactive login and port forwarding enabled.
2. Enable **GPU metrics** for device readings on the local or SSH computer. Select **GPU only** to skip engine requests. For an existing DCGM exporter on that host, enable **DCGM profiling** and check its HTTP port (default 9400). A manually forwarded address still reads GPUs on this computer. Select SSH to read GPUs on the remote machine.
3. Choose **Review connection** and inspect the full set of possible reads. The default is unauthenticated. Enable the key option only if all listed engine paths may receive the bearer token. The exporter never receives that header. Yoomi preserves a saved deployment prefix, removes a final `/v1` for the metrics base and follows no redirects.
4. Choose **Start monitoring**. Select a GPU, then use the sample arrows or point at the charts to examine the same time across panels. Samples start after the preceding read and the selected delay. An SSH sample uses temporary forwards. A slow connection increases the time between readings.
5. **Stop monitoring** keeps the last 120 samples available until you start over or leave. Leaving the view also stops polling. Active reads can finish. Yoomi saves no history and sends no model prompts.

### Inspect a Prometheus history window

Go to **Inference → Tools → More tools → Prometheus**. This reader uses the Prometheus query service. For a live endpoint exposing raw `/metrics`, use **Live monitor**.

1. Select this computer or a saved SSH computer. Enter the Prometheus loopback port (usually 9090) and the exact serving instance label, such as `worker:8000`. If the instance serves several models, enter the exact model label.
2. Choose 5, 15, 30 or 60 minutes, then **Review query**. Inspect the fixed metric selector, host, absolute times and resolution. The model filter runs locally after the fetch. Prometheus returns metrics for all models on that instance.
3. Choose **Fetch history** within five minutes. Yoomi sends one unauthenticated [range query](https://prometheus.io/docs/prometheus/latest/querying/api/#range-queries) through loopback or a temporary SSH tunnel. It sends no model requests. The step and lookback are 15 seconds for 5–15 minutes, 30 seconds for 30 minutes and 60 seconds for one hour.
4. Inspect the latest, lowest and highest readings and select a relationship to inspect its evidence. Range evaluations can repeat the same underlying sample. Choose a step compatible with the scrape interval. Repeat the diagnosis on a matched workload before changing production settings.

For offline analysis, choose **Open range JSON**. The local Yoomi service reads a successful `query_range` matrix with the original `__name__` labels and numeric samples on a regular grid. Export raw counters and histogram buckets. Aggregated rates lose the counter identity needed to compute interval changes. Use one engine, replica and model version per report, up to 4 MiB, 512 series and 120 evaluation times. Only the latest continuous window after a gap, restart or source change contributes.

### Inspect GPU architecture

**Inference → Live monitor → Explore GPU architectures** opens the offline catalog. Select a compute array, matrix unit, on-chip storage, cache, device memory, link or power block to inspect its published limits and the measurements that would help diagnose a slowdown. Catalog entries include their vendor references. The diagram is a logical map. Each tile counts one compute unit and the arrangement is schematic.

Enable **GPU metrics** on a reviewed local or SSH connection for automatic identification. Yoomi checks the exact reported name and visible memory against six NVIDIA board profiles. These cover H100 SXM and PCIe, A100 SXM and PCIe at 80 GB, H200 SXM and GeForce RTX 4090. An ambiguous name such as H100 stays unidentified. Readings are still available when the catalog lacks the board. Detected partition labels or a conflicting memory capacity suppress the full-board profile. A driver may expose only the physical parent, so verify the partition separately.

The map follows the selected GPU and sample. Select a component to distinguish its sensor readings from published limits. Board-level polling cannot measure individual register spills, L2 hit rates or negotiated peer paths. The diagram leaves those unknown. Use a matched [kernel profile](#inspect-individual-cuda-kernels) to investigate further.

### Diagnose a slow model

Use one visible NVIDIA device and one serving replica. Enable DCGM if available. Start a repeatable workload separately. The monitor sends no inference requests. Select the latest sample. Automatic screening pauses if the engine reports tensor or pipeline parallelism above one, a second GPU appears, or the reported device conflicts with the reference.

Yoomi compares medians of two consecutive groups of three to six polls. A trend needs simultaneous support in at least two thirds of the recent group. These are local screening rules. The highlighted block is a hypothesis. A workload change, cache state or another process may explain the same observation.

| Pattern | First controlled test |
| --- | --- |
| Queue depth or queue time rises with first-token P95 | Lower the client concurrency cap on the same cases. |
| Prefill and first-token P95 rise together | Fix input lengths and prefix cache warmup before comparing loads. |
| Decode slows as memory activity rises | Match long outputs and check memory traffic per token separately. |
| High VRAM allocation with rising memory or KV use | Vary overlap at fixed precision, cache settings and token limits. |
| Clock speed falls as a busy GPU warms | Repeat from a comparable starting temperature and check throttle reasons. |

**Ask my agent to investigate** previews a numeric summary including earlier and recent medians, a local hypothesis code and available numeric board limits. **Watch with agent** can trigger on a new GPU hypothesis under the same [single-request approval](workflows.md#investigate-with-your-agent). No UUID, model ID, hostname or prompt is included. The agent should propose a specific change and a competing explanation.

**Test GPU hypothesis** prepares the shared-endpoint concurrency sweep. Confirm the target, choose representative inputs and set limits before approving requests. To check hardware continuity, explicitly enable **Sample NVIDIA GPUs** on the matched endpoint. This adds SM clock and UUID to the reviewed query and saves only a local fingerprint of the UUID. Choose **Verify recommendation** for a second approved sweep. Read the results separately.

- **Recommendation check** asks whether the original setting still ranks first, meets the reviewed limits and retains previous passes. Both arms repeat the same configuration at each load. A difference between arms at the baseline load does not count as a speedup. Set a throughput floor when minimizing latency so a slow trickle of requests cannot qualify.
- **Host GPU** checks both arms at every measured load of both sweeps, even when the baseline wins. Missing observations or a multi-device host leave this comparison inconclusive. A match cannot establish which GPU served a request.
- **Bottleneck pattern** compares the lowest and highest concurrency within each arm of both sweeps. All four pairs must agree for a consistent result. New live plans bind the ordered source metrics to the reviewed experiment. A server queue hypothesis requires both server TTFT and queue measurements. The replay can check sampled device clocks, temperatures, load and device memory. Missing signal names, client timings substituted for server timings, memory activity substituted for DRAM counters, and missing KV readings leave the original hypothesis inconclusive. Proxy rows can still guide another capture. These loads are fixed before ranking. The table shows the median of four values at each load. A mismatch at any load or missing required measurements leaves this check inconclusive. A repeatable pattern supports further investigation. It cannot prove a cause.

For queue pressure, stream replies and use a server that reports per-request queue time. Both queue P95 and client first-text P95 must rise by at least 25% and 5 ms. For prefill, compare increases in server first-token and client first-text times while queue P95 increases by less than 5 ms. Inspect actual prefill timings separately. For decode, the sweep uses the longest gap between visible chunks and memory busy time as proxies. For memory headroom, it checks peak allocated memory against visible capacity. For clock changes, it requires similar sustained GPU activity. These three device checks need at least three samples per measured point. Leave enough time for sampling. Verify the relevant counters in Live monitor or a matched kernel profile before changing production settings.

### Interpret the measurements

- **NVIDIA Triton Inference Server** — Use the [metrics port](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html), normally 8002, with one model version. Successful requests, failures and pending requests describe service load. Mean execution batch divides the interval inference count by execution count. Both exclude cached responses. Request and queue means use duration counter deltas divided by successful requests. These measurements do not imply that the metrics endpoint accepts chat completions.
- **vLLM cache** — [Prefix cache hits and queries](https://docs.vllm.ai/en/latest/usage/metrics/) give a token-weighted hit rate for the sampled interval. No queries leaves the ratio unavailable. Preemptions per second use the counter change and elapsed time. Compare them with KV use and queueing at matched input lengths.
- **Engine** — Yoomi checks Prometheus series and available server metadata for [vLLM](https://docs.vllm.ai/en/latest/design/metrics/), [SGLang](https://docs.sglang.ai/references/production_metrics.html), [TGI](https://huggingface.co/docs/text-generation-inference/main/en/reference/metrics) and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#metrics-get-server-metrics). SGLang may require `--enable-metrics` and llama.cpp may require `--metrics`. A generic OpenAI-compatible response alone cannot identify an engine. Point at one replica if several ranks or replicas share a scrape.
- **Workload** — Running and waiting requests are instantaneous. Current batch size, configured sequence limit and mean tokens per scheduler step describe different quantities. Input and output totals come from counters. Rates use changes between samples. P95 values interpolate changes in cumulative histogram buckets. A first sample, counter reset, gap, or incomplete histogram can leave a dash. A short interval with few requests can give an unstable estimate.
- **GPU** — [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/) reports device-wide utilization, memory, power, temperature, clocks and driver version where supported. These readings include unrelated workloads. They cannot establish which GPU handled a request or the CUDA runtime loaded by a worker.
- **Profiling** — [DCGM profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html) adds SM activity, occupancy, tensor activity and DRAM activity when the corresponding [exporter fields](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) are enabled. Match by full GPU UUID. Missing, conflicting and MIG slice readings stay blank. GPU busy time is independent of achieved occupancy.

### Test a live finding

**Metric diagnosis** checks queue depth and first-token latency, prefill and decode timing, cache pressure, batch size and throughput, and available device activity. The monitor holds up to 120 polls in memory and matches each GPU by UUID. An interruption, changed engine identity, counter reset or gap over 75 seconds starts a fresh window. The engine must expose a change for Yoomi to detect it. Select **Locate sample** to inspect the corresponding load and device readings, or [ask your agent to investigate](workflows.md#investigate-with-your-agent).

For example, if first-token P95 rises with the number of waiting requests, choose **Plan concurrency test**. The draft uses one shared endpoint and varies client concurrency. With seven running requests and a queue, it proposes 1, 4 and 7. Choose a saved profile if there is no unique match. The editable serving note records the finding and sample count. No prompts leave the computer until you review and approve the benchmark.

Choose representative cases and quality limits. A latency test enables streaming so you can check first-token time separately from end-to-end latency. Enable GPU sampling separately if needed. Check goodput and lost passes, then [verify the recommendation](#verify-a-recommendation) on the same workload. The comparison bars share one scale across the original and repeat sweeps.

### Inspect individual CUDA kernels

Use **CUDA kernel profile** in the same view, even without a server. Export a previously captured [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) report or a [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) kernel summary on the GPU host.

```sh
ncu --import run.ncu-rep --page raw --csv --print-units base > kernels.csv
nsys stats --report cuda_gpu_kern_sum --format csv --output . run.nsys-rep
```

Open one UTF-8 CSV (up to 16 MiB and 100,000 rows) in the browser. Compute shows individual launches and available occupancy and throughput counters. Systems groups launches by kernel and reports total time. The file stays in the view and remains separate from live readings. Yoomi does not launch a profiler or modify the serving process.

## Run an inference benchmark

Open a project and choose **Inference → Benchmark**. The server must already accept OpenAI-compatible, non-streaming chat requests with `max_tokens` and `temperature`. Choose a **Baseline** and a **Candidate**. To isolate one setting, use the same model on both sides and change only the output limit or temperature.

- **HTTPS** — Save the base URL and model ID in **Inference → Model servers → Remote GPU → Add model server**. Select that profile in the benchmark. You can skip the assistant’s structured JSON test.
- **SSH** — Verify the host key and check that OpenSSH can connect without a password and forward ports. Add the host under **Resources → Computers → Connect one**. In the benchmark, select the SSH computer and enter the model ID and remote port. For port `8000`, Yoomi opens a temporary tunnel to `127.0.0.1:8000/v1` on that computer and closes it when the run ends.

Bluefold installations use the `BLUEFOLD_GPU_` prefix. Yoomi continues to accept it for existing profiles.

If the server requires a token, set it in Yoomi’s launch environment. Enter only the variable name, such as `YOOMI_GPU_KEY`, in the profile or SSH settings.

1. Use **Refund example** to check connectivity. For a meaningful comparison, choose a recorded workload with up to 100 labeled cases and exact reference answers.
2. Start with **Concurrency** 1. Yoomi alternates batches between endpoints, with up to eight simultaneous requests per batch. **Warmup** repeats the first prompt on each endpoint. Eight cases with two repeats and one warmup per endpoint produce 32 measured requests and two warmups. All 34 may incur charges. The limit is 500 requests including warmups.
3. Choose **Preview requests** to review prompts, destinations and limits locally. Approve and select **Run benchmark**. Both endpoints receive each prompt as one user message. References and trace history stay local. Yoomi saves measured replies in the project. Providers may log requests.
4. Reopen the run in **Experiments**. **Cancel benchmark** stops new batches. Active requests may finish and incur charges. The model server keeps running.

### Read and reproduce the results

Open a case to inspect paired replies. Yoomi checks exact answers after trimming outer whitespace. Tools and external checks do not run. Only attempts graded on both sides count toward fixes or regressions. Resolve errors and token limits before comparing speed.

Latency and throughput include network time. Cost estimates use reported token counts and your prices per million tokens. Warmups are excluded. Repeats reveal instability on the same cases. Use **Run again** to review current inputs and settings. Use **Serving details** to record the model revision, hardware, serving configuration, cache state and competing load. These notes stay local. For SSH hosts, the saved GPU list comes from the last computer check. It cannot identify which device handled an individual request.

## Optimize inference

Open **Inference → Optimize inference** in the development build. Start with one change, for example a BF16 baseline and an INT4 deployment of the same model revision. Choose two endpoints that already serve these variants. **Quantization** records your label. It cannot convert weights, switch a model on the server or verify what the server loaded.

1. Choose **Highest goodput**, **Lowest cost per pass**, **Highest throughput** or **Lowest P95 latency**. Set a minimum pass rate and any limits on P95 latency, first-token latency or requests per second. Start with a workload you already understand.
2. Under **Pricing**, enter the price per host hour or both token rates per million for each side. A cost goal requires rates for both endpoints. Record the actual model revision, server version, GPU allocation and caching policy under **Serving details**.
3. Pick at least two concurrency levels. For example, levels 1, 2 and 4 with eight cases, one repeat and one warmup per endpoint at each level use 54 requests, including six warmups. The preview counts all requests against the 500-request limit. Each level must fit the number of cases.
4. Review the prompts, limits, destinations and optional GPU query. **Run optimization** starts a single experiment. Yoomi measures one side at a time, alternating batches. It steps up concurrency in ascending order. The last batch may be smaller. This measures batches of concurrent requests from the client. Production traffic and server queues can behave differently.
5. Use the curve to compare throughput, goodput, P95 latency, P95 time to first token (TTFT), P95 time per output token (TPOT) or cost per pass. Select a concurrency level to see the paired replies and individual GPU samples summarized by device. The curve connects measured points. Only tested settings are eligible for a recommendation.

### Explore metrics

Choose **Explore metrics** in a new benchmark, at a measured concurrency level, or in **Analyze vLLM report**. Select a measurement to compare the mean, P50, P95 and P99. Each series shows its measured and expected request counts. The denominator includes failed attempts. For fewer than 100 readings, nearest-rank P99 equals the maximum. Retest before interpreting a single outlier as typical tail latency.

- Compare input and output tokens per request before attributing a change in total latency to the serving engine. The benchmark table also reports input, output and combined token rates over active batch seconds when counts are complete.
- TTFT measures the initial wait. Time per output token (TPOT) averages the remaining duration over the remaining tokens for each eligible request, including any trailing overhead. Replies with one output token cannot contribute. The longest visible pause uses the timing of text chunks.
- Inspect queue measurements separately. Subtracting the server P95 from the client P95 cannot isolate a network delay. Those percentiles can refer to different requests.

The explorer can show partial distributions. Eligibility checks still use the stricter measurements from the benchmark. Older saved results without distributions retain their original summary view.

### Timing and hardware

**Stream replies** requests OpenAI-compatible chat completions over server-sent events, including usage when supplied. Both endpoints must accept streaming with `stream_options.include_usage`. The client measures through the first nonempty text delta. Connection setup, network transit and server queues contribute to TTFT. The longest text gap measures the largest pause between consecutive visible chunks in a reply. It needs at least two chunks. A text chunk can contain several tokens. Role messages, comments and reasoning events do not stop the clock. A malformed or incomplete stream fails without an automatic retry. A missing reading leaves that configuration's TTFT percentiles unavailable.

For [vLLM versions with per-request metrics](https://github.com/vllm-project/vllm/blob/main/docs/features/per_request_metrics.md), the server operator can enable `--enable-per-request-metrics`. This can add overhead. Keep the setting consistent across runs. Yoomi reads queue time and server TTFT when the endpoint provides them, including on the final streaming usage event. Server TTFT measures time from scheduling to the first output token, which can be a reasoning token. Client first-text time can also include transport and buffering. Compare them separately. For live benchmarks, a server P95 requires every planned request to report that metric.

**Sample NVIDIA GPUs** runs a fixed `nvidia-smi` query on the SSH computer or this computer for a loopback profile. An SSH target needs permission to run the query in addition to port forwarding. For a manual tunnel saved as localhost, readings describe the client machine. Use a saved SSH computer to measure the remote host. Hosted HTTPS endpoints do not expose hardware through the model API.

Only samples that start and finish inside an active measurement batch count. The sampler attempts at most five readings per second per endpoint. The results include peak memory used and mean and peak GPU utilization, memory I/O busy time, board power and temperature when available. Partial readings show a sample count per metric. [NVIDIA defines memory utilization](https://docs.nvidia.com/deploy/nvidia-smi/) as the time spent reading or writing device memory during the sampling period. Measuring bandwidth or [SM occupancy](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html) requires additional counters. Other processes can contribute. Missing tools, unavailable access and very short measurement windows can leave no samples. A missing reading stays unavailable. Monitoring is optional and its absence does not invalidate text answers.

**Maximum P95 TPOT** is available with streaming. Yoomi estimates each reply’s time per subsequent output token as `(elapsed ms − first text ms) / (reported output tokens − 1)`. Every planned request must report first text and at least two output tokens to qualify with this limit. Goodput counts each passing reply once if it meets all selected timing limits. Local review recomputes TPOT from saved requests and binds those token counts to a repeat approval.

### How a setting qualifies

The reference is the baseline at the lowest selected concurrency. Every candidate, including a higher-load baseline, must preserve each reference pass on the same case and repeat. A configuration needs full grades, at least one pass and all requested limits. An extra fix cannot offset a lost reference pass. The selected level's paired comparison also shows what changed between the endpoints at that particular load.

**Highest goodput** adapts [AIPerf's timing-based goodput](https://docs.nvidia.com/aiperf/tutorials/metrics-analysis/benchmark-goodput-with-ai-perf) to graded cases. Yoomi counts correct answers that meet every selected timing limit, then divides by active batch seconds. The selected P95 limits also act as per-answer deadlines for this count. Missing multiple deadlines counts as one late answer. Without deadlines, every correct answer counts. The configuration must still satisfy the aggregate P95 and minimum pass rate requirements. The minimum requests per second applies to raw throughput.

Hourly estimates multiply the configured host rate by measured batch seconds divided by 3,600. Token estimates use reported usage and rates. Cost per pass divides measured cost, including failed grades, by the number of passes. Warmup, idle capacity, provisioning, storage and other provider charges are outside this estimate. Check that the price bases are comparable. If a qualifying setting lacks cost evidence, Yoomi withholds the cost recommendation.

**Adjust limits → Recalculate** ranks saved results locally. No requests are sent and the original settings stay intact. A cancelled run, changed source cases or an incomplete reference cannot produce a recommendation. When results are close, repeat the experiment under comparable load and inspect failures before making a deployment change. Yoomi leaves the deployment unchanged.

### Test an intermediate load

When optimizing throughput or goodput, Yoomi can suggest a load between two measurements. For example, concurrency 2 meets your targets and concurrency 4 preserves the passing answers but misses a latency limit. **Test concurrency 3** opens a preview for a fresh sweep at the lowest original load and the three loads around the gap. Each distinct level runs once per configured sweep, including its repeats and warmup.

The suggestion needs complete evidence, a qualifying lower setting and a higher neighbor ruled out only by timing limits on P95 latency, TTFT or TPOT. Yoomi checks the workload, prices, destinations and original grades again. The action appears only if the proposed sweep fits the 500-request limit. An intermediate load is a hypothesis. Inspect the measured outcome before changing any deployment.

### Verify a recommendation

Choose **Verify recommendation** to review a second full sweep. Yoomi checks the original cases, destinations, prices, request settings and concurrency levels before sending anything. If you recalculated the goal or limits, both sweeps use those criteria for the comparison. Review the prompt list and request count, then approve **Run verification**. The second sweep incurs its own usage and saves a separate result.

**Recommendation check** compares the original pick with the lowest-load baseline in each sweep. A confirmed pick ranked first twice, retained the original passes on the same case and attempt, and kept any original advantage over the baseline. A changed ranking means another setting won while the original pick still met the limits. A regression flags lost passes, missed limits or a lost advantage. Missing grades, a changed baseline pass set, a deleted original or a changed workload can make the comparison inconclusive. The check cannot detect model weight changes, caching or background traffic behind the same endpoint. Repeat under representative conditions before deployment.

## Choose a model endpoint

Use a trusted OpenAI-compatible chat server. Yoomi appends `/chat/completions` to the base URL. The desktop assistant requires structured JSON responses using `response_format.type=json_schema`. Check your server’s configuration, for example [structured outputs in vLLM](https://docs.vllm.ai/en/stable/features/structured_outputs/).

- **Hosted endpoint** — Get the HTTPS base URL and model ID from your provider or administrator. Include the API prefix, for example `https://gpu.example.org/v1`. Leave credentials out of URLs. Use a dedicated API key with appropriate limits.
- **Manual tunnel for the assistant or recorder** — Start a model server bound to the GPU host’s loopback interface. For an existing server on port 8000, run the following [SSH local forward](https://man.openbsd.org/ssh#L) on your laptop and keep it open. Replace `user@gpu-host` with your SSH target. Verify the host identity before connecting.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 user@gpu-host
```

Use `http://127.0.0.1:18000/v1` in Yoomi. The SSH tunnel carries requests to the remote host. The model and its weights stay there. The managed profile always displays as remote, even with a loopback address. HTTP is accepted only on loopback. Redirects are refused.

## Connect the desktop assistant

The **Remote GPU** form is available in [Bluefold 0.1.3](https://github.com/yoomi-labs/yoomi/releases/tag/v0.1.3) and later. On 0.0.1–0.1.2, choose **Bluefold → Check for Updates… → Update**.

1. If the endpoint needs a bearer token, set it in the environment that starts Yoomi. Use a dedicated variable such as `YOOMI_GPU_KEY`. If using a shell, start Yoomi from that same shell. An app launched from a desktop icon might have a different environment.
2. Open **Agents → Remote GPU → Add model server**. Enter a unique name, base URL and exact model ID. Enter the variable **name** in **Key environment variable**, or leave it blank for a server without authentication.
3. Choose **Save server**. Yoomi stores a profile under `$YOOMI_HOME/model-servers.json` (normally `~/.bluefold/model-servers.json`). It does not store the key value or send a test. **Configured** means the local settings are present. A missing key leaves the profile unavailable until you set the variable and restart.
4. **Test it** sends a small request to check the model’s JSON response. **Set as default** makes it the default assistant for new tasks in Research, Eval and Train. Review what you send. The server can see prompts and any task inputs or paper metadata included in the request.
5. To change a profile, choose **Clear default** if selected, use **Forget**, then add the replacement. Forgetting removes a local connection. It leaves the server running. Wait for active jobs using that connection to finish first.

### Command line

In the source checkout, you can use `uv run yoomi` in place of `yoomi`. Replace the example address and model with your own. Omit `--key-env` if the server does not require a token.

```sh
yoomi servers add Lab --base-url https://gpu.example.org/v1 --model team/model --key-env YOOMI_GPU_KEY
yoomi servers
```

Copy the generated agent ID from the list. `yoomi agents test AGENT_ID` sends one request. You can use that ID with `yoomi improve RUN --agent AGENT_ID` or the [Python API](api.md#agents-and-improvements). `yoomi servers forget AGENT_ID` removes a deselected connection.

## Train over SSH

Open **Computers** and add an SSH host. Start a training run and select that computer. A model server alone cannot start training jobs. The training path uses SSH and the host’s own installation of uv and model access. For Linux training, Yoomi probes the NVIDIA cards and available space. See [requirements and commands](../README.md#a-graphics-card-of-your-own).

Training copies the job, training data and practice rows to that computer. Yoomi sends test questions only when you request the final check. Make sure the host is authorized to process your data.

## What we verified

We ran the benchmark through OpenSSH on one Mac with a synthetic chat server. The 34-request example above detected both deliberately wrong candidate replies. A separate run cancelled during warmup stopped after one request.

We also ran the eight synthetic refund cases through two OpenSSH tunnels on one Apple M4 Pro. Qwen2.5 1.5B Instruct ran locally on Metal with temperature 0, concurrency 1 and one warmup per side. With output limits of 32 and 8 tokens, all 18 requests completed. Both configurations returned the same answers and passed four of eight cases. No reply hit its limit. This verifies the workflow on a local GPU. Eight synthetic cases cannot establish a speed or quality advantage on a remote host.

For the load test we used two isolated SSH forwards to the same local Qwen model on Metal. Two runs of 36 requests each covered concurrency 1 and 2 with streaming. Every configuration scored 4/8 with no truncated replies. The test server serialized model execution. Missing NVIDIA telemetry left the measurements unavailable and the sweep continued. Automated tests also use simulated NVIDIA readings. These checks do not establish remote hardware performance.

We tested an isolated SSH connection with both ends on the same Apple silicon Mac, using a loopback chat service backed by Qwen2.5 1.5B Instruct. A desktop connection test succeeded and all 128 paper requests completed. We also tested the controls with a stand-in server. We have not verified this workflow on a separate NVIDIA host or a paid GPU provider.
