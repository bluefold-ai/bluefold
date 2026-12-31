# Inference co-design

Open **Inference → Inference flow → Co-design** for an offline example. Select **GPU trace** first to explore the recorded T4 workload. You can also open a saved request or a vLLM JSON report. **Inference → Live monitor → Co-design** keeps the connection active while you inspect a sample. See [monitoring a local or remote worker](remote-gpu.md#monitor-a-running-server).

## Work from a symptom to a test

| Symptom | Select | Check | Change one variable |
| --- | --- | --- | --- |
| Requests wait for the first token | Scheduling | Waiting requests, queue time, first-token P95, SM activity and dispatch gaps | Sweep client concurrency with the same prompts. |
| Long prompts stall generation | Prefill | Prompt processing, prefix hits, token budget, tensor activity and kernel shapes | Change only the prefill budget on a candidate endpoint. |
| Requests are preempted | KV cache | Cache usage, actual resident lengths and reserved bytes per rank | Test a lower active sequence limit at fixed client load. |
| Output tokens arrive slowly | Decode | Per-token latency, L2 hits, DRAM traffic and time in attention | Compare attention implementations at fixed shapes and precision. |
| Additional GPUs fail to improve throughput | Parallelism | Rank placement, [GPU paths](multi-gpu.md), transfer rates and collective overlap | Compare two deployments with different tensor-parallel widths. |
| Throughput drifts under load | Throughput | Clock, power, temperature and competing work | Replay the same workload before and after warm-up. |

**Diagnosis → Evidence** keeps each measurement in its original scope. A client trace measures one request. A service poll may summarize many requests. GPU counters may include other processes. Verify device placement with the worker before drawing conclusions. Independent percentiles cannot be added or subtracted to reconstruct one request.

### Explore a live window

1. Start approved monitoring, generate representative traffic separately and select a GPU. **Co-design** pins the selected poll. **Follow latest** tracks new values. Click a plot or adjust the time slider to inspect another poll.
2. Choose a software counter and a hardware counter. The charts use independent scales and the same timestamps. Pearson correlation requires at least six finite pairs with variation in both series. Missing values stay missing. Correlation alone cannot establish the cause.
3. Choose **Set reference**, then select another poll to compare values. The reference is local to the open view. A deployment or inventory reset restarts the window. Hardware screening remains subject to the monitor’s single-GPU checks.
4. Open **Source**. The selected project takes priority. Without an attached source, Yoomi can suggest a recent project when only one scan matches the framework. Switch the source project here without changing the monitored endpoint. Check literal declarations against reported runtime settings. Follow a file and line into the built-in reader. Multiple declarations, generic serving files and dynamic values need manual verification. Confirm the deployed revision separately. Rescan older imports to collect missing locations.

### Review and verify a change

**Open snapshot** keeps the live monitor running. The inspector shows the pinned evidence alongside current readings. Switch between **Diagnosis**, **Source**, **Experiment** and **Verify** without leaving the monitor. Escape closes the reader first.

In **Experiment**, select one eligible local file and choose **Preview patch request**. Review the file, measurements, proposed control and recent observations before sharing them with an agent. The response includes an experiment summary and a diff when the agent proposes edits. Python and JSON syntax checks run automatically. Applying a patch requires a separate click. Undo is available until the review closes. Changes stay on the local disk and do not deploy a new endpoint.

In **Verify**, pin a snapshot with three complete baseline polls and choose a metric and minimum gain. A 10% target on first-token latency requires a drop from 100 ms to 90 ms or lower. Throughput uses the opposite direction.

- Choose **Start verification** if the candidate is already serving.
- Choose **Save baseline** to return after deployment. On the same workload, open the saved check and choose **Start candidate**.
- To detect a deployment automatically, expand **Wait for a deployment setting**. Choose a reported numeric parameter and target, such as **Max sequences** changing from 128 to 64. Select **Watch for change**. The first poll showing 64 may cover both deployments, so Yoomi discards it and compares the next three polls. It checks that the target holds throughout the window.

Close the inspector to keep watching from the monitor. Leaving the page stops polling. Return to the same connection and GPU to pick up the saved check. A new monitoring connection still requires approval. Restart an interrupted window with fresh readings. A different automatically identified model or replica has a separate history. When the server exports no model labels, confirm the deployment identity separately.

Open **Readings and checks** to inspect all six readings. A shift over 20% in median request rate or observed token mix is flagged. Input and output mix are estimated from token and request rates. Inactive traffic, missing request rates, lost counters, increased preemptions and failures also affect the verdict. When available, peak failed requests per second expose short spikes that a median can hide.

The last 40 comparisons stay local to the workload and device. **Experiment** groups repeated changes by stage, metric, setting, before and after values, target and comparison type. Previous regressions and conflicting results appear in the reviewed patch request. A directional trend cannot prove the change caused an improvement. Run a controlled benchmark using the same cases, warm-up and scoring rules. **Verify** on a saved benchmark shows the recorded verdict, hardware check and prior trials when available.

### Explore a trace

Choose **GPU trace → Co-design → Decode**. The heatmap shows output tokens down the rows and decoder layers across the columns. Select **Attention**, **MLP** or **Block**, then click a cell or adjust the sliders. Each view has its own microsecond scale. Prefill produces the first token. Decode begins at token two.

The matched KV on/off pair uses host times from timed trials. Layer events come from a separate instrumented pass. Check token equality before comparing speed. For the built-in 1,492-token KV-on recording, **Inspect CUDA kernels** opens the corresponding token and layer in a separate Kineto capture. Imported trials never link to that recording.

**Kernel** accepts [Nsight exports](kernel-profiling.md). Confirm kernel identity, shapes, phase and device before attributing a launch to the workload. A Systems summary aggregates launches. Compute exports can supply per-launch counters and roofline inputs. Device activity percentages cannot substitute for measured bytes or FLOPs.

## Size the KV cache

**Capacity** models uniform full attention, equal pipeline stages and complete KV heads on each rank. Model dimensions are filled only when available. Check them against the deployment. Enter the actual resident tokens per sequence and active batch when needed. Cumulative token counts, context limits and running requests cannot establish these values.

- Bytes per token per rank equal `2 × (layers / PP) × max(1, KV heads / TP) × head dimension × bytes per value`. The factor of two accounts for keys and values. [vLLM’s model configuration](https://github.com/vllm-project/vllm/blob/main/vllm/config/model.py) describes KV head replication. Check your engine’s actual placement.
- Round each sequence up to whole blocks, then multiply by the batch. In the example, 2,111 resident tokens use 132 blocks of 16 tokens. At 128 KiB per token, 24 sequences require about 6.19 GiB on one rank. Twelve require about 3.09 GiB. These are estimates.
- To calculate a memory-only sequence limit, enter the usable KV pool per rank from the worker. Confirm the scheduler and iteration budgets separately. The model excludes prefix sharing, sliding attention, MLA, hybrid layers, context parallelism and allocator overhead.
- The optional traffic estimate assumes one read of active local weights and the resident KV payload per decode step. Weights use GiB and bandwidth uses decimal GB/s. Replace any catalog peak with an appropriate sustained rate. Caches, additional traffic, communication and overlap affect real timings.

**Review modeled change** drafts one variable change and includes the assumptions. The draft leaves the server unchanged.

## Verify the result

**Experiment** includes controls, a verification plan and an editable handoff to Code on supported clients. A concurrency or TP review opens a benchmark draft when available. Leaving the monitor ends sampling. Check endpoints, workload, GPU placement and approvals before generating requests. Compare results on the same cases and reject quality regressions. For externally run tests, [compare serving summaries](serving-results.md).

**Investigate with agent** previews selected numeric evidence. Reading a source file does not attach it. Review each request before sharing. Raw profiles, file contents, connection details and GPU identifiers stay out of the generated evidence.
