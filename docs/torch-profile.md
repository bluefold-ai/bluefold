# PyTorch Profiler

Open **Tools → PyTorch Profiler** from Inference or Post-training. Choose **Explore trace example** to inspect six simulated events. Select **Communication**, then select a collective to inspect its call count, mean and longest duration.

## Inspect your trace

Capture a short, representative window after warmup. On the workload host, call `prof.export_chrome_trace("trace.json")` after your [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler) context exits. Use one rank per file. Copy the resulting JSON to this computer and choose **Choose trace**. Opening a trace never connects to the host or starts the workload.

Use UTF-8 JSON or gzip-compressed JSON such as a single worker’s `.pt.trace.json.gz` from [vLLM profiling](https://docs.vllm.ai/en/latest/contributing/profiling/). The reader decompresses files ending in `.json.gz` locally. Both the original file and expanded trace must fit within 16 MiB. A trace can contain up to 100,000 events. For very large profiles, shorten the capture and omit unnecessary stack and tensor metadata. The reader limits JSON nesting to 128 levels and containers to 500,000.

Loopomi reads [Chrome trace JSON](https://perfetto.dev/docs/getting-started/other-formats#chrome-json-format) as an event array or an object with a `traceEvents` array. Complete events (`ph` equal to `X`) need a name, timestamp `ts` and nonnegative duration `dur` in microseconds. The reader skips other phases, including begin and end pairs. For example, these events overlap for 20 microseconds.

```json
{"traceEvents":[
  {"ph":"X","cat":"cpu_op","name":"aten::linear","ts":0,"dur":30},
  {"ph":"X","cat":"kernel","name":"gemm","ts":10,"dur":20}
]}
```

## Read the measurements

- **Window** spans the earliest included start to the latest included end. Each bar measures the time covered by that activity, merging overlaps across tracks. One event on any track counts as coverage. Gaps count only toward the window.
- **Activity** follows [Kineto categories](https://github.com/pytorch/kineto/blob/main/libkineto/include/ActivityType.h). CPU operations, GPU kernels and GPU memory events have separate rows. Other includes annotations and runtime events.
- **Communication** highlights likely collectives using names such as NCCL, RCCL, c10d and all-reduce, or an explicit communication category. It can include both CPU wrappers and GPU work. Verify synchronization, overlap and rank imbalance separately before attributing a delay to communication.
- **Total** adds inclusive durations by operation name, activity and communication flag across tracks. Nested calls and parallel streams can make totals exceed the window. The bars and totals cannot establish GPU occupancy, exposed communication cost or the critical path.

## Test a change

Where Code is available, **Edit from trace** starts an editable request in the current workspace with a numeric summary and a test plan. Raw event names, trace arguments and the file stay out of the request. Attach only the relevant source files and review [what goes to the agent](connect.md#edit-code-with-an-agent). To include a symbol in the request, add it explicitly.

Repeat the capture under matching conditions. Check inference output quality and latency or training validation loss and step time outside the profiler. **Clear trace** removes the loaded view. Existing Code tasks keep their summaries.
