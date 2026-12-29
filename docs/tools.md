# Desktop tools

In a source build, open **Resources → Tools** in any workspace. Search by tool, method, command or Python distribution. Choose a category or use **Quick open** to jump directly to a report viewer. The [training and evaluation catalog](reference.md#tools) also describes the tools available from the CLI.

## Choose an integration

| Goal | Open |
| --- | --- |
| Explain a queue or cache change | [Live monitor or Prometheus history](remote-gpu.md#inspect-a-prometheus-history-window) |
| Compare rewards, tracker curves or adapter shapes | [TRL Parquet, MLflow, W&B and PEFT](training-integrations.md) |
| Inspect a cluster snapshot or job log | [Slurm and Ray](remote-jobs.md) |
| Check GPU time and collective ordering | [Perfetto, Nsight and Flight Recorder](lab-tools.md#read-a-native-profile) |
| Check a patch or choose another setting | [JUnit verification and Optuna](lab-tools.md#verify-a-code-change) |
| Take a paper or trace into a workflow | [Zotero](zotero.md) or [OTLP import](eval.md) |
| Save or share summaries | [Evidence JSON](lab-tools.md#compare-a-serving-or-training-change) or [read-only MCP server](lab-tools.md#give-an-assistant-read-only-access) |

**More tools** opens the additional views. See [optional dependencies](lab-tools.md#what-needs-installation) for source builds.

## Start with a file

Choose **Open report** or drop one file on that control. Loopomi identifies the format locally and opens the corresponding view. A serving export becomes the baseline. For training logs, use **Post-training → Watch** to follow a file as it grows.

| What you have | Where to open it | What to inspect |
| --- | --- | --- |
| AIPerf, vLLM or SGLang benchmark JSON or JSONL | [Serving benchmarks](serving-results.md) | Compare request rates, throughput, latency percentiles, token counts and failures. Check the workload before interpreting a change. |
| llama.cpp sweep in JSON or JSONL | [llama-bench](llama-bench.md) | Separate prompt processing and generation. Check threads, batch, microbatch and GPU layer settings. |
| PyTorch Chrome trace JSON or JSON.GZ | [PyTorch Profiler](torch-profile.md) | Filter CPU operations, GPU kernels, copies and possible communication. Inspect overlap and inclusive time separately. |
| Nsight Compute raw CSV or Systems kernel summary | [Nsight](kernel-profiling.md) | Inspect a launch or kernel summary. Use available counters for memory traffic and roofline analysis. |
| NCCL Tests text output | [NCCL Tests](nccl.md) | Check validation errors and compare time and bandwidth at each message size. |
| Compute Sanitizer text log | [Compute Sanitizer](sanitizer.md) | Find memory, synchronization, race and leak diagnostics. |
| PyTorch collective JSON | [Flight Recorder](lab-tools.md#investigate-distributed-hangs) | Compare two ranks by process group and sequence. |
| JUnit XML | [JUnit tests](lab-tools.md#verify-a-code-change) | Check fixed, regressed and unpaired outcomes. |
| Optuna trial array | [Optuna](lab-tools.md#propose-one-optuna-trial) | Review one numeric parameter and suggest a new setting. |
| DeepSpeed or Megatron-LM console capture | [Watch](trainer-console.md) | Follow reported loss, step time, batch, memory and throughput as available. |

For a live workload, open **Live monitor** from a supported engine or GPU tool. Review the [server, GPU and exporter sources](remote-gpu.md) before connecting. Opening a saved report works offline. Copy the export from a remote machine first.

## Check what is available

1. Under **Environment**, choose **This computer** for the desktop process’s PATH and active virtual or Conda environment. For a specific installation, select **Python environment** and enter the folder containing the environment, such as `~/project/.venv`. The folder check excludes the general PATH.
2. Choose **Check environment**. Loopomi looks up fixed command names and [Python distribution directory names](https://packaging.python.org/en/latest/specifications/recording-installed-packages/). It does not run the tools, load Python packages or activate the environment. The desktop process can have a different PATH from a terminal.
3. To check a [saved SSH computer](remote-gpu.md), select its name, verify the host and choose **Check over SSH**. This runs a fixed shell script to check executable names on the remote PATH. It does not scan packages, launch a GPU job or install software. Remote checks require a supported backend such as Linux, macOS or WSL 2.
4. **Detected only** shows matching names in the selected environment. **Installed only** shows installations managed by Loopomi. The two lists are independent. A matching name cannot establish the version, GPU compatibility, credentials or whether a server is running.

Checks are optional. **No match** applies only to the locations checked. Package-only tools show **Unchecked** when no package directory was read. Partial checks can omit matches. Some reference entries have no detection rule. Changing the environment or leaving the catalog clears the result. Selecting a host for discovery does not redirect subsequent actions.

## From evidence to a change

For example, open **PyTorch Profiler → Explore trace example**, select **Communication** and inspect the collective. Choose **Inference** or **Post-training** under **Edit in** and select **Edit from trace**. The task starts with a numeric summary and a suggested verification plan. Attach the relevant source, review the request, then review the diff. [Code tasks and permissions](connect.md#code-experiments) describe the steps.

Tools such as Accelerate, PEFT, torchrun, CUDA Toolkit, Triton and FlashAttention can start a focused code review. Their shortcuts prepare editable instructions. Building a kernel, starting a distributed job and collecting a fresh report are separate steps. For a serving experiment, apply the change and import the new result in Code to compare with the original baseline. Check output quality separately.

The report viewers keep the current file analysis in memory. Changing viewers clears it. A Code task retains its own selected summary while open. Report viewers do not upload the original file. Native Windows offers local report analysis. Use a supported training backend for Code, managed installations and SSH.
