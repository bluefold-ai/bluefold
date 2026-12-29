# Investigate a CUDA kernel

Open **Inference → Live monitor → CUDA kernel profile**. Choose **Explore kernel example** for two simulated launches. The reduction runs near the example DRAM roof. Select the matrix multiply to see a different operation path and a compute limit. Change the traffic boundary or the reference ceilings to see how the prediction changes.

On a computer with the matching NVIDIA CLI, **Tools → Nsight** can [open a saved capture](lab-tools.md#read-a-native-profile) directly after you review the reader. The CSV workflow below also works without a local NVIDIA installation.

## Use a capture

Run the profiler on the worker that executes the model. Keep the input shapes, precision, warmup, model revision, device, clock policy and profiler options fixed across captures. Verify end-to-end timing separately with profiling disabled.

1. Use an Nsight Systems summary to find kernels with high cumulative GPU time. Launches can overlap. A summary cannot establish where one launch sits on a roofline.
2. Capture the target launch with Nsight Compute. Check supported counters with `ncu --query-metrics`. Include duration, traffic and an operation count from the table below. See the [NVIDIA CLI guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) for collecting specific metrics. Exporting a report cannot recover counters omitted during capture.
3. Export a saved report with the matching command. Copy the CSV to the computer running Loopomi and open it in the profile panel. Loopomi reads UTF-8 CSV locally, up to 16 MiB and 100,000 rows. This flow does not start a profiler or upload the capture.

```sh
nsys stats --report cuda_gpu_kern_sum --format csv --output . run.nsys-rep
ncu --import run.ncu-rep --page raw --csv --print-units base > kernels.csv
```

| Input | Supported examples |
| --- | --- |
| Time | `gpu__time_duration.sum` |
| Launch | `launch__grid_size`, `launch__block_size`, `launch__registers_per_thread` |
| DRAM | `dram__bytes.sum` or both `dram__bytes_read.sum` and `dram__bytes_write.sum` |
| L2 | `lts__t_sectors.sum`, `lts__t_sector_hit_rate.pct` |
| L1/TEX | `l1tex__t_sectors.sum`, `l1tex__t_sector_hit_rate.pct` |
| FP32 | `smsp__sass_thread_inst_executed_op_fadd_pred_on.sum`, `smsp__sass_thread_inst_executed_op_fmul_pred_on.sum`, `smsp__sass_thread_inst_executed_op_ffma_pred_on.sum` |
| FP64 | The same family with `dadd`, `dmul` and `dfma` |
| Tensor | For example, `sm__ops_path_tensor_src_bf16_dst_fp32.sum`. Dense and sparse counter variants have separate selectors. |

## Compare a kernel change

Select one Nsight Compute launch and a memory level, then choose **Edit kernel**. Leaving Live monitor stops sampling. The task keeps the selected launch in memory. The generated request uses numeric readings and the selected hypothesis. Attach the matching implementation and its caller in [Code](connect.md#code-experiments).

After applying the diff, rebuild on the GPU host, check the output against a reference and capture the candidate with the same inputs and profiler settings. In the applied task, choose **Choose candidate CSV**. Export a single launch with the same full kernel name. Loopomi rejects missing, renamed or ambiguous matches and requires positive durations. A name match alone cannot establish equivalent workloads.

Duration change is the candidate time minus the baseline time, divided by the baseline time. Negative values mean less time in that launch. Compare block and grid dimensions, registers, occupancy, cache and DRAM traffic when both captures contain them. Verify service latency separately in **Benchmark endpoints**.

## Interpret a point

Select a launch, then choose L1/TEX, L2 or DRAM. Enter a compute ceiling in TFLOP/s for that operation path and a bandwidth ceiling in decimal GB/s for that boundary. Use measured reference rates from comparable microbenchmarks or clearly documented peaks at the corresponding precision and sparsity. Check ceilings again if the report contains different GPUs. Opening a new file clears both values.

Loopomi counts scalar ADD and MUL once and FMA twice. It requires all three counters, including measured zeros. A [Tensor operation sum](https://forums.developer.nvidia.com/t/how-to-measure-flops-of-a-cuda-kernel-function-by-using-nsight-compute-on-a100-gpu/303219) counts work directly. Loopomi keeps paths separate to avoid double counting. For mixed kernels each point compares one path with all traffic at the selected boundary. Other paths may account for substantial time.

- Arithmetic intensity is the selected FLOP count divided by bytes. A sector counts 32 bytes. A direct byte sum takes precedence over sector counts and read/write pairs.
- Achieved TFLOP/s equals FLOPs divided by elapsed nanoseconds and then by 1,000. Bytes per nanosecond give GB/s.
- The roof is the lower of the compute ceiling and intensity × bandwidth / 1,000. The dashed line marks their intersection. See the [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts).

Missing counts and zero values on a log axis leave the point blank. Above the modeled ceiling, check reference units, clock state and counter coverage first. Within 70–100% of the roof, Loopomi suggests a test for whichever limit is lower. Further below, inspect stalls and launch resources. This threshold is a screening heuristic. Use **Copy kernel test plan** to record the test. Repeat one change with fixed inputs and verify correctness, kernel time and service latency before adopting it.
