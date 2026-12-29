# NCCL Tests

In Inference or Post-training, open **Tools → NCCL Tests**. **Explore NCCL example** shows a simulated four-size sweep. Select a message size to compare the out-of-place and in-place measurements from that row.

## Read a real run

Save standard text output from [NVIDIA NCCL Tests](https://github.com/NVIDIA/nccl-tests) on the GPU host. Copy the report to this computer and select **Choose report**. The importer reads one UTF-8 `.txt` or `.log` file locally, up to 2 MiB and 4,096 rows. It never connects to a host or launches a benchmark.

Include the standard column header. Loopomi supports [the paired output format](https://github.com/NVIDIA/nccl-tests/blob/master/src/util.cu) with time in microseconds and bandwidth in GB/s. Use the default table without timestamps, CPU timing, tuning columns, per-iteration statistics or interleaved debug output. Each line can contain up to 16,384 characters.

```text
# out-of-place in-place
# size count type redop root time algbw busbw #wrong time algbw busbw #wrong
# (B) (elements) (us) (GB/s) (GB/s) (us) (GB/s) (GB/s)
1048576 262144 float sum -1 50 20.97 31.46 0 40 26.21 39.32 0
```

This illustrative row measures the in-place operation at 40 µs, 20% shorter than the out-of-place operation at 50 µs. A dash means the percentage has no usable baseline. Readings use the precision printed in the report.

## Decide what to test

1. Check **Validation** in both placements. A positive `#wrong` reports incorrect elements. `N/A` means unchecked. If you see a mismatch or run warning, inspect the original log and resolve it before tuning. A table can contain partial results even when the test failed.
2. Match message size, data type, reduction and root to your workload. **Algorithm** is the collective’s effective bandwidth. **Bus** applies a factor based on the collective and rank count, as described in [NVIDIA’s performance guide](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md). It cannot establish which physical links carried data.
3. Compare like-for-like runs with the same collective, rank mapping, devices, warmup and iteration count. Verify whether the collective actually blocks work in a [profiler trace](torch-profile.md). In-place execution reuses buffer storage, so check the workload’s aliasing and synchronization requirements before changing code.

Where Code is available, **Edit collective test** starts an editable request with the selected row’s numeric measurements and a validation plan. The original log, device names, hostnames and free-text fields stay out of the request. Review the selected source files and [approval steps](connect.md#edit-code-with-an-agent) before sending anything.
