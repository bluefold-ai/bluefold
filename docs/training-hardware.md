# Post-training hardware

Open **Post-training → Analyze training** and choose a log folder or file. **Training hardware** also appears in a saved run, including a remote job's local progress mirror. The panel uses the recorded training steps. Opening it never launches a trainer, starts an SSH connection or polls a device.

Choose a reading to inspect its history, range and exact steps. **Explore metrics** shows source tags. **Ask my agent** previews a summary of the training measurements and local hypothesis for approval. The hardware portion contains numeric values, units, optimizer steps and static labels. It excludes device identifiers and raw log contents.

## Record evidence

For a simple JSONL log, write one row per step. This example shows a single observation.

```json
{"step":12,"loss":0.86,"gpu/utilization_pct":82,"gpu/memory_gib":15.4,"gpu/memory_total_gib":24,"gpu/power_w":160,"step_time":0.52,"timing_s/data":0.04,"timing_s/communication":0.08,"tokens_per_second":3072}
```

The reader accepts training tags with or without a `train/` prefix. It keeps validation and test data out of hardware decisions.

| Measurement | Examples | Interpretation |
| --- | --- | --- |
| GPU activity | `gpu/utilization_pct`, `gpu_utilization_percent`, `gpu/memory_busy_pct` | Busy time in percent, separate from occupancy and memory capacity |
| Visible memory | `gpu/memory_gib`, `gpu/memory_total_gib`, `gpu/memory_used_mib`, `gpu/memory_total_mib` | MiB values are divided by 1024 for the panel |
| VRAM use | `gpu/memory_used_pct`, `gpu/memory_usage` | Percent or fraction respectively. Can also be derived from used and total memory at identical steps |
| Allocator peaks | `perf/max_memory_allocated_gb`, `perf/max_memory_reserved_gb` | Separate verl peaks in GiB |
| GPU sensors | `gpu/power_w`, `gpu/temperature_c`, `gpu/sm_clock_mhz` | Watts, degrees Celsius and MHz |
| Processing rate | `tokens_per_second`, `perf/throughput`, `samples_per_second` | Tokens/s, tokens/s/GPU and samples/s stay separate |
| Timing | `step_time`, `timing_s/step`, `timing_s/data`, `timing_s/communication` | Seconds. Explicit `step_time_ms`, `data_time_ms` and `communication_time_ms` are also accepted |

For [Trackio 0.45.1](https://github.com/gradio-app/trackio/blob/trackio%400.45.1/trackio/gpu.py), Loopomi reads available GPU samples from the local SQLite system metrics table. Automatic collection depends on the trainer environment, NVML and the optional `nvidia-ml-py` package. Some pinned environments do not include it. Each sample is attached once to a subsequent training loss record within ten seconds in the same run. Inspect **Sample age** to see the offset. Multi-device readings are omitted from this single-device mapping. Hardware counters can include unrelated processes.

## Check one change

Checks use six to twelve matching steps through the latest observed step. Compare the medians of equal halves. Each recent reading must support the corresponding pattern. These thresholds are screening rules.

- VRAM use of at least 92% suggests a smaller batch trial. Check for other processes and reserved memory first.
- Communication or input time of at least 30% of step time, alongside a 20% increase in step time, suggests a targeted synchronization or loader test. Timers can overlap.
- A rate drop of at least 20% while GPU activity and memory use stay at or below 50% suggests testing a larger batch. Check for input starvation first.

When a supported setting is known, **Review trial** can prepare a batch change for eligible local jobs. The draft needs approval and stays unstarted. A failure or quality warning takes precedence. With external logs, copy the experiment and run it in the trainer. Compare equal token budgets, sequence lengths, device conditions and practice answers. Changing batch size at a fixed step limit also changes the number of examples seen. Do not claim a gain from faster steps alone.
