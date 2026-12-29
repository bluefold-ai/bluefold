# Watch DeepSpeed and Megatron-LM console logs

Open **Watch** and enter the path to a local `.log` or `.txt` file containing trainer output.
A growing capture works too. Loopomi rereads changed files on the next refresh.
You can use a local copy of a remote job's log. Opening it starts no trainer or SSH session.

For a folder, use names such as `train.log`, `training.txt`, `megatron-lm.log`, `deepspeed-rank0.log`
or `stdout.log`. Other filenames can be opened directly. Folder discovery skips hidden and
linked files. Multiple captures and structured logs in the same folder stay separate.
Choose the run to analyze in **Watch**. For the most reliable comparison, save one job
per capture, including the same logging intervals and rank selection.

## DeepSpeed

The following synthetic example combines an optimizer progress record, a speed report
and a pipeline training summary at the same optimizer step.

```text
[Rank 0] step=12, skipped=0, lr=[2e-5], mom=[(0.9, 0.95)]
epoch=0/micro_step=96/global_step=12, RunningAvgSamplesPerSec=31.2, CurrSamplesPerSec=32.0, MemAllocated=4.25GB, MaxMemAllocated=5.33GB
steps: 12 loss: 1.5000 iter time (s): 0.250 samples/sec: 32.000
```

- [Engine progress](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/engine.py) supplies skipped steps and the learning rate when all parameter groups agree.
- The [throughput timer](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/utils/timer.py) uses the global step. Current and running sample rates have separate charts. The timer prints GB after dividing bytes by 1024³, so allocator measurements appear in GiB.
- The [pipeline engine](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/pipe/engine.py) supplies training loss, seconds per iteration and samples per second. A speed report alone has no loss. You can watch it, but **Keep as a run** needs a loss series.

## Megatron-LM

These synthetic records show a training interval and a validation check.

```text
iteration 12/100 | consumed samples: 96 | elapsed time per iteration (ms): 250.0 | throughput per GPU (TFLOP/s/GPU): 142.3 | learning rate: 2.0E-5 | global batch size: 8 | lm loss: 1.45 | grad norm: 0.8 |
validation loss at iteration 12 | lm loss value: 1.55 | lm loss PPL: 4.71 |
```

**Explore metrics** preserves the [trainer's units](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/training.py).
**Training hardware** shows 0.25 seconds per step for the 250 ms record.
Compute per GPU is measured in TFLOP/s/GPU. No token rate is inferred.
When printed, the interval can also include loss scale, skipped or NaN iterations,
per-GPU power and energy. Test-set summaries are excluded.

## Reading limits

Only recognized fields with an explicit step are used. A console line over 32 KiB is skipped.
If two reports disagree on a value for the same metric and step, that point is omitted.
Identical duplicates count once. Explicit NaN loss or gradient values can trigger a diagnostic
and stay out of the charts. Keep the original output for rank-specific details and custom metrics.
