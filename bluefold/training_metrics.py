"""Bounded local chart data for one run, independent of the diagnostic and agent summaries."""

import math
import re

from . import logs

# Keep distinct tags separate, even when two tools use similar labels. For example,
# TRL's completion clipping, PPO clipping and verl's response cap differ in meaning.
# Sources: huggingface.co/docs/trl/main/en/{sft,dpo,grpo}_trainer, and
# github.com/verl-project/verl/blob/main/verl/trainer/ppo/metric_utils.py
_GROUPS = {
    "Objective": {
        "loss": ("Loss", ""),
        "train_loss": ("Whole-run training loss", ""),
        "loss_mean": ("Mean loss", ""),
        "gpt_loss": ("GPT loss", ""),
        "eval gpt_loss": ("GPT loss", ""),
        "mean_token_accuracy": ("Mean token accuracy", "ratio"),
        "aux_loss": ("Auxiliary loss", ""),
    },
    "Preferences": {
        "rewards/accuracies": ("Preference accuracy", "ratio"),
        "rewards/margins": ("Preference margin", ""),
        "rewards/chosen": ("Chosen reward", ""),
        "rewards/rejected": ("Rejected reward", ""),
        "logps/chosen": ("Chosen log probability", ""),
        "logps/rejected": ("Rejected log probability", ""),
        "logits/chosen": ("Chosen logits", ""),
        "logits/rejected": ("Rejected logits", ""),
    },
    "Rewards": {
        "reward": ("Reward", ""),
        "reward/mean": ("Mean reward", ""),
        "reward_std": ("Reward standard deviation", ""),
        "frac_reward_zero_std": ("Samples with zero reward spread", "ratio"),
        "critic/score/mean": ("Mean critic score", ""),
        "critic/rewards/mean": ("Mean critic reward", ""),
        "critic/advantages/mean": ("Mean advantage", ""),
        "critic/returns/mean": ("Mean return", ""),
        "critic/values/mean": ("Mean value estimate", ""),
        "critic/vf_explained_var": ("Value function explained variance", ""),
        "objective/rlhf_reward": ("RLHF reward", ""),
    },
    "Rollouts": {
        "completions/mean_length": ("Mean completion length", "tokens"),
        "completions/min_length": ("Shortest completion", "tokens"),
        "completions/max_length": ("Longest completion", "tokens"),
        "completions/mean_terminated_length": ("Mean terminated completion length", "tokens"),
        "completions/clipped_ratio": ("Truncated completions", "ratio"),
        "response_length/mean": ("Mean response length", "tokens"),
        "response_length/clip_ratio": ("Responses at the length cap", "ratio"),
        "response/aborted_ratio": ("Aborted responses", "ratio"),
        "prompt_length/mean": ("Mean prompt length", "tokens"),
        "prompt_length/clip_ratio": ("Prompts at the length cap", "ratio"),
        "tools/call_frequency": ("Tool calls per completion", "calls"),
        "tools/failure_frequency": ("Failed tool calls", "ratio"),
    },
    "Policy": {
        "kl": ("Reported KL", ""),
        "actor/kl": ("Actor KL", ""),
        "objective/kl": ("Objective KL", ""),
        "entropy": ("Entropy", ""),
        "actor/entropy": ("Actor entropy", ""),
        "objective/entropy": ("Objective entropy", ""),
        "policy_loss": ("Policy loss", ""),
        "actor/pg_loss": ("Actor policy gradient loss", ""),
        "actor/pg_clipfrac": ("Actor policy clipping", "ratio"),
        "clip_ratio/region_mean": ("Policy clipping", "ratio"),
        "clip_ratio/low_mean": ("Lower policy clipping", "ratio"),
        "clip_ratio/high_mean": ("Upper policy clipping", "ratio"),
        "sampling/sampling_logp_difference/mean": ("Mean sampling log probability difference", ""),
        "sampling/importance_sampling_ratio/mean": ("Mean importance weight", ""),
    },
    "Optimization": {
        "learning_rate": ("Learning rate", ""),
        "grad_norm": ("Gradient norm", ""),
        "actor/grad_norm": ("Actor gradient norm", ""),
        "actor/lr": ("Actor learning rate", ""),
        "epoch": ("Epoch", ""),
        "global_batch_size": ("Global batch size", "samples"),
        "loss_scale": ("Loss scale", ""),
        "skipped_steps": ("Skipped steps to date", "steps"),
        "skipped_iterations": ("Skipped iterations in interval", "steps"),
        "nan_iterations": ("NaN iterations in interval", "steps"),
    },
    "Throughput": {
        "num_tokens": ("Tokens processed", "tokens"),
        "num_input_tokens_seen": ("Input tokens seen", "tokens"),
        "tokens": ("Tokens seen", "tokens"),
        "tokens_per_second": ("Token throughput", "tok/s"),
        "train_tokens_per_second": ("Training throughput", "tok/s"),
        "samples_per_second": ("Samples per second", "samples/s"),
        "running_samples_per_second": ("Running sample rate", "samples/s"),
        "tflops_per_gpu": ("Compute per GPU", "TFLOP/s/GPU"),
        "consumed_samples": ("Samples consumed", "samples"),
        "train_samples_per_second": ("Training samples per second", "samples/s"),
        "step_time": ("Step time", "s"),
        "step_time_ms": ("Step time", "ms"),
        "timing_s/communication": ("Communication time", "s"),
        "communication_time_ms": ("Communication time", "ms"),
        "timing_s/data": ("Data wait", "s"),
        "data_time_ms": ("Data wait", "ms"),
        "elapsed_seconds": ("Elapsed time", "s"),
        "perf/total_num_tokens": ("Batch tokens", "tokens"),
        "perf/time_per_step": ("Time per step", "s"),
        "perf/throughput": ("Throughput per GPU", "tok/s/GPU"),
        "timing_s/step": ("Step duration", "s"),
        "timing_s/gen": ("Generation time", "s"),
        "timing_s/update_actor": ("Actor update time", "s"),
        "timing_s/update_critic": ("Critic update time", "s"),
    },
    "Resources": {
        "memory": ("Memory", "GiB"),
        "allocated_gib": ("Allocator memory", "GiB"),
        "watts_per_gpu": ("Average power per GPU", "W/GPU"),
        "joules_per_iteration_per_gpu": ("Energy per GPU", "J/iter/GPU"),
        "gpu/memory_gib": ("GPU memory", "GiB"),
        "gpu/memory_total_gib": ("GPU capacity", "GiB"),
        "gpu/memory_used_mib": ("GPU memory", "MiB"),
        "gpu/memory_total_mib": ("GPU capacity", "MiB"),
        "gpu/memory_used_pct": ("GPU memory used", "%"),
        "gpu/memory_usage": ("GPU memory used", "ratio"),
        "gpu/utilization_pct": ("GPU busy", "%"),
        "gpu/memory_busy_pct": ("Memory controller busy", "%"),
        "gpu/power_w": ("GPU power", "W"),
        "gpu/temperature_c": ("GPU temperature", "°C"),
        "gpu/sm_clock_mhz": ("SM clock", "MHz"),
        "gpu/sample_age_s": ("GPU sample age", "s"),
        "system/memory_gib": ("System memory", "GiB"),
        # verl/workers/engine_workers.py divides byte counts by 1024**3.
        "perf/max_memory_allocated_gb": ("Peak allocated memory", "GiB"),
        "perf/max_memory_reserved_gb": ("Peak reserved memory", "GiB"),
        "perf/cpu_memory_used_gb": ("Host memory used", "GiB"),
    },
}
_TAGS = {tag: (group, label, unit) for group, fields in _GROUPS.items() for tag, (label, unit) in fields.items()}
_ALIASES = {
    "gpu_utilization_pct": "gpu/utilization_pct", "gpu_utilization_percent": "gpu/utilization_pct",
    "gpu/utilization_percent": "gpu/utilization_pct", "gpu/memory_used_gib": "gpu/memory_gib",
    "gpu_memory_used_gib": "gpu/memory_gib", "gpu_memory_total_gib": "gpu/memory_total_gib",
    "gpu_memory_used_mib": "gpu/memory_used_mib", "gpu_memory_total_mib": "gpu/memory_total_mib",
    "gpu_memory_used_pct": "gpu/memory_used_pct", "gpu_memory_percent": "gpu/memory_used_pct",
    "gpu_power_w": "gpu/power_w", "gpu_temperature_c": "gpu/temperature_c",
    "communication_time_s": "timing_s/communication", "timing_s/comm": "timing_s/communication",
    "data_time_s": "timing_s/data", "step_time_s": "step_time", "tokens_per_sec": "tokens_per_second",
    "lr": "learning_rate", "learningrate": "learning_rate",
    "gradnorm": "grad_norm", "seconds": "elapsed_seconds", "computer/memory_gib": "system/memory_gib",
    "rewards/margin": "rewards/margins", "rewards/accuracy": "rewards/accuracies", "reward_mean": "reward/mean",
    "rewardmargin": "rewards/margins", "rewardaccuracy": "rewards/accuracies",
    "zerorewardspread": "frac_reward_zero_std", "completiontruncation": "completions/clipped_ratio",
    "responseatlimit": "response_length/clip_ratio",
}


def _field(key):
    if key in ("evalloss", "validation/val_loss", "eval_metrics/eval_loss"):
        return "validate", "loss"
    for prefix in ("eval/", "eval_", "validation/", "val/", "val_"):
        if key.startswith(prefix):
            name = key[len(prefix):]
            return "validate", None if name.startswith("train_") else name
    for prefix in ("train/", "training/"):
        if key.startswith(prefix):
            return "train", key[len(prefix):]
    return "train", key


def _values(points, name, unit):
    """Use the last reading at each step. Do not invent percentages from mixed units."""
    nonnegative = bool(unit) or name.endswith("/std") or name in ("reward_std", "epoch", "grad_norm", "actor/grad_norm", "learning_rate", "actor/lr")
    by_step = {}
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        step, value = point[:2]
        if type(step) not in (float, int) or not 0 <= step < 2**53 or int(step) != step:
            continue
        try:
            number = float(value) if type(value) in (float, int, str) else math.nan
        except (ValueError, OverflowError):
            number = math.nan
        if (not math.isfinite(number) or unit == "ratio" and not 0 <= number <= 1
                or unit == "%" and number > 100 or nonnegative and number < 0):
            by_step.pop(step, None)
        else:
            by_step[int(step)] = number
    return sorted(by_step.items())


def field(source, *, named=False):
    if not isinstance(source, str) or not source.isascii():
        return None
    phase, name = _field(source.strip().lower())
    name = _ALIASES.get(name, name)
    spec = _TAGS.get(name)
    if named and name in {"accuracy", "precision", "recall", "f1"}:
        # Tracker exports commonly include checkpoint classification scores.
        spec = ("Objective", name.capitalize(), "ratio")
    if named and name and (match := re.fullmatch(r"rewards/([a-z0-9_.-]{1,64})/(mean|std)", name)):
        stat = "mean" if match[2] == "mean" else "standard deviation"
        spec = ("Rewards", f"{match[1]} reward {stat}", "")
    if spec:
        return phase, name, spec


def readings(series, *, named=False):
    """Share validated full-resolution readings between the explorer and Keep as a run."""
    for source, points in series.items():
        info = field(source, named=named)
        if not info or not isinstance(points, (tuple, list)):
            continue
        phase, name, spec = info
        if values := _values(points, name, spec[2]):
            yield source.strip(), phase, name, spec, values


def extra_readings(series):
    """Keep the original tag except where logs.as_rows already selected a canonical field."""
    for source, phase, name, _, values in readings(series):
        if name in ("loss", "gpt_loss", "eval gpt_loss", "loss_mean"):
            continue
        if phase == "train" and name in ("learning_rate", "grad_norm"):
            continue
        yield source, values


def metric_series(series, *, named=False):
    """Allowlisted scalar sources only. Keep run summaries separate from per-step traces."""
    return chart_series(readings(series, named=named))


def chart_series(validated):
    result = {}
    for source, phase, _, (group, label, unit), values in validated:
        key = source.lower()
        result[key] = dict(key=key, label=label, source=source, group=group, phase=phase, unit=unit,
                           count=len(values), firstStep=values[0][0], first=values[0][1], lastStep=values[-1][0],
                           last=values[-1][1], min=min(v for _, v in values), max=max(v for _, v in values),
                           points=[list(p) for p in logs.fewer(values, most=120)])
        # Chart downsampling moves interior steps on each refresh. Window
        # comparisons need a small, contiguous tail of actual readings.
        if len(values) > 120:
            result[key]["recent"] = [list(p) for p in values[-32:]]
    return list(result.values())
