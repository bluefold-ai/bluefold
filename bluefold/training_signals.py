"""Read one run's progress without a provider, test answers or training examples."""

import math

from . import logs, plan

# Use one series per metric. A trainer can report a whole-run mean (train_loss)
# alongside the per-step loss. Mixing those would create a fictitious last step.
_METRICS = {
    "loss": ("Training loss", logs.LOSS, min),
    "evalLoss": ("Validation loss", (*logs.CHECK, "eval_metrics/eval_loss"), min),
    "rewardMargin": ("Preference margin", ("rewards/margins", "train/rewards/margins", "rewards/margin"), max),
    "rewardAccuracy": ("Preference accuracy", ("rewards/accuracies", "train/rewards/accuracies", "rewards/accuracy"), max),
    "reward": ("Reward", ("train/reward", "reward/mean", "reward_mean", "critic/rewards/mean", "objective/rlhf_reward"), max),
    "zeroRewardSpread": ("Samples with zero reward spread", ("train/frac_reward_zero_std", "frac_reward_zero_std"), None),
    "completionTruncation": ("Truncated completions", ("train/completions/clipped_ratio", "completions/clipped_ratio"), None),
    "responseAtLimit": ("Responses at the length cap", ("train/response_length/clip_ratio", "response_length/clip_ratio"), None),
    "kl": ("Reported KL", ("train/kl", "objective/kl", "actor/kl"), None),
    "entropy": ("Entropy", ("train/entropy", "objective/entropy", "actor/entropy"), None),
    "learningRate": ("Learning rate", logs.RATE, None),
    "gradNorm": ("Gradient norm", logs.NORM, None),
    "tokens": ("Tokens seen", ("train/num_input_tokens_seen", "num_input_tokens_seen"), None),
    "seconds": ("Elapsed seconds", ("elapsed_seconds",), None),
    "memory": ("Memory (GiB)", ("gpu/memory_gib", "system/memory_gib"), None),
}
_QUALITY = ("loss", "rewardMargin", "rewardAccuracy", "reward")

# Loopomi review heuristics for the last three logged steps of each series.
# TRL's zero-spread statistic depends on reward normalization. Its completion
# metric checks termination, while verl measures equality to the length cap.
_ROLLOUT = {
    "zeroRewardSpread": (
        0.80, "reward_no_spread", "Most samples show zero reward spread",
        "Check whether rewards are normalized per prompt or across the batch. Compare several completions for the same "
        "prompt and inspect each reward component for ties or missing scores.",
    ),
    "completionTruncation": (
        0.20, "completion_truncation", "Completions are repeatedly truncated",
        "Inspect the last tokens and stop conditions. Compare the same prompts with a larger completion budget and "
        "check task accuracy and token use.",
    ),
    "responseAtLimit": (
        0.20, "response_at_limit", "Responses repeatedly reach the length cap",
        "Inspect finish reasons and final tokens before changing the response limit. An answer can finish naturally at the cap.",
    ),
}


def _points(series):
    """Sort by step, keeping the last report of duplicates just as logs.clean does."""
    tags = {key.strip().lower(): points for key, points in series.items() if isinstance(key, str)}
    known, bad, latest = {}, {}, None
    for key, (_, aliases, _) in _METRICS.items():
        for name in (*aliases, key.lower()):
            if not isinstance(tags.get(name), (list, tuple)):
                continue
            values = {}
            for point in tags[name]:
                if not isinstance(point, (tuple, list)) or len(point) < 2:
                    continue
                step, value = point[:2]
                if type(step) not in (float, int) or not 0 <= step < 2**53 or int(step) != step:
                    continue
                try:
                    number = float(value) if type(value) in (int, float, str) else None
                except (ValueError, OverflowError):
                    number = None
                if number is not None:
                    values[int(step)] = number
                elif key in _ROLLOUT:
                    values[int(step)] = math.nan
            if not values:
                continue
            if key in _ROLLOUT:
                # Never connect a trend across invalid readings or mixed percentage/fraction units.
                last_bad = max((s for s, value in values.items() if not 0 <= value <= 1), default=-1)
                if last_bad >= 0:
                    values = {s: value for s, value in values.items() if s > last_bad}
                    if not values:
                        break
            latest = max(max(values), latest or 0)
            if invalid := [step for step, value in values.items() if not math.isfinite(value)]:
                bad[key] = min(invalid)
            if valid := {s: values[s] for s in sorted(values) if math.isfinite(values[s])}:
                known[key] = valid
            break
    return known, bad, latest


def _summary(key, points):
    label, _, pick = _METRICS[key]
    first, last = next(iter(points)), next(reversed(points))
    best = pick(points, key=points.get) if pick else None
    return dict(key=key, label=label, firstStep=first, first=points[first], lastStep=last, last=points[last],
                count=len(points), bestStep=best, best=points.get(best))


def _finding(code, level, stage, title, detail, action, change=None):
    return dict(code=code, level=level, stage=stage, title=title, detail=detail, action=action, change=change)


def _setting(settings, key, limit):
    n = settings.get(key)
    return n if type(n) is int and 0 < n <= limit else None


def _failure(ended, bad, settings, step):
    if ended == "out_of_memory":
        batch = _setting(settings, "batch", 4096)
        return _finding(ended, "critical", "train", "Training ran out of memory",
                        "The trainer reported an out-of-memory stop." + (f" Batch size was {batch}." if batch else ""),
                        "Try a smaller batch on the same hardware." if batch and batch > 1 else "Review peak memory and the longest examples before retrying.",
                        {"batch": batch // 2} if batch and batch > 1 else None)
    if ended == "not_a_number" or bad:
        key = min(bad, key=bad.get) if bad else None
        detail = f"{_METRICS[key][0]} was non-finite at step {bad[key]}." if key else "The trainer reported a non-finite loss."
        rate = settings.get("learningRate")
        # Never use a decayed rate from the log as the configured starting rate.
        trial = None
        if ended == "not_a_number" and type(rate) in (int, float) and 0 < rate <= 1 and rate / 4 > 0:
            trial = {"learningRate": plan.tidy(rate / 4)}
        return _finding("not_a_number", "critical", "validate" if key == "evalLoss" else "train",
                        "A metric is not finite", detail,
                        "Check the inputs and precision. Try a lower initial learning rate in a short rerun." if trial else
                        "Check the source log, inputs and numerical precision before comparing runs.", trial)
    if ended == "time_limit":
        limit = _setting(settings, "maxSteps", 10_000_000)
        stopped = step is not None and limit and 0 < step < limit
        return _finding(ended, "warning", "train", "The run reached its time limit",
                        f"Recorded step {step} of {limit} before the time limit." if stopped else "The trainer stopped at the configured time limit.",
                        "Try a shorter run with time left for validation." if stopped else "Check how much time went to setup and validation.",
                        {"maxSteps": min(step, limit // 2)} if stopped else None)


def _validation(points, latest, settings, ended):
    checks = points.get("evalLoss")
    if not checks:
        if latest is not None:
            yield _finding("validation_missing", "info", "validate", "No validation loss yet",
                           f"Training metrics reach step {latest}. This log contains no validation loss.",
                           "Compare generated answers on a fixed practice set or log validation loss alongside training.")
        return
    last = next(reversed(checks))
    best = min(checks, key=checks.get)
    low, current = checks[best], checks[last]
    behind = latest is not None and latest > last
    if behind:
        yield _finding("validation_behind", "info", "validate", "Validation trails training",
                       f"The last validation loss was {current:.5g} at step {last}. Training metrics reach step {latest}.",
                       "Wait for a validation check at the latest step before comparing the end of the run.")
    elif len(checks) == 1:
        yield _finding("validation_single", "info", "validate", "Only one validation check",
                       f"Validation loss was {current:.5g} at step {last}.",
                       "Measure the same practice set at another step to see a trend.")

    if best == last or current <= low + abs(low) * plan.CLEAR:
        return
    training = points.get("loss", {})
    detail = f"Validation loss rose from {low:.5g} at step {best} to {current:.5g} at step {last}."
    if best in training and last in training and training[last] < training[best]:
        detail += f" Training loss fell from {training[best]:.5g} to {training[last]:.5g} over those steps."
    # A single noisy check, an unfinished run or a baseline at step 0 cannot
    # justify a shorter training budget. Use the existing planner's noise band.
    limit = _setting(settings, "maxSteps", 10_000_000)
    previous = list(checks)[-2]
    tail = [value for step, value in checks.items() if step >= min(previous, plan.NEAR * last)]
    shorter = (not behind and best > 0 and min(tail) > low + abs(low) * plan.CLEAR
               and limit == last and ended in (None, "done"))
    yield _finding("validation_rise", "warning", "validate", "Validation loss rose after its low", detail,
                   f"Compare step {best} with step {last} on the same practice examples before deciding how long to train.",
                   {"maxSteps": best} if shorter else None)


def _rollouts(points):
    for key, (threshold, code, title, action) in _ROLLOUT.items():
        values = points.get(key, {})
        if len(values) < 3:
            continue
        steps = list(values)[-3:]
        if all(values[step] >= threshold for step in steps):
            readings = ", ".join(f"{values[step]:.1%} at step {step}" for step in steps)
            detail = f"{_METRICS[key][0]} reached the {threshold:.0%} review threshold in three consecutive reports ({readings})."
            yield _finding(code, "warning", "train", title, detail, action)


def _objective(points, method):
    if method in ("DPO", "ORPO", "IPO", "KTO", "CPO", "RM", None):
        for key, boundary, code in (("rewardMargin", 0, "preference_margin"), ("rewardAccuracy", 0.5, "preference_accuracy")):
            if key not in points:
                continue
            step, value = next(reversed(points[key].items()))
            if value > boundary or (key == "rewardAccuracy" and any(not 0 <= v <= 1 for v in points[key].values())):
                continue
            yield _finding(code, "warning", "train", f"{_METRICS[key][0]} is low",
                           f"{_METRICS[key][0]} was {value:.5g} at step {step}.",
                           "Inspect a sample of preferred and rejected completions for reversed labels, duplicates or truncation.")
            break
    if method not in ("GRPO", "PPO", "RLOO", "RL", "RLHF", None) or "reward" not in points:
        return
    reward = points["reward"]
    if len(reward) < 2:
        return
    first, last = next(iter(reward)), next(reversed(reward))
    detail = f"Reward moved from {reward[first]:.5g} at step {first} to {reward[last]:.5g} at step {last}."
    kl = points.get("kl", {})
    entropy = points.get("entropy", {})
    if first in kl and last in kl and kl[last] > kl[first] and reward[last] <= reward[first]:
        yield _finding("reward_drift", "warning", "train", "KL rose without a reward gain",
                       detail + f" Reported KL rose from {kl[first]:.5g} to {kl[last]:.5g} over those steps.",
                       "Compare responses to the same prompts and review the KL penalty and reward components.")
    elif first in entropy and last in entropy and entropy[last] < entropy[first] and reward[last] <= reward[first]:
        yield _finding("entropy_drop", "warning", "train", "Entropy fell without a reward gain",
                       detail + f" Entropy fell from {entropy[first]:.5g} to {entropy[last]:.5g} over those steps.",
                       "Compare multiple completions for each prompt and check whether useful alternatives disappeared.")
    else:
        yield _finding("reward_change", "info", "verify", "Check reward against task results", detail,
                       "Compare generated answers against a fixed rubric. Check for shortcuts that increase reward without solving the task.")


def analyze(series, method=None, settings=None, ended_by=None):
    """Return aggregate signals and at most one proposed change. Never launch a run."""
    settings = settings or {}
    points, bad, step = _points(series)
    metrics = [_summary(key, values) for key, values in points.items()]
    latest = max((m["lastStep"] for m in metrics if m["key"] in _QUALITY), default=None)
    if failure := _failure(ended_by, bad, settings, latest):
        findings = [failure]
    else:
        findings = list(_validation(points, latest, settings, ended_by))
        findings.extend(_rollouts(points))
        findings.extend(_objective(points, method.strip().upper() if isinstance(method, str) else None))
        findings.sort(key=lambda f: f["level"] == "info")
    return dict(metrics=metrics, findings=findings, step=step)
