"""Two separate questions: how did the process end, and what happened to the loss on the practice rows?"""

import re
from collections import deque
from statistics import mean, median

from . import Problem

ENOUGH = 30  # practice answers
TEXT = {"down": "practice loss went down", "not_down": "practice loss did not go down", "unknown": "cannot tell yet"}
SAME = 0.001  # a smaller change than this share of the loss is no change
CLEAR = 0.02  # a drop has to be at least this share of the loss


def practice(rows, running=False):
    """Compare the loss on the practice rows before the first step and after the last one.

    This says what was measured. It does not say that the model is better.
    """
    checks = [(r["step"], r["evalLoss"]) for r in rows if "evalLoss" in r]
    last = max((r["step"] for r in rows), default=0)
    before = next((v for s, v in checks if s == 0), None)
    after = checks[-1][1] if checks and checks[-1][0] == last and last > 0 and not running else None

    def result(value, why):
        return dict(practiceLoss=value, practiceLossBefore=before, practiceLossAfter=after, practiceLossWhy=why)

    if bad_step(rows) is not None:
        return result("unknown", "The loss is not a number.")
    if running:
        return result("unknown", "Still training.")
    if before is None:
        return result("unknown", "There is no practice loss from before the first step.")
    if after is None:
        return result("unknown", "There is no practice loss from after the last step.")
    drop = (before - after) / before if before else 0
    text = f"From {before:.4g} to {after:.4g}."
    if drop < SAME:
        return result("not_down", text)
    if drop < CLEAR:
        return result("unknown", f"{text} A drop under {CLEAR:.0%} is too small to count.")
    return result("down", text)


def warnings(rows):
    """Practice loss up three checks in a row while training loss falls: the model is memorising."""
    checks = [(r["step"], r["evalLoss"]) for r in rows if r.get("evalLoss") is not None]
    train = [(r["step"], r["loss"]) for r in rows if r.get("loss") is not None]
    for a, b, c, d in zip(checks, checks[1:], checks[2:], checks[3:], strict=False):
        if a[1] < b[1] < c[1] < d[1]:
            spans = [[v for s, v in train if x[0] < s <= y[0]] for x, y in ((a, b), (b, c), (c, d))]
            if all(spans) and mean(spans[0]) > mean(spans[-1]):
                return [f"Practice loss rose three checks in a row up to step {d[0]} while training loss fell. The model may be memorising."]
    return []


def too_long(left, passed, limit):
    """A sentence if the run will not be ready within its limit (in minutes)."""
    if left is None or not limit or passed + left <= limit * 60:
        return []
    say = lambda s: f"{round(s)} seconds" if s < 55 else "1 minute" if s < 90 else f"{round(s / 60)} minutes"  # noqa: E731
    if left <= limit * 60:  # it would fit, had it started just now
        return [f"About {say(left)} left, but the time limit is reached in {say(max(0, limit * 60 - passed))}."]
    return [f"About {say(left)} left, but the limit is {format(limit, 'g') if limit >= 1 and left >= 90 else say(limit * 60)}."]


def bad_step(rows):
    for r in rows:
        if {"loss", "evalLoss"} & set(r.get("notANumber", [])):
            return r["step"]
    return None


def step_seconds(rows):
    """Usual time for one step, or None. Trackio writes twice a second, so quick steps come in groups that share one moment.
    Only the last step of each moment counts."""
    last = {r["seconds"]: r["step"] for r in rows if "loss" in r and "seconds" in r}
    marks = [(s, t) for t, s in last.items()][-50:]
    gaps = [(t2 - t1) / (s2 - s1) for (s1, t1), (s2, t2) in zip(marks, marks[1:], strict=False) if s2 > s1]
    return (median(gaps) if gaps else None) or None


def seconds_left(rows, checks, total, every):
    """A rough guess, once there have been a few steps. Practice checks take time as well."""
    steps = [r["step"] for r in rows if "loss" in r]
    usual = step_seconds(rows)
    if len(steps) < 5 or usual is None:
        return None
    planned = 1 + total // every + (total % every > 0)
    left = max(0, planned - len(checks)) * (mean(checks) if checks else 0)
    return round((total - max(steps)) * usual + left)


def patience(rows, checks, limits):
    """How long without a new step is still normal. A practice check is not a step, so its own time is allowed."""
    usual = step_seconds(rows)
    if usual is None:
        return max(limits["startSeconds"], limits["stallSeconds"])
    return max(limits["stallSeconds"], limits["stallFactor"] * usual, 3 * max(checks, default=0))


STARTS = re.compile(r"The training starts\.|(Checked: training and answering show the model the same text\..*)")
ENDS = re.compile(r"The training ended with exit code \d+\.")
ANSWERED = re.compile(r"answered [\d,]+ / [\d,]+|Measuring the time of one answer\.")
BAR = re.compile(r"\d%\|")
TRL = re.compile(r"subprocess\.CalledProcessError: .*trl/scripts/")  # the last line `trl` prints when its training failed


def training_log(path, count=400):
    """The last lines of the training itself. The same file also holds the answers given before and after it.

    run.sh marks where the training begins and ends. Jobs made before version 0.6.4 have no such marks. There it begins after
    the check, and ends with the last line of `trl` or before the first answer.
    """
    kept, checked, over = deque(maxlen=count), False, False
    try:
        with open(path, "rb") as f:
            for line in f:
                text = line.decode(errors="replace").rstrip("\r\n").rsplit("\r", 1)[-1].rstrip()[:500]
                if found := STARTS.fullmatch(text):
                    kept.clear()
                    checked, over = bool(found[1]), False
                elif over or not text.strip():
                    continue
                elif ENDS.fullmatch(text) or checked and ANSWERED.fullmatch(text):
                    over = True
                else:
                    kept.append(text)
                    over = bool(TRL.match(text))
    except FileNotFoundError:
        return []
    if checked or over:
        return list(kept)
    return [r for r in kept if not ANSWERED.fullmatch(r) and not BAR.search(r)]  # the check itself failed


# "MPS backend out of memory" and "CUDA out of memory" are PyTorch's own words. The other two are Metal's, when the whole Mac has none left.
NO_MEMORY = re.compile(r"MPS backend out of memory|Insufficient Memory|ErrorOutOfMemory|(CUDA out of memory)")


def no_memory(text):
    """A Problem if the graphics chip was full, otherwise None."""
    if found := NO_MEMORY.search(text):
        return Problem(f"The graphics {'card' if found[1] else 'chip'} ran out of memory", "out_of_memory", detail=text[found.start() :][:1500])
    return None


def why_failed(code, log):
    """(why, for the program; one sentence)"""
    if code is None:
        return "disappeared", "The training process disappeared without an exit code. The computer restarted, or something ended the run from outside."
    text = "\n".join(log)
    killed = re.search(r"died with <Signals\.(\w+)", text)  # Python's subprocess, used by `trl`
    if killed or code in (-9, 137):
        name = killed[1] if killed else "SIGKILL"
        hint = " This can happen when the computer runs out of memory." if name == "SIGKILL" else ""
        return "killed", f"The training process was killed ({name}).{hint}"
    if code < 0 or code > 128:
        return "killed", f"The training process was ended by signal {-code if code < 0 else code - 128}."
    # `trl` prints an error of its own after the real one, and it is long.
    near = log if any("CalledProcessError" in r for r in log[-15:]) else log[-15:]
    found = [r for r in near if re.match(r"[\w.]*(Error|Exception|Interrupt)\b", r) and "CalledProcessError" not in r]
    if found:
        return "tool_failed", found[-1][:300]
    last = next((r[:300] for r in reversed(log) if not BAR.search(r)), "The tool stopped")
    return "tool_failed", last if last.endswith(".") else f"{last} (exit code {code})"


def ended(rows, code, total, adapter, log, stopped=None, limit=None):
    """(state, why, reason). `stopped` is None, "you" or "time_limit 15"; jobs from before version 0.3 give the limit apart."""
    bad = bad_step(rows)
    if (bad is not None or code and not stopped) and (full := no_memory("\n".join(log))):
        return "failed", full.code, f"{full}. Use a smaller batch, shorter rows or a smaller model."
    if bad is not None:
        return "failed", "not_a_number", f"The loss is not a number at step {bad}. Try a lower learning rate."
    if stopped and stopped.startswith("time_limit"):
        limit = float(stopped.split()[1]) if " " in stopped else limit
        return "stopped", "time_limit", f"The time limit of {limit:g} minute{'s' * (limit != 1)} was reached"
    if stopped:
        return "stopped", "you", "Stopped by you"
    if code != 0:
        return "failed", *why_failed(code, log)
    done = max((r["step"] for r in rows if "loss" in r), default=0)
    if not adapter:
        return "failed", "tool_failed", "The tool ended without saving a model."
    if done < total:
        if total == 1:
            return "failed", "tool_failed", "The tool ended before completing the first step."
        return "failed", "tool_failed", f"The tool ended after {done} of {total} steps."
    return "finished", "done", "1 step done" if total == 1 else f"All {total} steps done"
