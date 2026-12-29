"""Read every tool's numbers into one form:
step, loss, evalLoss, learningRate, gradNorm, tokens, seconds, memory (GiB).

A number that is not finite is stored as null and named in `notANumber`, so it can never look like a missing value.
"""

import datetime
import json
import math
import re
import sqlite3
from bisect import bisect_right
from pathlib import Path

from . import Problem
from .files import read_lines

FIELDS = ("loss", "evalLoss", "learningRate", "gradNorm", "tokens", "seconds", "memory")

# Keep TRL's additional step measurements when normalizing a Trackio row. Preserve
# the original phase and tag. Arbitrary trainer metadata stays in the source log.
_TRACKIO_TAGS = frozenset(
    f"{phase}/{tag}" for phase in ("train", "eval")
    for tag in (
        "mean_token_accuracy", "entropy", "num_tokens", "aux_loss", "step_time", "tokens_per_second",
        "rewards/margins", "rewards/accuracies", "rewards/chosen", "rewards/rejected",
        "logps/chosen", "logps/rejected", "logits/chosen", "logits/rejected",
    )
)


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)  # Trackio stores "NaN" and "Infinity" as text
    except (TypeError, ValueError):
        return None


def record(step, **values):
    row, bad = {"step": int(step)}, []
    for key in FIELDS:
        value = number(values.get(key))
        if value is None:
            continue
        if math.isfinite(value):
            row[key] = int(value) if key == "tokens" else value
        else:
            row[key] = None
            bad.append(key)
    if bad:
        row["notANumber"] = bad
    return row if len(set(row) - {"step", "tokens", "seconds", "memory"}) else None


def moment(text):
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def duration(text):
    """'0:01:05', '1 day, 0:00:01' (LlamaFactory) or '1d 2h 3m 4s' (ms-swift)."""
    if not isinstance(text, str):
        return number(text)
    if ":" in text:
        days = re.match(r"(\d+) day", text)
        h, m, s = (float(x) for x in text.split(", ")[-1].split(":"))
        return (int(days[1]) if days else 0) * 86400 + h * 3600 + m * 60 + s
    parts = re.findall(r"([\d.]+)\s*([dhms])", text)
    return sum(float(n) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[u] for n, u in parts) if parts else None


# trackio@0.45.1/trackio/gpu.py logs device-wide NVML counters. GPU memory
# utilization is a busy-time percentage. Only memory_usage is a capacity ratio.
_GPU_TAGS = {
    "gpu/0/utilization": ("gpu/utilization_pct", 100),
    "gpu/0/memory_utilization": ("gpu/memory_busy_pct", 100),
    "gpu/0/allocated_memory": ("gpu/memory_gib", 1e6),
    "gpu/0/total_memory": ("gpu/memory_total_gib", 1e6),
    "gpu/0/memory_usage": ("gpu/memory_usage", 1),
    "gpu/0/power": ("gpu/power_w", 1e6),
    "gpu/0/temp": ("gpu/temperature_c", 255),
    "gpu/0/sm_clock": ("gpu/sm_clock_mhz", 100_000),
}


def trackio_gpu(con, memory=None):
    """Return system samples indexed per Trackio run. Do not attach a card to a multi-device job."""
    columns = {row[1] for row in con.execute("PRAGMA table_info(system_metrics)")}
    if not {"metrics", "timestamp"} <= columns:
        return {}
    scoped = "run_id" in columns
    query = "SELECT run_id, timestamp, metrics FROM system_metrics" if scoped else "SELECT NULL, timestamp, metrics FROM system_metrics"
    samples = {}
    for run, timestamp, text in con.execute(query):
        try:
            when, raw = moment(timestamp), json.loads(text)
        except (AttributeError, OverflowError, ValueError, TypeError):
            continue
        if not isinstance(raw, dict):
            continue
        if memory is not None:
            used = raw.get("gpu/total_allocated_memory", raw.get("gpu/0/allocated_memory", raw.get("memory/used")))
            if type(used) in (int, float) and 0 <= used <= 1e6:
                memory.setdefault(run, []).append((when, used))
        if not any(k.startswith("gpu/") for k in raw):
            continue
        fields = {}
        if not any(re.match(r"gpu/[1-9][0-9]*/", k) for k in raw):
            for key, (target, limit) in _GPU_TAGS.items():
                try:
                    value = number(raw.get(key))
                except OverflowError:
                    continue
                if value is not None and 0 <= value <= limit:
                    fields[target] = value
        samples.setdefault(run, {})[when] = fields
    return {key: (sorted(group), group) for key, group in samples.items()}


def at_step(samples, last, run, when):
    """Use the latest preceding sample once, within Trackio's 10 s GPU interval."""
    if run not in samples:
        return {}
    times, rows = samples[run]
    idx = bisect_right(times, when) - 1
    if idx < 0:
        return {}
    at = times[idx]
    if at <= last.get(run, -math.inf) or when - at > 10 or not rows[at]:
        return {}
    last[run] = at
    return {**rows[at], "gpu/sample_age_s": round(when - at, 3)}


class Trackio:
    """Follow Trackio's local SQLite file while the tool writes it. Reads only.

    Tables: https://github.com/gradio-app/trackio/blob/trackio@0.45.1/trackio/sqlite_storage.py
    Names:  https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/integrations/integration_utils.py
    """

    def __init__(self, folder, started=None):
        self.folder, self.started, self.last, self.checks = Path(folder), started, 0, []
        self.last_gpu = {}

    def new(self):
        file = next(iter(sorted(self.folder.glob("*.db"))), None)
        if not file:
            return []
        try:
            con = sqlite3.connect(f"{file.absolute().as_uri()}?mode=ro", uri=True, timeout=2)
            try:
                scoped = "run_id" in {row[1] for row in con.execute("PRAGMA table_info(metrics)")}
                query = ("SELECT id, timestamp, step, metrics, run_id FROM metrics" if scoped else
                         "SELECT id, timestamp, step, metrics, NULL FROM metrics")
                rows = con.execute(query + " WHERE id > ? ORDER BY id", (self.last,)).fetchall()
                memory = {}
                gpu = trackio_gpu(con, memory) if rows else {}
            finally:
                con.close()
        except sqlite3.OperationalError:
            return []  # not created yet, or busy; the next look will find it
        for series in memory.values():
            series.sort()
        result = []
        for key, at, step, body, run in rows:
            self.last, m, when = key, json.loads(body), moment(at)
            self.started = self.started or when
            if number(m.get("eval/runtime")):
                self.checks.append(number(m["eval/runtime"]))
            series = memory.get(run, [])
            near = bisect_right(series, (when, math.inf)) - 1
            row = record(
                m.get("train/global_step", step),
                loss=m.get("train/loss"),
                evalLoss=m.get("eval/loss"),
                learningRate=m.get("train/learning_rate"),
                gradNorm=m.get("train/grad_norm"),
                tokens=m.get("train/num_input_tokens_seen"),
                seconds=round(when - self.started, 2),
                memory=series[near][1] if near >= 0 and when - series[near][0] <= 10 else None,
            )
            if row:
                if "train/loss" in m:
                    row.update(at_step(gpu, self.last_gpu, run, when))
                for tag in sorted(_TRACKIO_TAGS.intersection(m)):
                    try:
                        value = number(m[tag])
                    except OverflowError:
                        continue
                    if value is not None and math.isfinite(value):
                        row[tag] = value
                result.append(row)
        return result


class Lines:
    """Follow out/metrics.jsonl, which engine.py writes for a tool that has no log of its own. Rows are in the order they were measured."""

    def __init__(self, folder, started=None):
        self.file, self.started, self.at, self.checks = Path(folder) / "metrics.jsonl", started, 0, []

    def new(self):
        try:
            with self.file.open("rb") as f:
                f.seek(self.at)
                text = f.read()
        except FileNotFoundError:
            return []
        text = text[: text.rfind(b"\n") + 1]  # a line that is still being written waits for the next look
        self.at += len(text)
        result = []
        for r in map(json.loads, text.decode().splitlines()):
            self.started = self.started or r["time"]
            if r.get("took"):
                self.checks.append(r["took"])
            if row := record(r["step"], **{k: r.get(k) for k in FIELDS} | {"seconds": round(r["time"] - self.started, 2)}):
                result.append(row)
        return result


def source(folder, started=None):
    """What to follow in a job's out/ folder. Every job's own files say which it is."""
    folder = Path(folder)
    return Lines(folder / "out", started) if (folder / "engine.py").is_file() and "def record(" in (folder / "engine.py").read_text() else Trackio(folder / "out/trackio", started)


def llamafactory(rows):
    """https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/src/llamafactory/train/callbacks.py (LogCallback.on_log)"""
    total = next((r["total_steps"] for r in rows if r.get("total_steps")), None)
    return total, [
        record(r["current_steps"], loss=r.get("loss"), evalLoss=r.get("eval_loss"), learningRate=r.get("lr"),
               tokens=r.get("total_tokens"), seconds=duration(r.get("elapsed_time")), memory=r.get("vram_allocated"))
        for r in rows
    ]


def swift(rows):
    """https://github.com/modelscope/ms-swift/blob/v4.6.2/swift/trainers/patcher.py (add_train_message)"""
    total, result = None, []
    for r in rows:
        if "global_step/max_steps" not in r:
            continue
        step, total = (int(x) for x in r["global_step/max_steps"].split("/"))
        result.append(
            record(step, loss=r.get("loss"), evalLoss=r.get("eval_loss"), learningRate=r.get("learning_rate"),
                   gradNorm=r.get("grad_norm"), tokens=r.get("num_input_tokens_seen"),
                   seconds=duration(r.get("elapsed_time")), memory=r.get("memory(GiB)"))
        )
    return total, result


def grad(rows):
    """https://github.com/Gradiated/grad/blob/v0.9.1/server/trainer/grad_trainer/trainer.py (metric)"""
    first = moment(rows[0]["timestamp"])
    return None, [
        record(r["step"], loss=r.get("loss"), evalLoss=(r.get("eval_metrics") or {}).get("eval_loss"), learningRate=r.get("lr"),
               gradNorm=r.get("grad_norm"), tokens=r.get("tokens"), seconds=moment(r["timestamp"]) - first)
        for r in rows
    ]


def huggingface(state):
    """https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/trainer.py (Trainer.log)"""
    return state.get("max_steps") or None, [
        record(r["step"], loss=r.get("loss"), evalLoss=r.get("eval_loss"), learningRate=r.get("learning_rate"),
               gradNorm=r.get("grad_norm"), tokens=r.get("num_input_tokens_seen"))
        for r in state["log_history"]
    ]


def ours(rows):
    return None, [{k: v for k, v in r.items() if k in ("step", "notANumber", *FIELDS)} for r in rows]


MORE = []  # readers for other logs: (path) -> (kind, planned steps or None, rows), or None if it is not theirs. bluefold/logs.py adds one


def read(path):
    """(kind, planned steps or None, rows). The kind is found from the contents, not from the file name."""
    path = Path(path)
    for reader in MORE:
        if found := reader(path):
            return found
    try:
        if path.suffix == ".json":
            state = json.loads(path.read_text(encoding="utf-8"))
            kind, (total, rows) = "Hugging Face trainer_state.json", huggingface(state)
        else:
            raw = [r for r in read_lines(path) if isinstance(r, dict)]
            if any("current_steps" in r for r in raw):
                kind, (total, rows) = "LlamaFactory trainer_log.jsonl", llamafactory(raw)
            elif any("global_step/max_steps" in r for r in raw):
                kind, (total, rows) = "ms-swift logging.jsonl", swift(raw)
            elif raw and all("step" in r and "timestamp" in r for r in raw):
                kind, (total, rows) = "Grad metrics.jsonl", grad(raw)
            elif raw and all("step" in r for r in raw):
                kind, (total, rows) = "Loopomi metrics.jsonl", ours(raw)
            else:
                raise Problem(f"{path.name}: no known metrics. Supported: LlamaFactory, ms-swift, Grad, Hugging Face trainer_state.json")
    except FileNotFoundError:
        raise Problem(f"File not found: {path}") from None
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise Problem(f"{path.name}: could not be read as metrics ({type(e).__name__}: {e})") from None
    rows = [r for r in rows if r]
    if not any({"loss", "evalLoss"} & set(r) for r in rows):
        raise Problem(f"{path.name}: no loss found")
    # A tool that started again writes earlier steps a second time. Keep the last attempt.
    # A practice loss alone can come later than its step, so only training loss counts here.
    kept = []
    for r in rows:
        if "loss" in r and max((k["step"] for k in kept if "loss" in k), default=0) > r["step"]:
            kept = [k for k in kept if k["step"] < r["step"]]
        kept.append(r)
    return kind, total, kept
