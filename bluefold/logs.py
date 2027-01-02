"""The numbers other tools write while they train, read where they are, without installing those tools. Only reads.

TensorBoard     events.out.tfevents.*, written by almost every trainer: TRL, Unsloth, Axolotl, LlamaFactory, ms-swift, verl, OpenRLHF, NeMo RL
                https://github.com/tensorflow/tensorboard/blob/2.20.0/tensorboard/compat/proto (event, summary, tensor)
MLflow          its database mlflow.db, or the folder mlruns
                https://github.com/mlflow/mlflow/blob/v3.19.0/mlflow/store/tracking (dbmodels/models.py, file_store.py)
Trackio         <project>.db
                https://github.com/gradio-app/trackio/blob/trackio@0.47.1/trackio/sqlite_storage.py
Lines of JSON   verl's file logger, trainer_log.jsonl of LlamaFactory, logging.jsonl of ms-swift, or any rows with a step and numbers
A table         CSV with a step, such as a chart downloaded from Weights & Biases
trainer_state.json   of every trainer built on Hugging Face's
Trainer console      DeepSpeed or Megatron-LM .log and .txt progress reports
"""

import contextlib
import csv
import datetime
import json
import math
import os
import re
import shlex
import sqlite3
import struct
import tempfile
import time
from pathlib import Path

import yaml

from . import trainer_console
from .engine import Problem, metrics
from .engine.api import import_run
from .engine.files import lines, write

FROM = "bluefoldLogFrom"
STEP = ("step", "global_step", "_step", "current_steps", "train/global_step", "trainer/global_step", "global_step/max_steps", "iteration", "iter")
TIMES = ("time", "timestamp", "_timestamp", "wall_time", "datetime", "created_at")
SKIP = {".git", ".venv", "venv", "node_modules", "site-packages", "__pycache__", ".trash"}
FILES = {"trainer_state.json", "trainer_log.jsonl", "logging.jsonl", "metrics.jsonl"}
MOST_PLACES, MOST_POINTS = 20_000, 400
LOSS = ("train/loss", "loss", "train_loss", "train/gpt_loss", "training/loss", "train/loss_mean")
CHECK = ("eval/loss", "eval_loss", "val/loss", "val_loss", "validation/loss", "validation/val_loss", "eval/eval gpt_loss", "eval/gpt_loss")
RATE = ("train/learning_rate", "learning_rate", "train/lr", "lr")
NORM = ("train/grad_norm", "grad_norm")

_read = {}  # what was already read of a file: {path: (size, time, runs)}, and for event files (bytes read, {tag: points})


# TensorBoard


def varint(data, at):
    result = shift = 0
    while True:
        byte = data[at]
        at += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, at
        shift += 7


def fields(data):
    """(number, value) of every field in a message. https://protobuf.dev/programming-guides/encoding/"""
    at = 0
    while at < len(data):
        head, at = varint(data, at)
        kind = head & 7
        if kind == 0:
            value, at = varint(data, at)
        elif kind == 2:
            size, at = varint(data, at)
            value, at = data[at : at + size], at + size
        elif kind in (1, 5):
            size = 8 if kind == 1 else 4
            value, at = data[at : at + size], at + size
        else:
            raise ValueError(f"field kind {kind}")
        yield head >> 3, value


KINDS = {1: ("f", 4), 2: ("d", 8), 3: ("i", 4), 9: ("q", 8), 19: ("e", 2)}  # types.proto: float, double, int32, int64, half


def tensor(data):
    """The one number in a tensor, or None."""
    kind, packed = None, None
    for number, value in fields(data):
        if number == 1:
            kind = value
        elif number == 2 and any(int(dict(fields(size)).get(1, 0)) != 1 for n, size in fields(value) if n == 2):
            return None
        elif number in (4, 5, 6, 7, 10) and len(value if isinstance(value, bytes) else b"x"):
            packed = number, value
    if kind not in KINDS or packed is None:
        return None
    number, value = packed
    if isinstance(value, int):
        return float(value)
    code, size = KINDS[kind]
    if number in (7, 10):  # packed whole numbers
        return float(varint(value, 0)[0])
    return float(struct.unpack("<" + code, value[:size])[0]) if len(value) >= size else None


def events(path):
    """{tag: [(step, value, time)]}. An event file only grows, so only what is new is read."""
    at, found = _read.get(path, (0, {}))
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < at:
            at, found = 0, {}
        f.seek(at)
        while at + 16 <= size:
            (length,) = struct.unpack("<Q", f.read(12)[:8])
            if at + 16 + length > size:
                break  # still being written, or cut off
            data = f.read(length + 4)[:length]
            at += 16 + length
            when, step, summary = 0.0, 0, None
            for number, value in fields(data):
                if number == 1:
                    (when,) = struct.unpack("<d", value)
                elif number == 2:
                    step = value
                elif number == 5:
                    summary = value
            for number, value in fields(summary or b""):
                if number != 1:
                    continue
                tag = y = None
                for n, v in fields(value):
                    if n == 1:
                        tag = v.decode("utf-8", "replace")
                    elif n == 2:
                        (y,) = struct.unpack("<f", v)
                    elif n == 8:
                        y = tensor(v)
                if tag and y is not None:
                    found.setdefault(tag, []).append((step, y, when))
    _read[path] = at, found
    return found


# The others


def flat(row, before=""):
    """{"a": {"b": 1}} as {"a/b": 1}. Only numbers."""
    for key, value in row.items():
        if isinstance(value, dict):
            yield from flat(value, f"{before}{key}/")
        elif isinstance(value, bool) or value is None or isinstance(value, list):
            continue
        else:
            try:
                yield before + str(key), float(value)
            except (TypeError, ValueError):
                continue


def step_of(row):
    for name in STEP:
        for key in (name, name.capitalize()):
            if row.get(key) not in (None, ""):
                return int(float(str(row[key]).split("/")[0]))
    for name in STEP:
        for key, value in row.items():
            if str(key).lower() == name and value not in (None, ""):
                return int(float(str(value).split("/")[0]))
    raise KeyError("step")


def moment(row):
    """When a row was written, in seconds, if one of the usual columns says so."""
    for key in row:
        if str(key).lower() in TIMES:
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                value = row[key]
                if isinstance(value, str) and not re.fullmatch(r"[\d.]+", value):
                    return datetime.datetime.fromisoformat(value).timestamp()
                value = float(value) / (1000 if float(value) > 1e12 else 1)
                if value > 1e9:  # smaller ones count from the start of the run
                    return value
    return None


def rows(given):
    """One run from rows that each have a step."""
    run = {}
    for r in given:
        try:
            step = step_of(r)
        except (KeyError, ValueError):
            continue
        when = moment(r)
        for tag, value in flat(r["data"] if isinstance(r.get("data"), dict) else r):
            if tag.lower() not in STEP and (when is None or tag.lower() not in TIMES):
                run.setdefault(tag, []).append((step, value, when))
    return run


def json_lines(path):
    result = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the last line can be half written
            if isinstance(row, dict):
                result.append(row)
    return result


def database(path):
    """MLflow's or Trackio's, opened for reading only."""
    con = sqlite3.connect(f"{Path(path).absolute().as_uri()}?mode=ro", uri=True, timeout=2)
    try:
        columns = {r[1] for r in con.execute("PRAGMA table_info(metrics)")}
        found = {}
        if {"run_uuid", "key", "value", "step"} <= columns:
            for name, id, tag, step, value, when in con.execute(
                "SELECT e.name || '/' || COALESCE(NULLIF(r.name, ''), r.run_uuid), r.run_uuid, m.key, m.step, m.value, m.timestamp FROM metrics m JOIN runs r ON r.run_uuid = m.run_uuid "
                "LEFT JOIN experiments e ON e.experiment_id = r.experiment_id WHERE NOT m.is_nan AND r.lifecycle_stage = 'active' ORDER BY m.step, m.timestamp"
            ):
                found.setdefault((name or id, id), {}).setdefault(tag, []).append((step, value, when / 1000))
            return "MLflow", named(found)
        if {"run_name", "step", "metrics"} <= columns:
            scoped = {"run_id", "timestamp"} <= columns
            gpu = metrics.trackio_gpu(con) if scoped else {}
            last = {}
            query = ("SELECT run_name, step, metrics, run_id, timestamp FROM metrics ORDER BY id" if scoped else
                     "SELECT run_name, step, metrics, NULL, NULL FROM metrics ORDER BY id")
            for name, step, body, run_id, at in con.execute(query):
                m = json.loads(body)
                if run_id in gpu and "train/loss" in m:
                    with contextlib.suppress(TypeError, ValueError, AttributeError, OverflowError):
                        m = metrics.at_step(gpu, last, run_id, metrics.moment(at)) | m
                logged = m.get("train/global_step")
                index = int(step if logged in (None, "") else logged)
                for tag, value in flat(m):
                    if tag not in STEP:
                        target = found.setdefault((name, run_id or name), {}).setdefault(tag, [])
                        target.append((index, value, None))
            return "Trackio", named(found)
    except sqlite3.Error as e:
        raise Problem(f"{Path(path).name} could not be read", detail=str(e)) from None
    finally:
        con.close()
    raise Problem(f"{Path(path).name} is neither MLflow's nor Trackio's database")


def named(found):
    """Two runs can have the same name. Then a part of the ID follows."""
    names = [name for name, _ in found]
    return {name if names.count(name) == 1 else f"{name} ({id[:6]})": tags for (name, id), tags in found.items()}


def mlruns(folder):
    """A run of MLflow's file store: one file per number, with "time value step" on each line."""
    run = {}
    for file in sorted((folder / "metrics").rglob("*")):
        if file.is_file() and not file.is_symlink():
            points = [line.split() for line in file.read_text(encoding="utf-8").splitlines()]
            run[file.relative_to(folder / "metrics").as_posix()] = sorted((int(p[2]) if len(p) in (3, 5) else 0, float(p[1]), int(p[0]) / 1000) for p in points if len(p) > 1)
    return run


def one(path, *, console_only=False):
    """(kind, {run: {tag: points}}) of a single file."""
    name = path.name
    if "tfevents" in name:
        return "TensorBoard", {path.parent.name: events(path)}
    suffix = path.suffix.lower()
    if suffix in (".db", ".sqlite", ".sqlite3"):
        return database(path)
    if suffix == ".json":
        with path.open(encoding="utf-8-sig") as f:
            first = next((line for line in f if line.strip()), "")
        try:
            head = json.loads(first) if first else None
        except ValueError:
            head = None
        if isinstance(head, dict) and isinstance(head.get("log_history"), list):
            return "Hugging Face trainer", {path.parent.name: rows(head["log_history"])}
        if head is None:
            try:
                state = json.loads(path.read_text(encoding="utf-8-sig"))
            except ValueError:
                state = None
            if isinstance(state, dict) and isinstance(state.get("log_history"), list):
                return "Hugging Face trainer", {path.parent.name: rows(state["log_history"])}
    if suffix in (".csv", ".tsv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return "Table", {path.stem: rows(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))}
    if suffix in (".log", ".txt"):
        reports = trainer_console.read(path)
        if reports or console_only:
            return ", ".join(sorted(reports)), {
                path.stem if len(reports) == 1 else f"{path.stem} ({kind})": tags for kind, tags in reports.items()
            }
    given = json_lines(path)
    parsed = rows(given)
    if suffix == ".json" and not parsed:
        raise Problem(f"{name} is not a trainer_state.json")
    kind = "verl" if any(isinstance(r.get("data"), dict) for r in given) else "LlamaFactory" if name == "trainer_log.jsonl" else "ms-swift" if any("global_step/max_steps" in r for r in given) else "Lines of JSON"
    return kind, {path.parent.name if name in FILES else path.stem: parsed}


def kept(path, *, console_only=False):
    """`one`, again only when the file has changed."""
    if "tfevents" in path.name:
        return one(path)
    beside = path.with_name(path.name + "-wal")  # where SQLite writes first
    now = [(s.st_size, s.st_mtime_ns) for f in (path, beside) if f.exists() for s in [f.stat()]]
    key = (path, "console") if console_only else path
    if key not in _read or _read[key][0] != now:
        _read[key] = now, one(path, console_only=console_only)
    return _read[key][1]


def verl_log(path):
    """Probe only the first row, since datasets also use JSONL."""
    try:
        with path.open("rb") as stream:
            line = stream.readline(1_000_001)
            if len(line) > 1_000_000:
                return False
            row = json.loads(line)
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(row, dict) and "step" in row and isinstance(row.get("data"), dict)


def places(folder):
    """Every file with numbers below a folder, and the runs in MLflow's file store."""
    seen = 0
    for at, folders, files in os.walk(folder):
        folders[:] = sorted(f for f in folders if f not in SKIP and not f.startswith("."))
        seen += 1 + len(files)
        if seen > MOST_PLACES:
            raise Problem(f"{folder} holds too many files. Give the folder with the logs")
        at = Path(at)
        if "meta.yaml" in files and "metrics" in folders and not any(
            (at / child).is_symlink() for child in ("meta.yaml", "metrics")
        ):
            yield "run", at
            folders[:] = []
            continue
        for name in sorted(files):
            if name.startswith(".") or (at / name).is_symlink():
                continue
            if "tfevents" in name and not name.endswith(".profile-empty"):
                yield "events", at / name
            elif name in FILES or name in {"metrics.csv", "training_log.jsonl", "train_metrics.jsonl", "mlflow.db"} or name.endswith(".db") and at.name == "trackio":
                yield "file", at / name
            elif name.endswith(".jsonl") and (at / name).is_file() and verl_log(at / name):
                yield "verl", at / name
            elif trainer_console.NAME.fullmatch(name) and (at / name).is_file():
                yield "console", at / name


def read(path, *, raw=False):
    """(kind, {run: {tag: [(step, value, time or None)]}}) of a file or of everything below a folder."""
    path = Path(path).expanduser().absolute()
    if not path.exists():
        raise Problem(f"Not found: {path}", "not_found")
    try:
        if path.is_file():
            kind, runs = kept(path)
            kinds = {kind}
        else:
            kinds, runs, best, consoles = set(), {}, {}, {}
            for what, place in places(path):
                if what == "console":
                    # Console captures must never overwrite a trainer state or event stream beside them.
                    with contextlib.suppress(OSError):
                        kind, found = kept(place, console_only=True)
                        if found:
                            folder = place.parent.relative_to(path).as_posix()
                            group = consoles.setdefault(path.name if folder == "." else folder, {})
                            for name, tags in found.items():
                                suffix = name[len(place.stem):]
                                group[place.relative_to(path).as_posix() + suffix] = tags
                            kinds.update(kind.split(", "))
                    continue
                if what == "run":
                    about = yaml.safe_load((place / "meta.yaml").read_text(encoding="utf-8")) or {}
                    if about.get("lifecycle_stage", "active") == "active" and "run_id" in about | {"run_id": about.get("run_uuid")}:
                        runs[f"{about.get('run_name') or place.name[:8]}"] = mlruns(place)
                        kinds.add("MLflow")
                    continue
                kind, found = kept(place)
                for name, tags in found.items():
                    folder = place.parent.relative_to(path).as_posix()
                    if place.name == "trainer_state.json":  # every checkpoint repeats the ones before it
                        folder = re.sub(r"/?checkpoint-\d+$", "", folder) or "."
                        if best.get(folder, -1) > max((p[0] for t in tags.values() for p in t), default=0):
                            continue
                        best[folder] = max((p[0] for t in tags.values() for p in t), default=0)
                        runs.pop(folder if folder != "." else path.name, None)
                    key = name if place.suffix == ".db" else folder if folder != "." else path.name
                    if what == "verl":
                        key = place.relative_to(path).with_suffix("").as_posix()
                    if tags:
                        for tag, points in tags.items():  # one run can have several event files
                            runs.setdefault(key, {}).setdefault(tag, []).extend(points)
                        kinds.add(kind)
            for folder, group in consoles.items():
                if len(group) == 1 and folder not in runs:
                    runs[folder] = next(iter(group.values()))
                else:
                    for name, tags in group.items():
                        while name in runs:
                            name += " (console)"
                        runs[name] = tags
    except Problem:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError, struct.error, yaml.YAMLError) as e:
        raise Problem(f"{path.name} could not be read as a log", detail=f"{type(e).__name__}: {e}") from None
    if raw:
        return ", ".join(sorted(kinds)), runs
    runs = {name: {tag: good for tag, points in tags.items() if (good := clean(points))} for name, tags in runs.items()}
    runs = {name: tags for name, tags in runs.items() if tags}
    if not runs:
        raise Problem(f"No numbers found in {path}. Yoomi reads TensorBoard, MLflow, Trackio, DeepSpeed and Megatron-LM logs, trainer_state.json, and lines of JSON or CSV with a step", "not_found")
    return ", ".join(sorted(kinds)), runs


def clean(points):
    """In the order of the steps, the last value of each, and nothing that is not a number."""
    last = {step: (step, value, when) for step, value, when in points if math.isfinite(value)}
    return [last[s] for s in sorted(last)]


def fewer(points, most=MOST_POINTS):
    """A line that looks the same with less: the lowest and the highest of every stretch."""
    if len(points) <= most:
        return points
    # Integer boundaries keep the penultimate observation inside the last bin.
    result, size, bins = [points[0]], len(points) - 2, most // 2 - 1
    for i in range(bins):
        part = points[1 + i * size // bins : 1 + (i + 1) * size // bins]
        low, high = min(part, key=lambda p: p[1]), max(part, key=lambda p: p[1])
        result += sorted({low, high})
    return result + [points[-1]]


def order(tag):
    """What people look at first: losses, then rewards and scores, then the rest."""
    name = tag.lower()
    words = ("loss", "reward", "score", "acc", "kl", "entropy", "learning_rate", "lr", "grad")
    return next((i for i, w in enumerate(words) if w in name), len(words)), name


def show(path, tags=None):
    """For the window: every run, every name, and the points of the chosen names, or of the first six."""
    return display(path, *read(path), tags)


def display(path, kind, runs, tags=None):
    """Charts can use the same in-memory snapshot as a workflow analysis."""
    names = sorted({tag for r in runs.values() for tag in r}, key=order)
    wanted = [t for t in tags if t in names] if tags else names[:6]
    newest = {}
    for name, r in runs.items():
        newest[name] = max((p[2] for points in r.values() for p in points[-1:] if p[2]), default=None)
    listed = sorted(runs, key=lambda n: (newest[n] or 0, n), reverse=True)
    return dict(
        path=str(Path(path).expanduser().absolute()), kind=kind, tags=names, shown=wanted,
        runs=[dict(name=n, steps=max(p[-1][0] for p in runs[n].values() if p), updatedAt=newest[n], numbers=len(runs[n])) for n in listed],
        series={t: {n: [[p[0], p[1]] for p in fewer(runs[n][t])] for n in listed if runs[n].get(t)} for t in wanted},
    )  # fmt: skip


def keep(project, path, run=None, adapter=None, name=""):
    """Bring one of these runs into a project, next to the runs made here. What it wrote is copied, and the log is not changed."""
    kind, runs = read(path)
    if run is None and len(runs) > 1:
        raise Problem("This log holds more than one run. Say which one", "choose", detail="\n".join(runs))
    if run is not None and run not in runs:
        raise Problem(f"There is no run {run} in this log", "not_found")
    run = run or next(iter(runs))
    given = as_rows(runs[run])
    with tempfile.TemporaryDirectory(prefix="bluefold-") as place:
        file = Path(place) / "log.jsonl"
        write(file, lines([{FROM: kind, "run": run}, *given]))
        return import_run(str(project), metrics=str(file), adapter=adapter, name=name or run)


def brought(path):
    """What `keep` wrote, for the engine's import."""
    if path.suffix != ".jsonl" or not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        first = f.readline()
    if FROM not in first:
        return None
    given = json_lines(path)
    return given[0][FROM], None, given[1:]


if brought not in metrics.MORE:
    metrics.MORE.append(brought)


def as_rows(tags):
    """One of these runs in Yoomi's own names, to keep it next to the runs made here."""
    from .training_metrics import extra_readings

    result, kept = {}, set()
    for field, names in (("loss", LOSS), ("evalLoss", (*CHECK, "eval_metrics/eval_loss")), ("learningRate", RATE), ("gradNorm", NORM)):
        source = next((n for n in (*names, field) if tags.get(n)), None)
        if source is None:
            continue
        kept.add(source)
        for step, value, _ in tags[source]:
            result.setdefault(step, dict(step=step))[field] = value
    if not any("loss" in r or "evalLoss" in r for r in result.values()):
        raise Problem("This log holds no loss, so it cannot be kept as a run. You can still watch it")
    # Keep uncharted steps too. Sampling happens only when viewing this run.
    for source, values in extra_readings({tag: points for tag, points in tags.items() if tag not in kept}):
        kept.add(source)
        for step, value in values:
            result.setdefault(step, dict(step=step))[source] = value
    # An unrelated test event must not change a run's elapsed time.
    if not kept.intersection(("seconds", "elapsed_seconds")):
        events = [tags[tag] for tag in kept if tag in tags]
        starts = min((when for points in events for _, _, when in points if when), default=None)
        if starts:
            for points in events:
                for step, _, when in points:
                    if when and step in result:
                        result[step]["seconds"] = max(result[step].get("seconds", 0), round(when - starts, 2))
    return [result[s] for s in sorted(result)]


# The other way round: a run of ours as a TensorBoard file, which nearly every tool that shows runs can read


def table():
    result = []
    for n in range(256):
        for _ in range(8):
            n = n >> 1 ^ 0x82F63B78 if n & 1 else n >> 1  # CRC-32C
        result.append(n)
    return result


CRC = table()


def crc(data):
    value = 0xFFFFFFFF
    for byte in data:
        value = CRC[(value ^ byte) & 255] ^ value >> 8
    value ^= 0xFFFFFFFF
    return struct.pack("<I", ((value >> 15 | value << 17) + 0xA282EAD8) & 0xFFFFFFFF)  # TensorFlow's mask


def number(n):
    out = b""
    while n > 127:
        out += bytes([n & 127 | 128])
        n >>= 7
    return out + bytes([n])


def field(n, data):
    return number(n << 3 | 2) + number(len(data)) + data


def record(event):
    size = struct.pack("<Q", len(event))
    return size + crc(size) + event + crc(event)


NAMES = {"loss": "train/loss", "evalLoss": "eval/loss", "learningRate": "train/learning_rate", "gradNorm": "train/grad_norm", "tokens": "train/num_input_tokens_seen"}


def write_events(folder, given, started=None, memory="gpu/memory_gib"):
    """`events.out.tfevents.*` with the names Hugging Face's trainer uses. Returns the file. `memory` is the name for that number:
    on a Mac it is what the whole computer uses, not the training alone."""
    started, names = started or time.time(), {**NAMES, "memory": memory}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"events.out.tfevents.{int(started)}.bluefold"
    out = record(b"\x09" + struct.pack("<d", started) + field(3, b"brain.Event:2"))
    for row in given:
        when = b"\x09" + struct.pack("<d", started + (row.get("seconds") or 0)) + b"\x10" + number(row["step"])
        values = b"".join(field(1, field(1, names[k].encode()) + b"\x15" + struct.pack("<f", row[k])) for k in names if row.get(k) is not None)
        if values:
            out += record(when + field(5, values))
    file.write_bytes(out)
    return file


def commands(folder):
    """How each tool opens or takes over TensorBoard files. The first two stay on this computer.

    https://github.com/tensorflow/tensorboard/blob/2.20.0/README.md
    https://github.com/gradio-app/trackio/blob/trackio@0.47.1/trackio/imports.py (import_tf_events)
    https://github.com/aimhubio/aim/blob/v3.29.1/docs/source/quick_start/convert_data.md
    https://docs.swanlab.cn/en/guide_cloud/integration/integration-tensorboard.html
    https://github.com/wandb/wandb/blob/v0.27.0/wandb/cli/cli.py (sync)
    """
    place = shlex.quote(str(folder))
    code = f"import trackio; trackio.import_tf_events({str(folder)!r}, project={Path(folder).parent.name!r})"
    code = shlex.quote(code) if re.search(r'["$`\\\\!]', code) else f'"{code}"'  # the same for a shell, and easier to read
    return [
        dict(tool="TensorBoard", command=f"tensorboard --logdir {place}", sends=False),
        dict(tool="Trackio", command=f"python -c {code}", sends=False),
        dict(tool="Aim", command=f"aim convert tensorboard --logdir {place}", sends=False),
        dict(tool="SwanLab", command=f"swanlab convert -t tensorboard --tb_logdir {place}", sends=True),
        dict(tool="Weights & Biases", command=f"wandb sync {place}", sends=True),
    ]
