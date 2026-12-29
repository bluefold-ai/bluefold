"""Approve a paired inference experiment locally. Persist results separately from regression evidence."""

import json
import math
import re
import uuid
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

from . import (
    benchmark_optimization,
    benchmark_verification,
    computers,
    inference_experiments,
    inference_memory,
    platforms,
    traces,
)
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, now, read_json
from .engine.project import Project

tasks.WORK["benchmark"] = "bluefold.benchmark_runner"
_SIDES = ("before", "after")
_GPU_HYPOTHESES = {
    "queue": "queue pressure",
    "prefill": "prefill delay",
    "decode_traffic": "memory pressure during decoding",
    "memory_capacity": "limited GPU memory headroom",
    "thermal_clock": "falling SM clocks as the GPU warms",
}
_CHANGED = "The workload, settings or destination changed. Preview the requests again."
_MISSING = "This benchmark is no longer in the project."


def _project(project):
    if not project or not isinstance(project, str | Path) or not Path(project).is_dir():
        raise Problem("Open a project before running a benchmark.")
    return str(Path(project).resolve())


def _settings(config):
    def number(value, label, low, high, whole=False):
        if (type(value) not in ((int,) if whole else (int, float)) or not low <= value <= high
                or not math.isfinite(value)):
            raise Problem(f"Set {label} between {low} and {high}.")
        return value

    if not isinstance(config, dict) or config.keys() - {*_SIDES, "version", "repeats", "warmup", "concurrency", "timeout",
                                                      "optimization", "confirmOf", "refineOf", "gpuReference", "gpuHypothesis", "gpuSignals"}:
        raise Problem("Check the benchmark settings.")
    version = config.get("version")
    if version is not None:
        version = traces.field(version, 40, "a recorded version")
    result = dict(version=version, repeats=number(config.get("repeats", 1), "repeats", 1, 5, True),
                  warmup=number(config.get("warmup", 0), "warmup requests", 0, 3, True),
                  concurrency=number(config.get("concurrency", 1), "concurrency", 1, 8, True),
                  timeout=number(config.get("timeout", 30), "timeout in seconds", 5, 120, True))
    extra = {"quantization", "hourlyPrice"} if "optimization" in config else set()
    for key in _SIDES:
        side = config.get(key)
        if not isinstance(side, dict) or side.keys() - {"target", "maxTokens", "temperature", "inputPrice", "outputPrice", "servingNote", *extra}:
            raise Problem("Choose a model server or an SSH computer on both sides.")
        prices = [side.get("inputPrice"), side.get("outputPrice")]
        if prices != [None, None]:
            for price in prices:
                number(price, "both token prices per million", 0, 1_000_000)
        result[key] = dict(target=side.get("target"), maxTokens=number(side.get("maxTokens", 128), "output limit", 1, 4096, True),
                           temperature=number(side.get("temperature", 0), "temperature", 0, 2),
                           inputPrice=prices[0], outputPrice=prices[1],
                           servingNote=traces.field(side.get("servingNote", ""), 240, "a serving note", optional=True))
        if extra:
            result[key].update(hourlyPrice=side.get("hourlyPrice"),
                               quantization=traces.field(side.get("quantization", ""), 48, "a precision label", optional=True))
    if extra:
        result["optimization"] = options = benchmark_optimization.settings(config["optimization"], result)
        if "concurrency" in config and config["concurrency"] != options["levels"][0]:
            raise Problem("Start concurrency at the lowest selected level.")
        result["concurrency"] = options["levels"][0]
    if "gpuReference" in config:
        ref = config["gpuReference"]
        if not extra or not result["optimization"]["gpu"] or not isinstance(ref, str) or not re.fullmatch("[0-9a-f]{64}", ref):
            raise Problem("Choose a monitored GPU and enable GPU sampling for this optimization.")
        result["gpuReference"] = ref
    if "gpuHypothesis" in config:
        code = config["gpuHypothesis"]
        if not isinstance(code, str) or code not in _GPU_HYPOTHESES or "gpuReference" not in result:
            raise Problem("Choose a GPU hypothesis from a monitored device and enable GPU sampling.")
        if result["before"] != result["after"]:
            raise Problem("A GPU hypothesis requires identical destinations and settings. Vary only client concurrency.")
        result["gpuHypothesis"] = code
    if "gpuSignals" in config:
        from .gpu_diagnosis import valid_signals

        if not valid_signals(result.get("gpuHypothesis"), config["gpuSignals"]):
            raise Problem("Choose the original signals for this GPU hypothesis.")
        result["gpuSignals"] = config["gpuSignals"]
    if "confirmOf" in config and "refineOf" in config:
        raise Problem("Choose either verification or a new concurrency probe.")
    for field in ("confirmOf", "refineOf"):
        if field in config:
            key = config[field]
            if not extra or not isinstance(key, str) or not re.fullmatch("benchmark-[0-9a-f]{32}", key):
                raise Problem("Choose a saved optimization to verify." if field == "confirmOf" else "Choose a saved optimization to refine.")
            result[field] = key
    return result


def _workload(db, version):
    if version is None:
        examples = [
            ("the refund cleared", "settled"), ("the bank is processing it", "pending"),
            ("the lookup failed", "unknown"), ("funds were returned", "settled"),
            ("the receipt is missing", "unknown"), ("the request is waiting for approval", "pending"),
            ("the refund completed yesterday", "settled"), ("the status service timed out", "unknown"),
        ]
        return [dict(name=f"RF-{i:03}", prompt=f"Refund {i}. The record says {text}. "
                     "Use settled for completed refunds, pending for refunds still in progress, "
                     "and unknown when the status cannot be verified. "
                     "Return exactly one word from this list [settled, pending, unknown]. No explanation.",
                     expected=expected) for i, (text, expected) in enumerate(examples, 1)]
    records = []
    sample = set()
    for row in traces.records(db, "regression", version):
        if len(records) == 100 or row.get("promptTrial") or row.get("experimentId") or row.get("trialEdited"):
            raise Problem("Choose a recorded suite of 1 to 100 labelled cases without simulated prompt trials.")
        sample.add(row["example"])
        records.append(dict(name=row["name"], prompt=traces.field(row["prompt"], 16000, "a task input", multiline=True),
                            expected=traces.field(row["expected"], 16000, "a reference", multiline=True),
                            id=row["id"], revision=row["revision"], sample=row["example"]))
    if not records or len(sample) != 1 or len({r["name"] for r in records}) != len(records):
        raise Problem("Choose a recorded version with unique cases. Keep examples and real cases separate.")
    return records


@call
def benchmark_options(project):
    """List saved targets and workload names without contacting a host."""
    from . import benchmark_transport

    platforms.require_training()
    with traces.store(_project(project)) as db:
        versions = [dict(version=v["version"], cases=v["cases"], sample=v["sample"])
                    for v in inference_experiments._versions(db).values()
                    if not v["mixed"] and not v["trial"] and v["cases"] <= 100]
    hosts = [dict(name=r["name"], host=r["host"], cards=[dict(name=c["name"]) for c in r.get("cards", [])])
             for r in computers.listing()]
    return dict(versions=versions, computers=hosts, servers=benchmark_transport.options())


def check_reserved(project, rows):
    reserved = Project(project).kept_back()
    questions = {traces.question(r["prompt"]) for r in rows}
    if questions & reserved:
        raise Problem("This workload includes a reserved test question. Choose a separate regression suite.", "test_questions")
    return questions


def packet(project, config, stamp=None, *, reading_draft=None, reading_loop=None):
    """Snapshot only the reviewed text and routing. Never send references, IDs or trace history."""
    from . import benchmark_transport

    platforms.require_training()
    config = _settings(config)
    targets = {key: benchmark_transport.describe(config[key]["target"]) for key in _SIDES}
    if "gpuHypothesis" in config and targets["before"] != targets["after"]:
        raise Problem(_CHANGED, "not_ready")
    verification = refinement = None
    with traces.store(project) as db:
        rows = _workload(db, config["version"])
        if key := config.get("confirmOf"):
            verification, _ = benchmark_verification.source(db, get(db, key), config, targets, digest(rows))
        elif key := config.get("refineOf"):
            refinement, proof = _refinement_source(db, get(db, key), config, targets, digest(rows))
    questions = check_reserved(project, rows)
    requests = 2 * (len(rows) * config["repeats"] + config["warmup"])
    optimization = config.get("optimization")
    if optimization:
        if optimization["levels"][-1] > len(rows):
            raise Problem("Each concurrency level needs at least that many different cases.")
        # A reading draft pairs the baseline load with the proposed load on
        # one endpoint. A general sweep evaluates both endpoints at every load.
        if reading_draft is None:
            requests *= len(optimization["levels"])
    if requests > 500:
        raise Problem("Reduce repeats or choose a smaller suite. A benchmark can send up to 500 requests including warmup.")
    warnings = []
    if config["version"] is None or rows[0]["sample"]:
        warnings.append("These are synthetic inputs. Use your own cases before choosing a model.")
    if len(questions) < len(rows):
        warnings.append("This suite repeats inputs. Repeated questions do not add independent evidence.")
    if config["before"]["target"] == config["after"]["target"]:
        warnings.append("Both sides use the same destination. Server caching may affect repeated requests.")
    if config["concurrency"] > len(rows):
        warnings.append("Concurrency is limited by the number of cases in one attempt.")
    gpu_query = None
    if optimization and optimization["gpu"]:
        from .benchmark_gpu import fields, location, query

        hosts = {t["host"] if location(t) == "ssh" else "this computer" for t in targets.values() if location(t)}
        if not hosts:
            raise Problem("GPU sampling requires a saved SSH host or a loopback endpoint.")
        warnings.append("nvidia-smi measures all GPU workloads on " + ", ".join(sorted(hosts)) + ".")
        identify = "gpuReference" in config
        warnings.append("GPU fields include " + fields(identify).replace(",", ", ") + ".")
        if identify:
            # Bind the expanded command without changing approvals for the original eight fields.
            gpu_query = query(identify)
            warnings.append("Bluefold compares the GPU UUID with the monitored device and saves only a local fingerprint of the UUID. "
                            "Host samples cannot identify which GPU handled a request.")
    if code := config.get("gpuHypothesis"):
        warnings.append(f"Test the hypothesis of {_GPU_HYPOTHESES[code]} by varying only client concurrency. "
                        "A separate approved repeat checks the original signals. Proxy measurements leave the pattern inconclusive.")
    if stamp is not None and (not isinstance(stamp, str) or not re.fullmatch("[0-9a-f]{96}", stamp)):
        raise Problem(_CHANGED, "not_ready")
    # The nonce makes retries of one submission idempotent while allowing deliberate reruns.
    nonce = stamp[:32] if stamp is not None else uuid.uuid4().hex
    reviewed = [nonce, project, config, targets, rows]
    if reading_draft is not None:
        if not isinstance(reading_draft, str) or not re.fullmatch("reading-[0-9a-f]{64}", reading_draft):
            raise Problem(_CHANGED, "not_ready")
        reviewed.append(dict(readingDraft=reading_draft))
        if reading_loop is not None:
            reviewed.append(dict(readingLoop=reading_loop))
    if gpu_query:
        reviewed.append(gpu_query)
    if verification:
        reviewed.append(verification)
    elif refinement:
        reviewed.append([refinement, proof])
    seal = nonce + digest(reviewed)
    if stamp is not None and seal != stamp:
        raise Problem(_CHANGED, "not_ready")
    preview = dict(**targets, stamp=seal, cases=[dict(name=r["name"], prompt=r["prompt"]) for r in rows],
                   requests=requests, maxOutputTokens=requests // 2 * sum(config[k]["maxTokens"] for k in _SIDES),
                   warnings=warnings)
    if optimization:
        preview["optimization"] = optimization
    if code:
        preview["gpuHypothesis"] = code
    if verification:
        preview["verification"] = verification
    elif refinement:
        preview["refinement"] = refinement
    return preview, config, rows


@call
def benchmark_preview(project, config):
    return packet(_project(project), config)[0]


def _exists(db):
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inference_benchmarks'"
    ).fetchone()


def _record(key, raw):
    record = json.loads(raw)
    if record.get("id") != key or not re.fullmatch("benchmark-[0-9a-f]{32}", key):
        raise Problem("The saved benchmark ID is invalid.", "not_found")
    return record


def get(db, id):
    if not isinstance(id, str) or not re.fullmatch("benchmark-[0-9a-f]{32}", id):
        raise Problem(_MISSING, "not_found")
    row = _exists(db) and db.execute("SELECT record FROM inference_benchmarks WHERE id=?", (id,)).fetchone()
    if not row:
        raise Problem(_MISSING, "not_found")
    return _record(id, row[0])


def update(db, record):
    db.execute("UPDATE inference_benchmarks SET record=? WHERE id=?", (json.dumps(record, allow_nan=False), record["id"]))


@call
def run_benchmark(project, config, stamp, approved=False, reading_draft=None):
    return _start(project, config, stamp, approved, reading_draft)


def _start(project, config, stamp, approved, reading_draft, reading_loop=None):
    if approved is not True or not stamp:
        raise Problem("Review and approve both destinations, inputs and request limits before sending.")
    project = _project(project)
    preview, config, rows = packet(project, config, stamp, reading_draft=reading_draft, reading_loop=reading_loop)
    key = "benchmark-" + uuid.uuid4().hex
    record = dict(id=key, createdAt=now(), state="waiting", reason="Starting benchmark", done=0, total=preview["requests"],
                  config=config, before=preview["before"], after=preview["after"], source=digest(rows),
                  names=[r["name"] for r in rows], summary=None, warnings=preview["warnings"])
    if reading_loop is not None:
        record["readingLoop"] = dict(settings=reading_loop, rounds=[], best=None, stop=None)
        record["total"] = reading_loop["maxRequests"]
    if "verification" in preview:
        record["verificationSource"] = preview["verification"]
    with traces.store(project, writing=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS inference_benchmarks (
            id TEXT PRIMARY KEY, approval TEXT UNIQUE NOT NULL, record TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS benchmark_answers (
            benchmark TEXT NOT NULL, item INTEGER NOT NULL, attempt INTEGER NOT NULL, side TEXT NOT NULL, answer TEXT NOT NULL,
            PRIMARY KEY(benchmark, item, attempt, side))""")
        saved = db.execute("SELECT id FROM inference_benchmarks WHERE approval=?", (stamp,)).fetchone()
        if saved:
            return dict(id=saved[0])
        if reading_draft is not None:
            from .reading_inference import bind

            if previous := bind(db, reading_draft, record):
                return dict(id=previous)
        db.execute("INSERT INTO inference_benchmarks VALUES(?,?,?)", (key, stamp, json.dumps(record)))
    try:
        tasks.begin("benchmark", dict(projectId=digest(project)), dict(project=project, stamp=stamp),
                    id=key, total=record["total"], unit="requests")
    except (Problem, OSError):
        with traces.store(project, writing=True) as db:
            item = get(db, key)
            if item["state"] == "waiting":
                update(db, dict(item, state="failed", reason="Bluefold could not start the benchmark worker."))
        raise
    return dict(id=key)


def _live(record, project):
    """Keep the project readable after copying it or losing the local task directory."""
    if record["state"] in tasks.ENDED:
        return record
    key = record["id"]
    status = read_json(tasks.place(key) / "status.json")
    belongs = (status and status.get("id") == key and status.get("kind") == "benchmark"
               and status.get("about", {}).get("projectId") == digest(project))
    if belongs and status["state"] not in tasks.ENDED and tasks.alive(key, "benchmark"):
        return dict(record, reason=status["reason"], done=status["done"] or 0, state=status["state"])
    # A project entry becomes visible just before its worker takes the lock.
    if record["state"] == "waiting" and (not status or (belongs and status["state"] == "waiting")):
        age = datetime.now(UTC) - datetime.fromisoformat(record["createdAt"])
        if 0 <= age.total_seconds() < 30:
            return record
    return dict(record, state="failed", reason="The benchmark worker stopped. Review the settings before running again.")


def _current(db, record):
    try:
        rows = _workload(db, record["config"]["version"])
    except Problem:
        return None
    return rows if record["source"] == digest(rows) else None


def _refinement_source(db, original, config, targets, workload):
    """Recompute the interval under reviewed limits and bind the new approval to the saved grades."""
    saved = original["config"]
    options = config["optimization"]
    if (not original.get("optimization") or original["source"] != workload
            or saved.get("gpuReference") != config.get("gpuReference")
            or saved.get("gpuHypothesis") != config.get("gpuHypothesis")
            or saved.get("gpuSignals") != config.get("gpuSignals")
            or any(original[k] != targets[k] for k in _SIDES)
            or any(saved[k] != config[k] for k in (*_SIDES, "version", "concurrency", "timeout", "warmup", "repeats"))
            or any(saved["optimization"][k] != options[k] for k in ("stream", "gpu"))):
        raise Problem("The workload, destinations, prices or run settings changed. Start a new optimization.")
    levels = saved["optimization"]["levels"]
    observations = None
    if options["goal"] == "goodput" or options.get("maxTpotMs") is not None:
        observations = benchmark_verification._requests(db, original, len(original["names"]), saved["repeats"], levels,
                                                        tokens=options.get("maxTpotMs") is not None)
    report = benchmark_verification.review(db, original, dict(options, levels=levels), observations=observations)
    grades = _check_refinement(db, original, report, observations)
    if not (probe := report.get("refinement")):
        raise Problem("This optimization no longer supports a probe under the reviewed limits.", "not_ready")
    if options["levels"] != sorted({levels[0], probe["lower"], probe["level"], probe["upper"]}):
        raise Problem("Use the original baseline, recommended load, midpoint and adjacent higher load.")
    evidence = [original, grades]
    if observations is not None:
        evidence.append([sorted(point.items()) for point in observations.values()])
    return probe, digest(evidence)


def _check_refinement(db, record, report, observations=None):
    """A missing or edited saved answer must never become a new trial proposal."""
    proposal = report.get("refinement")
    if not proposal:
        return
    if record["state"] == "done" and record["done"] == record["total"] and report["complete"]:
        try:
            passes = benchmark_verification._grades(db, record, len(record["names"]), record["config"]["repeats"],
                                                    report["levels"], observations)
            index = report["settings"]["levels"].index(proposal["lower"])
            side = proposal["side"]
            if passes[0, "before"] <= passes[index, side] <= passes[index + 1, side]:
                return [sorted(items) for items in passes.values()]
        except (Problem, KeyError, ValueError):
            pass
    report.pop("refinement")


@call
def benchmark_result(project, id):
    project = _project(project)
    with traces.store(project) as db:
        result = _live(get(db, id), project)
        stale = _current(db, result) is None
        if result.get("optimization"):
            report = result["optimization"] = benchmark_verification.review(db, result, result["config"]["optimization"], stale=stale)
            if not stale:
                _check_refinement(db, result, report)
                inference_memory.recall(db, result, report)
        if (key := result["config"].get("confirmOf")) and result["state"] in tasks.ENDED:
            try:
                if stale:
                    raise Problem("The original workload changed or is unavailable.")
                result["verification"] = benchmark_verification.compare(db, get(db, key), result)
            except Problem as exc:
                reason = "The original sweep is no longer available." if exc.code == "not_found" else str(exc)
                result["verification"] = dict(status="inconclusive", reason=reason, missingSource=exc.code == "not_found")
                if result["config"].get("gpuReference"):
                    result["verification"]["hardware"] = dict(status="inconclusive", reason="The paired sweeps could not be verified.")
                if result["config"].get("gpuHypothesis"):
                    result["verification"]["hypothesis"] = dict(status="inconclusive", reason="The paired sweeps could not be verified.")
    if stale and result.get("optimization"):
        result["optimization"].pop("refinement", None)
        result["optimization"].update(recommendation=None, reason="The workload changed. Review a fresh run.")
    return dict(result, stale=stale)


@call
def review_optimization(project, id, limits):
    """Change the goal and thresholds on existing evidence without calling either target."""
    allowed = {"goal", "minPassRate", "maxP95Ms", "maxTtftMs", "maxTpotMs", "minRequestsPerSecond"}
    if not isinstance(limits, dict) or limits.keys() - allowed:
        raise Problem("Only the optimization goal and limits can be changed in a review.")
    with traces.store(_project(project)) as db:
        record = get(db, id)
        if record["state"] != "done" or not record.get("optimization") or _current(db, record) is None:
            raise Problem("Choose a completed optimization with unchanged cases.", "not_ready")
        config = record["config"]
        options = benchmark_optimization.settings({**config["optimization"], **limits}, config)
        report = benchmark_verification.review(db, record, options)
        _check_refinement(db, record, report)
        inference_memory.recall(db, record, report)
        return report


def answer_slot(record, level, attempt):
    """Use a contiguous block of attempts per level in the existing answer store."""
    config = record["config"]
    if loop := record.get("readingLoop"):
        level = record["readingMethod"]["concurrency"] if level is None else level
        levels = [r["level"] for r in loop["rounds"]]
        if type(level) is not int or level not in levels:
            raise Problem("Choose a round from this benchmark.")
        return levels.index(level) * config["repeats"] + attempt
    if "optimization" not in config or "readingMethod" in record:
        if level is not None:
            raise Problem("This comparison already pairs the baseline and candidate.")
        return attempt
    levels = config.get("optimization", {}).get("levels", [])
    if type(level) is not int or level not in levels:
        raise Problem("Choose a concurrency level from this benchmark.")
    return levels.index(level) * config["repeats"] + attempt


@call
def benchmark_case(project, id, case, attempt, level=None):
    with traces.store(_project(project)) as db:
        record = get(db, id)
        if not (type(case) is int and 0 <= case < len(record["names"]) and type(attempt) is int
                and 0 <= attempt < record["config"]["repeats"]):
            raise Problem("Choose a case and attempt from this benchmark.")
        slot = answer_slot(record, level, attempt)
        source = _current(db, record)
        row = source[case] if source else {}
        result = dict(name=record["names"][case], prompt=row.get("prompt"), expected=row.get("expected"),
                      before=None, after=None)
        for side, raw in db.execute("SELECT side,answer FROM benchmark_answers WHERE benchmark=? AND item=? AND attempt=?",
                                    (id, case, slot)):
            result[side] = json.loads(raw)
        return result


@call
def cancel_benchmark(project, id):
    project = _project(project)
    with traces.store(project) as db:
        item = _live(get(db, id), project)
        if item["state"] not in tasks.ENDED:
            status = read_json(tasks.place(id) / "status.json") or {}
            if status.get("kind") != "benchmark" or status.get("about", {}).get("projectId") != digest(project):
                raise Problem("Wait for the benchmark worker to start.", "not_ready")
            (tasks.place(id) / "cancel").touch()
    return dict(id=id)


@call
def remove_benchmark(project, id):
    project = _project(project)
    with traces.store(project, writing=True) as db:
        item = _live(get(db, id), project)
        if item["state"] not in tasks.ENDED:
            raise Problem("Stop this benchmark and wait for active requests before removing it.")
        if item.get("readingMethod"):
            db.execute("DELETE FROM reading_inference WHERE result=?", (id,))
        db.execute("DELETE FROM benchmark_answers WHERE benchmark=?", (id,))
        db.execute("DELETE FROM inference_benchmarks WHERE id=?", (id,))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_flags'").fetchone():
            db.execute("DELETE FROM experiment_flags WHERE id=?", (id,))
    return dict(removed=True)


def entries(db, project, *, drafts=True):
    from . import reading_inference

    if not _exists(db):
        return
    if drafts:
        yield from reading_inference.entries(db)
    for key, raw in db.execute("SELECT id,record FROM inference_benchmarks ORDER BY rowid DESC"):
        entry = _live(_record(key, raw), project)
        summary = entry["summary"]
        state = entry["state"]
        status = "running" if state not in tasks.ENDED else "attention"
        detail = entry["reason"]
        if status == "running":
            detail += f" · {entry['done']} of {entry['total']} requests"
        if state == "done" and summary:
            status = "review" if summary["status"] == "review" else "attention"
            detail = f"{summary['paired']} paired · {summary['fixed']} fixed · {summary['regressed']} regressed"
        optimizing = "optimization" in entry["config"] and "readingMethod" not in entry
        if state == "done" and (report := entry.get("optimization")):
            if _current(db, entry) is None:
                status, detail = "stale", "The workload changed · Review a fresh run"
            elif report["settings"]["goal"] == "goodput" and report["recommendation"]:
                # Avoid claiming a winner before inspecting individual saved timings in the full view.
                status, detail = "review", f"Review goodput · {len(report['levels'])} levels tested"
            elif best := report["recommendation"]:
                status = "review"
                label = "Baseline" if best["side"] == "before" else "Candidate"
                detail = f"{label} · Concurrency {best['level']} · {len(report['levels'])} levels tested"
            else:
                detail = "No recommendation · Review limits"
        if "confirmOf" in entry["config"]:
            detail = "Verification · " + detail
        title = f"{entry['before']['model']} → {entry['after']['model']}"
        if method := entry.get("readingMethod"):
            title = f"{entry['before']['model']} · Concurrency {method['original']} → {method['concurrency']}"
            if loop := entry.get("readingLoop"):
                title = f"{entry['before']['model']} · Automatic concurrency test"
                if state == "done":
                    rounds = len(loop["rounds"])
                    detail = f"{rounds} round{'s' if rounds != 1 else ''} · {loop['stop']}"
                    status = "review" if loop["best"] is not None else "attention"
                    if _current(db, entry) is None:
                        status, detail = "stale", "The workload changed · Review a fresh run"
            detail = "Research linked · " + detail
        yield dict(id=key, workspace="inference", kind="optimization" if optimizing else "benchmark", status=status, ref=dict(benchmarkId=key),
                   title=title,
                   subtitle=f"{entry['config']['version'] or 'Refund example'} · {state}",
                   updatedAt=entry["createdAt"], detail=detail)


@call
def recent_benchmarks(project):
    project = _project(project)
    with traces.store(project) as db:
        excluded = set()
        if db and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_flags'").fetchone():
            excluded = {row[0] for row in db.execute("SELECT id FROM experiment_flags WHERE archived=1")}
        return list(islice((entry for entry in entries(db, project, drafts=False) if entry["id"] not in excluded), 3))
