"""Local post-training inspection. Reading a report never starts a trainer or SSH task."""

import json
import math
from collections import defaultdict
from pathlib import Path

from . import computers, diagnosis, logs, metric_loop, traces, training_hardware
from .engine import Problem, tasks
from .engine.api import call, shown
from .engine.files import digest, read_json, read_lines
from .engine.project import Project
from .training_discovery import inspect_recipe, recipe_file
from .training_metrics import chart_series, readings
from .training_signals import analyze

_TOOLS = {"trl": "TRL", "mlx-lm": "MLX-LM", "axolotl": "Axolotl", "llamafactory": "LlamaFactory",
          "ms-swift": "ms-swift", "unsloth": "Unsloth"}
_NUMBERS = ("batch", "maxSteps", "epochs", "learningRate", "loraR", "loraAlpha", "maxLength", "evalEvery", "seed")
_GUIDE = """Write explanations in English. Preserve source text, identifiers and values.
Review this post-training snapshot. Use only the listed measurements. Identify one observed pattern with a metric and step, a tentative explanation, a single controlled experiment and how to check it against the baseline. If evidence is missing, ask for that measurement first. Training metrics alone do not establish quality. Do not tune against final test results. Do not run tools or give commands. Return short strings for observation, hypothesis, experiment and check."""


def _numbers(source, fields):
    return {key: n for key in fields if type(n := (source or {}).get(key)) in (int, float)
            and -2**53 < n < 2**53 and math.isfinite(n)}


def _practice(row):
    """Only aggregate practice scores. Test answers and verdicts stay out of tuning."""
    answers = row.get("answers") or {}
    return {key: _numbers(answers[key], ("matches", "rows")) for key in ("practice", "practice-before") if answers.get(key)}


def _experiment(findings, settings):
    """One portable plan for the desktop, external logs and remote mirrors."""
    checks = {
        "validation_rise": "Compare both runs on the same practice questions. Look for at least one fix and no regressions.",
        "time_limit": "Check that training and validation both finish within the original time limit.",
        "not_a_number": "Check that loss stays finite through the failing step before extending the run.",
        "out_of_memory": "Check that the same hardware can finish training. A smaller batch changes the total examples seen.",
    }
    finding = next((item for item in findings if item["change"]), None)
    if not finding:
        return None
    setting, after = next(iter(finding["change"].items()))
    before = settings[setting]
    fixed = {k: v for k, v in settings.items() if k != setting}
    return dict(code=finding["code"], setting=setting, before=before, after=after,
                fixed=fixed, check=checks.get(finding["code"], finding["action"]))


def _report(recipe, series, row=None):
    row = row or {}
    result = analyze(series, recipe["method"], recipe["settings"], row.get("endedBy"))
    validated = list(readings(series))
    charts = chart_series(validated)
    hardware = training_hardware.analyze(validated, recipe["settings"])
    screen = hardware["diagnosis"]
    if screen and screen["change"] and not any(f["level"] != "info" for f in result["findings"]):
        # A batch trial goes through the same reviewed, immutable draft path as a loss finding.
        result["findings"].insert(0, dict(code=screen["code"], stage="train", level="warning", title=screen["title"],
                                          detail=screen["observation"], action=screen["check"], change=screen["change"],
                                          evidence=screen["signals"], step=screen["lastStep"]))
    if result["step"] is None and charts:
        result["step"] = max(chart["lastStep"] for chart in charts)
    data = _numbers(row.get("rows"), ("train", "practice"))
    practice = _practice(row)
    return dict(**result, recipe=recipe, data=data, practice=practice, state=row.get("state"), metricSeries=charts,
                analysis=metric_loop.training(validated), hardware=hardware,
                remote=bool(row.get("computer")), experiment=_experiment(result["findings"], recipe["settings"]),
                trial=None, comparison=None, review=None)


def agent_facts(report):
    """No raw tag names, file paths, free text, prompts or external trainer names."""
    recipe = report["recipe"]
    facts = dict(method=recipe["method"], tuning=recipe["tuning"], settings=recipe["settings"],
                 rows=report["data"], practice=report["practice"], metrics=report["metrics"],
                 signals=[f["code"] for f in report["findings"]])
    if hardware := training_hardware.summary(report["hardware"]):
        facts["hardware"] = hardware
    return facts


def _preview(report, identity):
    metric_loop.attach_packet(report["analysis"], "training", identity)
    facts = agent_facts(report)
    hardware = facts.get("hardware")
    message = _GUIDE + "\n\n" + json.dumps(facts, indent=2, allow_nan=False)
    report["review"] = dict(message=message, stamp=digest([identity, message])) if report["metrics"] or report["findings"] or hardware else None
    return report


def _example():
    """A fixed synthetic log, processed by the same diagnostics as the user's logs."""
    name = "Receipt assistant"
    recipe = dict(framework="TRL", method="SFT", tuning="LoRA", signals=["Simulated training configuration"], notes=[],
                  settings=dict(learningRate=0.0002, maxSteps=120, batch=4, loraR=16, seed=42))
    checks = [2.30, 1.45, 1.07, 1.12, 1.26]
    training = [2.25, 1.86, 1.55, 1.31, 1.15, 1.02, 0.91, 0.84, 0.76, 0.70, 0.61, 0.55, 0.48]
    series = {"loss": [(i * 10, loss, None) for i, loss in enumerate(training)],
              "eval_loss": [(i * 30, loss, None) for i, loss in enumerate(checks)]}
    series["eval_mean_token_accuracy"] = [(i * 30, value, None) for i, value in enumerate([0.38, 0.65, 0.78, 0.75, 0.71])]
    examples = {
        "mean_token_accuracy": [0.36, 0.44, 0.52, 0.60, 0.66, 0.71, 0.76, 0.79, 0.82, 0.85, 0.88, 0.90, 0.91],
        "entropy": [2.4, 2.0, 1.8, 1.7, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
        "grad_norm": [1.1, 1.4, 1.2, 1.8, 1.2, 1.3, 1.1, 0.9, 1.0, 0.8, 0.7, 0.6, 0.5],
        "learning_rate": [0.0002 * (12 - i) / 12 for i in range(13)],
        "num_tokens": [i * 20480 for i in range(13)],
        "step_time": [0.8, 0.7, 0.6, 0.58, 0.57, 0.58, 0.63, 0.57, 0.59, 0.55, 0.56, 0.54, 0.56],
        "gpu/memory_total_gib": [24] * 13,
        "gpu/utilization_pct": [42, 77, 82, 83, 81, 82, 80, 85, 83, 83, 84, 85, 84],
        "gpu/power_w": [99, 170, 172, 179, 176, 177, 181, 185, 189, 193, 186, 181, 184],
        "tokens_per_second": [2560, 2926, 3413, 3531, 3593, 3531, 3251, 3593, 3471, 3724, 3657, 3793, 3657],
        "gpu/memory_gib": [12.8, 16.1, 16.2, 16.3, 16.3, 16.5, 16.2, 16.3, 16.4, 16.2, 16.4, 16.3, 16.4],
    }
    for tag, values in examples.items():
        series[tag] = [(i * 10, value, None) for i, value in enumerate(values)]
    return name, recipe, series


def _read(path):
    if not isinstance(path, str) or not path.strip():
        raise Problem("Choose a training folder, recipe or log.")
    target = Path(path).expanduser().absolute()
    if target.is_symlink() or not (target.is_dir() or target.is_file()):
        raise Problem("Choose the original training folder, recipe or log.", "not_found")
    suffix = target.suffix.lower()
    if target.is_file():
        if recipe_file(target):
            return "Recipe", {}
        if suffix in (".safetensors", ".pt", ".bin", ".ckpt", ".gguf", ".pth", ".pkl"):
            raise Problem("Choose training logs or a recipe file instead of weights.")
    return logs.read(target, raw=True)


@call
def training_log(path=None, run=None, tags=None, example=False):
    """Show the charts and analyze one explicit run from the same read, before downsampling."""
    if example is True:
        name, recipe, series = _example()
        result = logs.display(".", "Simulated SFT", {name: series}, ["loss", "eval_loss"])
        snapshots = []
        for step, _, _ in series["loss"]:
            # Replay only the measurements available at this point. A final
            # stopping recommendation must not leak into earlier steps.
            visible = {tag: [p for p in points if p[0] <= step] for tag, points in series.items()}
            state = "finished" if step == recipe["settings"]["maxSteps"] else "running"
            snapshots.append(_report(recipe, visible, dict(rows=dict(train=960, practice=40), state=state)))
        result.update(path="", focus=name, workflow=snapshots[-1], snapshots=snapshots)
        return result
    kind, raw = _read(path)
    clean = {name: {k: p for k, values in series.items() if (p := logs.clean(values))} for name, series in raw.items()}
    result = logs.display(path, kind or "Training folder", {n: r for n, r in clean.items() if r}, tags)
    if run is not None and (not isinstance(run, str) or run not in raw):
        raise Problem("The selected log is no longer available. Choose another run.", "not_found")
    selected = run if run is not None else result["runs"][0]["name"] if result["runs"] else next(iter(raw), None)
    # Database run names are labels, never paths to another recipe.
    database = any(label in kind for label in ("MLflow", "Trackio"))
    recipe = (dict(framework=None, method=None, tuning=None, settings={}, notes=[], signals=[])
              if database else inspect_recipe(result["path"], selected))
    report = _report(recipe, raw.get(selected, {}))
    # Add named reward components to the explorer only after explicit chart selection.
    # They cannot influence diagnoses, review requests, saved runs or recommendations.
    if isinstance(tags, list):
        requested = {key: values for key, values in raw.get(selected, {}).items() if key in tags}
        named = [entry for entry in readings(requested, named=True) if entry[2].startswith("rewards/") and entry[2].endswith(("/mean", "/std"))]
        report["metricSeries"].extend(chart_series(named))
    if not database and selected and Path(result["path"]).is_dir() and selected != Path(result["path"]).name and not recipe["method"]:
        # A script beside outputs/ may belong to a different run. Surface a
        # root-level hint separately and keep its settings out of diagnostics.
        hint = inspect_recipe(result["path"])
        if hint["method"]:
            report["projectHint"] = " · ".join(v for v in (hint["framework"], hint["method"], hint["tuning"]) if v)
    result.update(focus=selected, workflow=_preview(report, [result["path"], selected]))
    return result


def _parent(row, rows, project):
    """A recorded draft link and matching inputs are both required for a paired comparison."""
    parts = str(row.get("tag") or "").split("/")
    if len(parts) != 3 or parts[0] != "trial" or len(parts[2]) != 64 or row.get("state") != "finished":
        return None
    source = next((r for r in rows if r["run"] == parts[1]), None)
    if not source or source.get("state") != "finished" or not row.get("set") or computers.where(project, source["run"]):
        return None
    if any(row.get(k) != source.get(k) for k in ("set", "method", "tool", "toolVersion", "model", "revision", "device")):
        return None
    before, after = source.get("settings") or {}, row.get("settings") or {}
    changed = [k for k in before.keys() | after.keys() if before.get(k) != after.get(k)]
    if len(changed) != 1 or changed[0] not in ("maxSteps", "learningRate", "batch"):
        return None
    key = changed[0]
    scores = []
    for item in (source, row):
        practice = _practice(item).get("practice", {})
        scores.append(dict(**practice, **_numbers(item, ("practiceLossAfter",))))
    return dict(run=source["run"], setting=key, before=before[key], after=after[key], scores=scores)


@call
def training_workflow(project, run):
    """Observe stored runs and the local progress mirror for an active remote run."""
    from . import training_trial

    p = Project(project)
    p.made(run)
    rows = p.runs()
    row = shown(p, next(r for r in rows if r["run"] == run), set())
    row.update(computer=computers.where(p, run), exported=computers.exports(row["tool"]))
    folder = p.folder(run)
    if row["computer"] and row["state"] == "ready":
        folder = tasks.place(computers.id_of(p, run))
        live = read_json(folder / "live.json", {}) or {}
        row.update({k: live[k] for k in ("state", "step") if k in live})
    metrics = folder / "metrics.jsonl"
    points = defaultdict(list)
    if metrics.is_file():
        for entry in read_lines(metrics):
            for key, value in entry.items():
                if key != "step":
                    points[key].append((entry.get("step"), value))
            for key in entry.get("notANumber", []):
                points[key].append((entry.get("step"), math.nan))
    made = row["origin"] == "made here"
    recipe = dict(framework=_TOOLS.get(row["tool"]), method={"sft": "SFT", "dpo": "DPO"}.get(row["method"]),
                  tuning="LoRA" if made else None, settings=_numbers(row["settings"], _NUMBERS),
                  signals=["Yoomi job settings"] if made else [], notes=[])
    report = _report(recipe, points, row)
    if made:
        report["trialOptions"] = training_trial.options(project, row)
        if not row["computer"]:
            report["comparison"] = _parent(row, rows, p)
        if report["comparison"]:
            # A linked candidate needs paired review before proposing further changes from its loss curve.
            report["experiment"] = None
        else:
            report["trial"] = training_trial.offer(project, row, report["findings"])
    return _preview(report, [str(p.root), run])


@call
def draft_training_trial(project, run, stamp, approved=False, change=None, candidate=None):
    from . import training_trial

    return training_trial.draft(project, run, stamp, approved, change, candidate)


@call
def review_training(run, stamp, agent, project=None, path=None, model=None, effort=None, approved=False):
    if approved is not True or bool(project) == bool(path):
        raise Problem("Review the training summary and choose one source before sending it.")
    if project:
        report = training_workflow(project, run)
        folder = Path(project)
    else:
        report = training_log(path, run)["workflow"]
        target = Path(path).expanduser()
        folder = target if target.is_dir() else target.parent
    packet = report["review"]
    if not packet or packet["stamp"] != stamp:
        raise Problem("Training data changed. Review the latest summary before sending it.", "not_ready")
    fields = ("observation", "hypothesis", "experiment", "check")
    schema = diagnosis._object(**dict.fromkeys(fields, diagnosis.TEXT))
    reply = diagnosis._request(folder.resolve(), packet, stamp, packet["message"], agent, model, effort, schema, "analysis")
    return {key: traces.field(reply[key], 900, "a short explanation", multiline=True) for key in fields}
