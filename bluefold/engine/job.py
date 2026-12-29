"""Make a job folder that runs without Loopomi, and check that nobody changed it."""

import math
import shutil
import uuid
from pathlib import Path

import yaml

from . import Problem, data, models, thinking, tools
from . import device as devices
from .files import lines, now, read_json, sha, write, write_json


def setting(name, type_, default, text, group="training", low=None, high=None):
    return dict(name=name, type=type_, default=default, min=low, max=high, text=text, group=group)


# One list for the command line, the app's form and the check of what comes back.
SETTINGS = [
    setting("epochs", "number", None, "How many times to go through the training rows. By default as often as it takes to show about 800 rows in all, but at most 20 times and at least 3 times (twice above 1,000 rows, once above 3,000), and preference pairs only once.", low=0.001, high=1000),
    setting("maxSteps", "whole", None, "Number of steps, instead of counting times through the rows. By default it follows from them.", low=1, high=10_000_000),
    setting("batch", "whole", 4, "Rows per step. More rows need more memory.", low=1, high=4096),
    setting("learningRate", "number", 2e-4, "How much each step changes the model. Too high spoils it, too low changes nothing.", low=0),
    setting("loraR", "whole", 16, "Size of the trained part (LoRA rank). Larger can learn more and needs more memory.", low=1, high=1024),
    setting("loraAlpha", "whole", 32, "Strength of the trained part (LoRA alpha). Usually twice its size.", low=1, high=4096),
    setting("maxLength", "whole", 1024, "Longest training row in tokens. A longer row stops the run before training; nothing is cut.", low=8, high=10_000_000),
    setting("evalEvery", "whole", None, "Steps between two checks on the practice rows. By default a tenth of the steps.", low=1, high=10_000_000),
    setting("seed", "whole", 42, "Start value for chance. The same value gives the same order of rows.", low=0, high=2**31 - 1),
    setting("maxNewTokens", "whole", 256, "Longest answer in tokens. A longer answer is cut and marked.", "answers", 1, 1_000_000),
    setting("answersAtOnce", "whole", 32, "How many questions are answered together. More is faster and needs more memory; when memory runs out, Loopomi goes on with half as many. With 1, long answers do not depend on the other questions.", "answers", 1, 256),
    setting("timeLimitMinutes", "number", None, "End the run after this many minutes of training. By default there is no limit.", "watching", 0.01, 1_000_000),
    setting("keepAwake", "yes_no", True, "Keep the Mac from going to sleep by itself while it trains. Closing the lid still puts it to sleep.", "watching"),
    setting("stallSeconds", "number", 120.0, "Never call the run stalled before this many seconds without a step.", "watching", 0),
    setting("stallFactor", "number", 10.0, "Call the run stalled after this many usual steps without a new one.", "watching", 0),
    setting("startSeconds", "number", 600.0, "Seconds allowed for loading the model before the first step.", "watching", 0),
]
DEFAULTS = {s["name"]: s["default"] for s in SETTINGS}


# Only for NVIDIA cards: answer.py --check looks at the card and writes down what TRL has to do differently there, usually nothing.
FLAGS = " $(cat out/flags 2>/dev/null)"
OLDER_CARD = "This NVIDIA card is older than bfloat16, so Loopomi trained in float16."


def trained_in(folder, job):
    """(precision this run was trained in, a sentence if that is not the one in job.json)"""
    if job.get("device") == "cuda" and job.get("dtype") == "bfloat16":
        try:
            found = read_json(Path(folder) / "out/check.json")
        except ValueError:
            found = None
        if isinstance(found, dict) and found.get("dtype") == "float16":  # it may come from another computer, so nothing else counts
            return "float16", OLDER_CARD
    return job.get("dtype"), None


def passes(rows, method):
    """How many times to go through this many training rows, if nobody says.

    Measured with models of 135M and 0.6B and files of 40 to 240 rows: showing about 800 rows in all was never worse than fewer.
    With preference pairs it is the opposite: after 3 passes over 240 pairs the answers no longer belonged to the question.
    """
    if method == "dpo":
        return 1.0
    return float(max(min(20, math.ceil(800 / rows)), 3 if rows <= 1000 else 2 if rows <= 3000 else 1))


def settings(tool, method):
    info = tools.known(tool)
    if tool not in tools.ADAPTERS:
        raise Problem(f"Loopomi does not make jobs for {info['name']}", "not_supported")
    if method not in info["methods"]:
        raise Problem(f"With {info['name']} choose from: {', '.join(info['methods'])}", "not_supported")
    # MLX-LM answers in the model's own bfloat16. There, 28 of 192 short answers of a trained model changed in groups; see checks/at_once.py.
    alone = dict(default=1, max=1, text="MLX-LM answers one question at a time, because its answers change when it is asked several at once.")
    return [dict(s) | (alone if tool == "mlx-lm" and s["name"] == "answersAtOnce" else {}) for s in SETTINGS]


def checked(given):
    """The user's settings on top of the defaults."""
    known = {s["name"]: s for s in SETTINGS}
    result = dict(DEFAULTS)
    for name, value in (given or {}).items():
        if name not in known:
            raise Problem(f"Unknown setting {name}. Choose from: {', '.join(known)}")
        s = known[name]
        if value is None:
            continue
        if s["type"] == "yes_no":
            if not isinstance(value, bool):
                raise Problem(f"{name} must be true or false")
        else:
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or s["type"] == "whole" and value != int(value):
                raise Problem(f"{name} must be a {'whole ' if s['type'] == 'whole' else ''}number")
            if s["min"] is not None and value < s["min"] or s["max"] is not None and value > s["max"]:
                raise Problem(f"{name} must be {'at least ' + format(s['min'], 'g') if s['max'] is None else 'between ' + format(s['min'], 'g') + ' and ' + format(s['max'], ',')}")
            value = int(value) if s["type"] == "whole" else float(value)
        result[name] = value
    return result


def create(project, files, tool, method, model=None, revision=None, model_dir=None, system="", chat_template=None, device=None, note="", settings_=None, tag=None, think=False):
    settings(tool, method)
    info, adapter = tools.known(tool), tools.ADAPTERS[tool]
    o = checked(settings_)
    usual = "metal" if tool == "mlx-lm" else "cuda" if info["label"] == tools.EXPORTS else devices.usual()
    device = device or usual
    if (tool == "mlx-lm" or info["label"] == tools.EXPORTS) and device != usual:
        raise Problem(f"Loopomi makes {info['name']} jobs for computers with NVIDIA cards. Leave out the device" if usual == "cuda" else "MLX-LM always uses the Mac's own graphics chip. Leave out the device")
    if device not in ("cpu", "cuda", "metal"):
        raise Problem("The device must be cpu, cuda or metal")
    if tool == "trl" and method == "dpo" and chat_template:
        raise Problem("TRL's DPO always uses the model's own chat template")

    parts, ignored = data.read_set(*files, method)
    system = (system or "").strip()
    if system and any(r.turns[0].role == "system" for rows in parts.values() for r in rows):
        raise Problem("Some rows already have a system message. Leave out the system prompt, or remove it from the files")
    model, revision, source = models.find_model(model, revision, model_dir)
    if chat_template:
        try:
            template = Path(chat_template).read_text(encoding="utf-8")
        except FileNotFoundError:
            raise Problem(f"File not found: {chat_template}", "not_found") from None
        thinks = None  # the caller's own file is never touched, so Loopomi does not know
    elif source:
        thought = any(thinking.contains(text) for rows in (parts["train"], parts["practice"]) for r in rows for text in (r.response, r.chosen, r.rejected) if text)
        template, thinks = models.shown(Path(source), think or thought)
    else:
        raise Problem("This model is not on this computer. Give its chat template as a file", "not_found")
    if source:
        models.link_model(model, revision, source)

    count, notes = len(parts["train"]), []
    notes += [f"Ignored in the {part} file: {', '.join(names)}" for part, names in ignored.items() if names]
    about = thinking.NOTE if thinks == "off" else thinking.KEPT if thinks == "on" and not think else None
    notes += [about] if about else []
    # TRL's DPO reads the template from the model's folder, so a changed one needs a folder of its own. See linked() in answer.py.
    linked = tool == "trl" and method == "dpo" and template != models.template(Path(source))
    if o["epochs"] is None and not o["maxSteps"]:
        o["epochs"] = passes(count, method)
    if tool == "mlx-lm":
        if ((settings_ or {}).get("answersAtOnce") or 1) > 1:
            notes.append("MLX-LM answers one question at a time, so answersAtOnce is 1.")
        o["answersAtOnce"] = 1
    batches = -(-count // o["batch"])
    steps = o["maxSteps"] or max(1, round(batches * o["epochs"]))
    every = o["evalEvery"] or max(1, steps // 10)
    o.update(maxSteps=steps, evalEvery=every)
    dtype, checkpointing = devices.precision(device, models.parameters(Path(source)) if source else None)
    values = dict(o, method=method, model=model, revision=revision, device=device, dtype=dtype, checkpointing=checkpointing)

    with project.lock():
        if already := project.tagged(tag):  # someone else made it while the files were read
            return dict(run=already["run"], created=False)
        name = project.save_set(parts)
        test = project.save_test(parts["test"]) if "test" in parts else None
        run = project.next_run()
        folder = project.folder(run)
        folder.mkdir(parents=True)
        try:
            turn = [{"role": "system", "content": system}] if system else []
            for part, file in (("train", "train"), ("practice", "validation")):
                write(folder / "data" / f"{file}.jsonl", lines(adapter["rows"](parts[part], turn, method)))
            write(folder / "questions/practice.jsonl", lines(data.questions(parts["practice"])))
            write(folder / "chat_template.jinja", template)
            write(folder / "config.yaml", yaml.safe_dump(adapter["config"](values), sort_keys=False, allow_unicode=True))
            write(folder / "run.sh", (tools.HERE / "templates/run.sh").read_text().replace("@TRAIN@", ('HF_HUB_CACHE="$PWD/out/cache/model" ' if linked else "") + adapter["command"].format(method=method) + (FLAGS if tool == "trl" and device == "cuda" else "")))
            shutil.copyfile(tools.HERE / "templates/answer.py", folder / "answer.py")
            shutil.copyfile(tools.HERE / "templates" / adapter["engine"], folder / "engine.py")
            if "train" in adapter:  # the tool's own steps, see bluefold/trainers.py
                shutil.copyfile(adapter["train"], folder / "train.py")
            shutil.copyfile(tools.lock(tool), folder / "requirements.lock")
            (folder / "answers").mkdir()
            result, detail = tools.check_config(tool, folder)
        except BaseException:
            shutil.rmtree(folder)  # nothing was recorded yet
            raise
        job = dict(
            format="bluefold-job-1",
            jobId=str(uuid.uuid4()),
            createdAt=now(),
            tool=dict(id=tool, name=info["name"], version=info["version"], link=info["link"]),
            configCheck=dict(result=result, detail=detail),
            method=method,
            base=dict(model=model, revision=revision),
            chatTemplate="chat_template.jinja",
            systemPrompt=system,
            device=device,
            **(dict(dtype=dtype) if tool == "trl" or "train" in adapter else {}),
            thinking=thinks,
            linkedModel=linked,
            seed=o["seed"],
            epochs=o["epochs"],
            limits={k: v for k, v in o.items() if k not in ("seed", "epochs")},
            rows={"test": 0, **{k: len(v) for k, v in parts.items()}},
            files=fingerprints(folder),
        )
        write_json(folder / "job.json", job)
        project.add(
            "created", run, origin="made here", tool=tool, toolVersion=info["version"], method=method, model=model, revision=revision,
            set=name, testSet=test, rows=job["rows"], jobId=job["jobId"], jobSha=sha(folder / "job.json"), configCheck=result,
            learningRate=o["learningRate"], settings=o, ignored=ignored, notes=notes, device=device, thinking=thinks, thinkingNote=about, **({"userNote": note} if note else {}), **({"tag": tag} if tag else {}),
        )
    return dict(run=run, created=True)


GIVEN = ("data", "questions", "chat_template.jinja", "config.yaml", "run.sh", "answer.py", "engine.py", "train.py", "requirements.lock")


def fingerprints(folder):
    """Every file that decides what is trained. Test questions come later and are checked on their own."""
    found = {}
    for name in GIVEN:
        path = Path(folder) / name
        for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
            rel = f.relative_to(folder).as_posix()
            if name == "engine.py" and not f.exists() and not f.is_symlink():
                continue  # jobs made before version 0.2 have none
            if f.is_symlink():
                raise Problem(f"{rel} is a link. Bring the file itself")
            if f.is_file() and rel != "questions/test.jsonl" and f.name != ".DS_Store":
                found[rel] = sha(f)
    return found


def verify(folder, job_sha):
    folder = Path(folder)
    if not (folder / "job.json").is_file():
        raise Problem(f"{folder} is not a job folder: job.json is missing", "not_found")
    if sha(folder / "job.json") != job_sha:
        raise Problem("Refused: job.json was changed after the job was made", "changed")
    job, have = read_json(folder / "job.json"), fingerprints(folder)
    changed = sorted(k for k in set(job["files"]) | set(have) if job["files"].get(k) != have.get(k))
    if changed:
        raise Problem(f"Refused: changed after the job was made: {', '.join(changed)}", "changed")
    return job


def adapter_file(folder):
    """The trained model, under the name its tool gives it."""
    return next((p for a in tools.ADAPTERS.values() if (p := Path(folder) / "out" / a["adapter"]).is_file()), None)


def adapter_sha(folder):
    path = adapter_file(folder)
    return sha(path) if path else None
