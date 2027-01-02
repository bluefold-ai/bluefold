"""The yoomi command. Everything it does goes through api.py."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from ..platforms import require_training
from . import Problem, api, tools
from .files import human
from .job import SETTINGS


def show_json(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def table(rows, columns):
    cells = [[title for title, _ in columns]] + [[str(get(r) if get(r) not in (None, "") else "-") for _, get in columns] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    for row in cells:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())


def curve(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    if len(values) < 2:
        return ""
    size = max(1, len(values) / 48)
    picks = [values[int(i * size)] for i in range(min(48, len(values)))]
    low, high = min(picks), max(picks)
    return "".join("▁▂▃▄▅▆▇█"[round((v - low) / ((high - low) or 1) * 7)] for v in picks) + f"  {values[0]:.4g} to {values[-1]:.4g}"


def print_answers(r):
    if "problem" in r:
        print(f"  not used: {r['problem']}")
    elif r.get("note"):
        print(f"  {r['rows']} answers. {r['note']}")
    else:
        print(f"  {r['matches']} of {r['rows']} answers are the same as the right answer")
    if text := (r.get("atOnce") or {}).get("text"):
        print(f"  {text}")


def known_only(row):
    """As in version 0.1: `runs` and `watch` leave out what is not there yet. The API gives null instead."""
    later = ("testQuestions", "note", "userNote", "answers", "practiceLoss", "practiceLossWhy", "warnings", "secondsLeft", "endedBy", "logTail", "tag", "device", "thinking", "thinkingNote")
    return {k: v for k, v in row.items() if k not in later or v not in (None, {})}


def follow(a, task):
    """Show a task until it ends. Leaving does not end it."""
    last, shown = None, not a.json and sys.stderr.isatty()
    try:
        while True:
            if shown:
                count = ""
                if task["total"] and task["done"] is not None:
                    both = [human(task[k]) if task["unit"] == "bytes" else str(task[k]) for k in ("done", "total")]
                    count = f": {both[0]} of {both[1]}"
                if (text := f"  {task['reason']}{count}") != last and task["state"] in ("waiting", "running"):
                    print(f"\r{text:70}", end="", file=sys.stderr, flush=True)
                    last = text
            if task["state"] not in ("waiting", "running"):
                break
            task = api.task(task["id"], 0.3)
    except KeyboardInterrupt:
        print(f"\nStopped watching. It goes on. End it with: yoomi tasks cancel {task['id']}", file=sys.stderr)
        sys.exit(130)
    if last:
        print(f"\r{'':70}\r", end="", file=sys.stderr, flush=True)
    if task["state"] != "done":
        raise Problem(task["reason"], task["code"], task["detail"], task["link"])
    return task["result"]


def cmd_tools(a):
    if a.action in ("install", "remove") and not (a.tool or a.run):
        raise Problem(f"Which tool? For example: yoomi tools {a.action} trl")
    if a.action == "install":
        tool = a.tool or api.run(a.project, a.run)["tool"]
        task = api.install(tool, a.project, a.run) if a.run else api.install(tool)
        if a.detach:
            return show_json(task) if a.json else print(f"Installing. Follow it with: yoomi tasks watch {task['id']}")
        if not a.json:
            print(f"Installing {tool}. This can take a few minutes.")
        done = follow(a, task)
        return show_json(dict(tool=tool, installed=True, folder=done["folder"], size=done["size"])) if a.json else print(f"Installed, {human(done['size'])}")
    if a.action == "remove":
        done = api.remove(a.tool, a.version)
        return show_json(done) if a.json else print(f"Removed {done['tool']} {done['version']}. {human(done['freed'])} freed. Runs made with it are still here")
    rows = [r for r in api.tools() if a.kind in (None, r["kind"])]
    if a.json:
        return show_json(rows)
    table(rows, [("Tool", lambda r: r["id"]), ("For", lambda r: r["kind"]), ("Version", lambda r: r["version"]), ("What Yoomi does", lambda r: r["label"]),
                 ("Installed", lambda r: human(r["size"]) if r["installed"] else "older version" if r["versions"] else "no" if r["installable"] else None),
                 ("Runs here", lambda r: ", ".join(m for m, x in r["runs"].items() if x["canRun"])),
                 ("Methods", lambda r: ", ".join(r["methods"])), ("Hardware", lambda r: r["hardware"]), ("Licence", lambda r: r["license"]), ("", lambda r: " ".join(filter(None, (r["what"], r["note"])))), ("Link", lambda r: r["link"])])
    for r in rows:
        if r.get("tested"):
            print(f"\n{r['name']} was tested with: {r['tested']}" + (f". {r['differs']}" if r.get("differs") else ""))


def cmd_models(a):
    if a.action != "list" and not a.name:
        raise Problem(f"Which model? For example: yoomi models {a.action} " + ("FOLDER" if a.action == "add" else "HuggingFaceTB/SmolLM2-135M-Instruct"))
    if a.action == "add":
        found = api.add_model(a.name, a.as_)
        return show_json(found) if a.json else print(f"Added {found['name']}, revision {found['revision']}")
    if a.action == "download":
        if a.yes:
            require_training()
        about = api.model_info(a.name, a.revision)
        if not a.json:
            print(f"{about['name']} at {about['revision']}\n  {human(about['size'])}, {human(about['left']) if about['left'] else 'nothing'} still to download\n"
                  f"  Licence: {about['license'] or 'not given'}\n  {about['link']}")
            if about["needsPermission"]:
                print("  You need its owner's permission. Ask for it on that page")
        if not a.yes:
            return show_json(about) if a.json else print("Nothing was downloaded. To download it, add --yes")
        task = api.download(a.name, about["revision"])
        if a.detach:
            return show_json(task) if a.json else print(f"Downloading. Follow it with: yoomi tasks watch {task['id']}")
        found = follow(a, task)
        return show_json(found) if a.json else print(f"Downloaded to {found['folder']}")
    rows = api.models()
    if a.json:
        return show_json(rows)
    if not rows:
        return print("No models on this computer yet. Add one with: yoomi models add FOLDER")
    table(rows, [("Model", lambda r: r["name"]), ("Size", lambda r: human(r["size"])), ("Licence", lambda r: r["license"]), ("Chat template", lambda r: "yes" if r["chatTemplate"] else "no"),
                 ("From", lambda r: r["from"]), ("Revision", lambda r: r["revision"])])


def cmd_tasks(a):
    if a.action != "list" and not a.id:
        raise Problem("Which task? See: yoomi tasks")
    if a.action == "watch":
        result = follow(a, api.task(a.id))
        return show_json(result) if a.json else print("Done")
    if a.action == "cancel":
        task = api.cancel(a.id)
        return show_json(task) if a.json else print(f"{a.id}: {task['reason']}")
    rows = api.tasks()
    if a.json:
        return show_json(rows)
    if not rows:
        return print("No tasks")
    table(rows, [("Task", lambda r: r["id"]), ("State", lambda r: r["state"]), ("", lambda r: r["reason"])])


def cmd_settings(a):
    rows = api.settings(a.tool, a.method)
    if a.json:
        return show_json(rows)
    table(rows, [("Setting", lambda r: flag(r["name"])), ("Default", lambda r: r["default"]), ("", lambda r: r["text"])])


def cmd_check(a):
    result = api.check_files(a.train, a.practice, a.test, a.method)
    if a.json:
        return show_json(result)
    print("  {train} training, {practice} practice and {test} test rows".format(**result["rows"]))
    for part, names in result["ignored"].items():
        if names:
            print(f"  Ignored in the {part} file: {', '.join(names)}")


def asked(a):
    if a.file:
        try:
            rows = []
            for n, line in enumerate(a.file.read_text(encoding="utf-8-sig").split("\n"), 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise Problem(f"{a.file.name} is not JSON Lines: {e.msg}: line {n} column {e.colno}") from None
            return rows
        except ValueError as e:
            raise Problem(f"{a.file.name} is not JSON Lines: {e}") from None
    if not a.question:
        raise Problem("Give a question, or --file with one per line")
    return a.question


def subject(a):
    if a.run:
        return dict(project=a.project, run=a.run)
    if a.model_dir:
        found = api.add_model(a.model_dir)
        return dict(model=found["name"], revision=found["revision"])
    return dict(model=a.model, revision=a.revision)


def cmd_ask(a):
    task = api.ask(asked(a), **subject(a), base=a.base, system=a.system, max_new_tokens=a.max_new_tokens, tool=a.tool, thinking=a.thinking)
    result = follow(a, task)
    if a.json:
        return show_json(result)
    for r in result["answers"]:
        print((f"{r['id']}: " if len(result["answers"]) > 1 else "") + r["response"] + ((" [cut]" if r["response"] else "[cut off while thinking]" if r.get("thinking") else "[cut]") if r["capped"] else ""))


def cmd_tokens(a):
    result = follow(a, api.count_tokens(asked(a), **subject(a), system=a.system, max_new_tokens=a.max_new_tokens or 0, thinking=a.thinking))
    if a.json:
        return show_json(result)
    print(f"  {len(result['counts'])} questions, the longest has {result['longest']} tokens. The model takes {result['limit'] or 'an unknown number'}")
    for r in result["counts"]:
        if r["tooLong"]:
            print(f"  {r['id']}: {r['tokens']} tokens is too long")


def cmd_new(a):
    if a.system and a.system_file:
        raise Problem("Use --system or --system-file, not both")
    system = a.system_file.read_text(encoding="utf-8") if a.system_file else a.system or ""
    made = api.create_run(
        a.project, a.train, a.practice, a.test, a.tool, a.method, model=a.model, revision=a.revision, model_dir=a.model_dir, system=system,
        chat_template=a.chat_template, device=a.device, note=a.note or "", settings={s["name"]: getattr(a, s["name"]) for s in SETTINGS if getattr(a, s["name"]) is not None}, tag=a.tag, thinking=a.thinking,
        **({"on": a.on} if getattr(a, "on", None) else {}),
    )
    name = made["run"]
    if a.json:
        return show_json(made)
    print(f"{name} is ready in {made['folder']}" if made["created"] else f"{name} was already made with this tag, in {made['folder']}")
    print("  {train} training, {practice} practice and {test} test rows".format(**made["rows"]))
    for text in made["notes"]:
        print(f"  {text}.")
    if differs := next(t["differs"] for t in api.tools() if t["id"] == a.tool):
        print(f"  {differs}")
    if tools.TOOLS[a.tool]["label"] == tools.EXPORTS:
        print(f"  Config: {made['configCheck']}\n  This job's pinned packages are for NVIDIA cards. Copy the folder to such a computer and run: bash run.sh")
    else:
        print(f"  Next: yoomi run {name}" + (f" --on {a.on}" if getattr(a, "on", None) else ""))
    if made["testQuestionsUsed"]:
        print("  These test questions were already used, so they cannot be released to this run.")


def cmd_set_test(a):
    result = api.set_test(a.project, a.run, a.test)
    if a.json:
        return show_json(result)
    print(f"{a.run} has {result['rows']} test questions, kept back until: yoomi release {a.run}")
    if result["ignored"]:
        print(f"  Ignored in the file: {', '.join(result['ignored'])}")


def cmd_limit(a):
    if (a.minutes is None) == (not a.none):
        raise Problem("Give the minutes, or --none for no limit")
    status = api.set_time_limit(a.project, a.run, a.minutes)
    show_json(dict(run=a.run, status=known_only(status))) if a.json else print(f"{a.run}: " + (f"at most {a.minutes:g} minutes" if a.minutes else "no time limit"))


def span(seconds):
    return f"{round(seconds)} seconds" if seconds < 90 else f"{round(seconds / 60)} minutes" if seconds < 5400 else f"{seconds / 3600:.1f} hours"


def watch(a, name):
    last, count, told, warned = None, 0, 0, []
    while True:
        status = api.run(a.project, name)
        found = api.metrics(a.project, name, count)
        rows, count = found["rows"], found["next"]
        over = status["state"] in ("ready", "finished", "failed", "stopped", "unknown")
        if a.json:
            show_json(dict(run=name, status=known_only(status), metrics=rows))
        else:
            head = (status["state"], status.get("reason"))
            if head != last:
                print(f"{name}: {status['state']}. {status.get('reason') or ''}", flush=True)
                last = head
            for r in rows:
                shown = {"loss": "loss", "evalLoss": "practice loss"}
                values = [f"{text} {r[k]:.4g}" if r[k] is not None else f"{text} not a number" for k, text in shown.items() if k in r]
                print(f"  step {r['step']} of {status.get('totalSteps') or '?'}  " + "  ".join(values), flush=True)
            for text in status["warnings"] if not over else []:
                if text.split(",")[-1] not in warned:  # the time left changes with every look, the limit does not
                    print("Warning: " + text, flush=True)
                    warned.append(text.split(",")[-1])
            if status["secondsLeft"] and time.monotonic() - told > 30:
                print(f"  about {span(status['secondsLeft'])} left", flush=True)
                told = time.monotonic()
        if over or getattr(a, "once", False):
            break
        time.sleep(1)
    if getattr(a, "once", False) and not over:
        return status
    if not a.json and status["state"] != "ready":
        print(f"Result: {api.practice_text(status['practiceLoss'])}. {status['practiceLossWhy']}")
        if status.get("note"):
            print(status["note"])
        for text in status["warnings"]:
            print("Warning: " + text)
        if status["state"] == "failed" and status.get("logTail"):
            print(f"Last lines of {Path(status['folder']) / 'log.txt'}:\n  " + "\n  ".join(status["logTail"][-5:]))
    return status


def cmd_run(a):
    api.start(a.project, a.run)
    if a.detach:
        return show_json(dict(run=a.run, started=True)) if a.json else print(f"{a.run} started. Follow it with: yoomi watch {a.run}")
    try:
        status = watch(a, a.run)
    except KeyboardInterrupt:
        print(f"\nStopped watching. The run goes on. End it with: yoomi stop {a.run}", file=sys.stderr)
        return 130
    if status["state"] != "finished":
        return 1
    if not a.json:
        print(f"Next: yoomi answer {a.run}")


def cmd_watch(a):
    try:
        watch(a, a.run)
    except KeyboardInterrupt:
        return 130


def cmd_stop(a):
    status = api.stop(a.project, a.run)
    show_json(dict(run=a.run, status=known_only(status))) if a.json else print(f"{a.run}: {status['state']}. {status['reason']}")


def cmd_answer(a):
    result = follow(a, api.answer(a.project, a.run, "test" if a.test else "practice", a.base))
    if a.json:
        return show_json(result)
    print(f"{a.run}: {result['part']} questions answered in {result['file']}")
    print_answers(result)


def cmd_release(a):
    result = api.release(a.project, a.run)
    if a.json:
        return show_json(result)
    print(f"{result['questions']} test questions released to {a.run}. They are now used and cannot be released again.")
    print(f"Next: yoomi answer {a.run} --test")


def cmd_import(a):
    if a.job:
        if a.metrics or a.adapter or a.answers or a.to:
            raise Problem("Use --job alone")
        result = api.import_job(a.project, a.job)
    elif a.to:
        if not a.answers or a.metrics or a.adapter:
            raise Problem("--to adds an answers file to a run: yoomi import --to RUN --answers FILE [--part test]")
        result = api.import_answers(a.project, a.to, a.answers, a.part)
    else:
        result = api.import_run(a.project, a.metrics, a.adapter, a.answers, a.part, a.name or "", a.data_set)
    if a.json:
        return show_json(result)
    if a.to:
        print(f"{a.to}: {a.part} answers added")
        return print_answers(result)
    print(f"{result['run']}: {result['state']}. {result['reason']}")
    if result.get("note"):
        print(f"  {result['note']}")
    if result.get("origin"):
        print(f"  {result['origin'].capitalize()}" + (f". Read as {result['metricsFrom']}" if result["metricsFrom"] else ""))
    rows = api.metrics(a.project, result["run"])["rows"]
    for field, title in (("loss", "Training loss"), ("evalLoss", "Practice loss")):
        if text := curve(rows, field):
            print(f"  {title:14} {text}")
    print(f"  Result: {api.practice_text(result['practiceLoss'])}. {result['practiceLossWhy']}")
    found = result.get("answers") or {}
    for r in [found] if "part" in found else found.values():
        print_answers(r)


def cmd_runs(a):
    rows = api.runs(a.project)
    if a.json:
        return show_json([known_only(r) for r in rows])
    if not rows:
        return print("No runs yet. Start with: yoomi new")
    result = lambda r: api.practice_text(r["practiceLoss"]) if r["practiceLoss"] else None  # noqa: E731
    score = lambda r: next((f"{x['matches']} of {x['rows']}" if not x.get("note") else "too few" for k, x in r["answers"].items() if k == "practice"), None)  # noqa: E731
    loss = lambda r: f"{r['practiceLossBefore']:.3g} to {r['practiceLossAfter']:.3g}" if r["practiceLossAfter"] is not None and r["practiceLossBefore"] is not None else None  # noqa: E731
    table(rows, [("Run", lambda r: r["run"]), ("State", lambda r: r["state"]), ("Result", result), ("Practice loss", loss), ("Practice answers", score),
                 ("Test questions", lambda r: r.get("testQuestions")), ("Tool", lambda r: f"{r['tool']} {r['method']}" if r.get("tool") else "made elsewhere, settings not checked"),
                 ("Data", lambda r: r["set"]), ("Made", lambda r: r["createdAt"][:16]), ("Reason", lambda r: r.get("reason") or r.get("note"))])


def cmd_results(a):
    found = api.read_results(a.file)
    if a.json:
        return show_json(found)
    print(f"{found['tool'].capitalize() if found['tool'] == 'table' else found['tool']} {found['toolVersion'] or ''}".strip())
    table(found["results"], [("Model", lambda r: r["model"]), ("Task", lambda r: r["task"]), ("Metric", lambda r: r["metric"]), ("Questions", lambda r: r["questions"]),
                             ("With a score", lambda r: r["scored"]), ("Average", lambda r: f"{r['average']:.4g}" if r["average"] is not None else None), ("Repeats", lambda r: r["repeats"] if r["repeats"] > 1 else None), ("Groups", lambda r: r["groups"])])
    for text in found["notes"]:
        print(f"  {text}.")


UNCERTAIN, NOT_COMPARED = 3, 2


def cmd_compare(a):
    try:
        found = api.compare(a.old, a.new, a.project, a.metric, a.task, a.model, a.new_metric, a.new_task, a.new_model, True if a.lower_is_better else None)
    except Problem as e:
        e.exit = NOT_COMPARED  # 1 would look like a verdict
        raise
    except Exception as e:  # noqa: BLE001 - neither may a mistake in Yoomi
        failed = Problem(f"Something in Yoomi went wrong ({type(e).__name__})", "tool_failed", detail=str(e))
        failed.exit = NOT_COMPARED
        raise failed from e
    if a.json:
        show_json(found)
    else:
        score = (lambda v: f"{v:.1%}") if found["kind"] == "right_wrong" else (lambda v: f"{v:.4g}")
        print({"better": "Better", "worse": "Worse", "uncertain": "Still uncertain"}[found["verdict"]] + f". {found['sentence']}")
        name = lambda s: " ".join(str(s[k]) for k in ("model", "metric") if s[k]) or Path(s["file"]).name  # noqa: E731
        print(f"  Average {score(found['before'])} ({name(found['old'])}) to {score(found['after'])} ({name(found['new'])})")
        print(f"  {found['counted'].capitalize()}: {found['better']} better, {found['worse']} worse, {found['same']} the same")
        if found["gain"] and found["verdict"] == "better":
            print(f"  Sure of a gain of at least {found['gain']['atLeast']:.1f} percentage points")
        elif found["gain"] and found["verdict"] == "worse":
            print(f"  Sure of a loss of at least {-found['gain']['atMost']:.1f} percentage points")
        for text in found["notes"]:
            print(f"  {text}.")
        print(f"  {found['cannotKnow']}\n  Every changed question: {found['changedFile']}")
    if a.fail_if and found["verdict"] == "uncertain":
        return UNCERTAIN
    return int(a.fail_if is not None and found["verdict"] == "worse")


def cmd_comparisons(a):
    rows = api.comparisons(a.project)
    if a.json:
        return show_json(rows)
    if not rows:
        return print("No comparisons yet. Start with: yoomi compare OLD NEW")
    table(rows, [("Comparison", lambda r: r["id"]), ("Verdict", lambda r: r["verdict"]), ("Better", lambda r: r["better"]), ("Worse", lambda r: r["worse"]), ("Same", lambda r: r["same"]),
                 ("Old", lambda r: Path(r["old"]["file"]).name if "old" in r else None), ("New", lambda r: Path(r["new"]["file"]).name if "new" in r else None)])


def flag(name):
    return "--" + re.sub(r"([A-Z])", lambda m: "-" + m[1].lower(), name)


def yes_no(text):
    if text not in ("yes", "no"):
        raise argparse.ArgumentTypeError("yes or no")
    return text == "yes"


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON")
    common.add_argument("--project", default=".", help="project folder (default: this folder)")
    p = argparse.ArgumentParser(prog="yoomi", description="Run post-training tools and keep every run.")
    p.add_argument("--version", action="version", version=api.version())
    sub = p.add_subparsers(required=True, metavar="command")
    known = list(tools.ADAPTERS)

    def add(name, call, text):
        s = sub.add_parser(name, help=text, description=text, parents=[common])
        s.set_defaults(call=call)
        return s

    def files(s):
        s.add_argument("--train", type=Path, required=True, help="training rows (JSON Lines or CSV)")
        s.add_argument("--practice", type=Path, required=True, help="practice rows, used to choose between versions")
        s.add_argument("--test", type=Path, help="test rows, kept back until yoomi release. They can come later: yoomi set-test")
        s.add_argument("--method", default="sft", choices=["sft", "dpo"])

    def model(s):
        s.add_argument("--model", help="base model, for example HuggingFaceTB/SmolLM2-135M-Instruct")
        s.add_argument("--revision", help="full 40-character commit of the base model")
        s.add_argument("--model-dir", type=Path, help="folder with the base model on this computer")

    def question(s):
        s.add_argument("question", nargs="?")
        s.add_argument("--file", type=Path, help="JSON Lines with a prompt or messages, and an id")
        s.add_argument("--run", help="ask this run instead of a base model")
        model(s)
        s.add_argument("--system", help="system prompt (default: the run's own, or none)")
        s.add_argument("--max-new-tokens", type=int)
        s.add_argument("--thinking", action="store_true", help="let a model that can think do so before it answers")

    s = add("tools", cmd_tools, "list, install or remove the tools")
    s.add_argument("action", nargs="?", choices=["list", "install", "remove"], default="list")
    s.add_argument("tool", nargs="?")
    s.add_argument("--run", help="install the version this run was made with")
    s.add_argument("--kind", choices=["train", "evaluate", "watch", "data", "serve"], help="only tools for this part of the job")
    s.add_argument("--version", help="with remove: which version")
    s.add_argument("--detach", action="store_true", help="return at once")

    s = add("models", cmd_models, "list the base models here, add a folder, or download one")
    s.add_argument("action", nargs="?", choices=["list", "add", "download"], default="list")
    s.add_argument("name", nargs="?", help="folder to add, or name to download")
    s.add_argument("--as", dest="as_", metavar="NAME", help="with add: the name to use")
    s.add_argument("--revision")
    s.add_argument("--yes", action="store_true", help="with download: start after showing size and licence")
    s.add_argument("--detach", action="store_true", help="return at once")

    s = add("tasks", cmd_tasks, "installs, downloads and answers that are going on")
    s.add_argument("action", nargs="?", choices=["list", "watch", "cancel"], default="list")
    s.add_argument("id", nargs="?")

    s = add("settings", cmd_settings, "what can be set for a run")
    s.add_argument("--tool", default="trl", choices=known)
    s.add_argument("--method", default="sft")

    files(add("check", cmd_check, "read the three files without making a run"))
    s = add("ask", cmd_ask, "ask a base model or a finished run. The model stays loaded for five minutes")
    question(s)
    s.add_argument("--base", action="store_true", help="with --run: the model as it was before training")
    s.add_argument("--tool", choices=known)
    question(add("tokens", cmd_tokens, "count the tokens of questions"))

    s = add("new", cmd_new, "make a job folder from three files, a tool, a method and a base model")
    files(s)
    s.add_argument("--tool", default="trl", choices=known)
    model(s)
    s.add_argument("--system", help="system prompt, used in training and answering")
    s.add_argument("--system-file", type=Path)
    s.add_argument("--chat-template", type=Path, help="Jinja file; default: the model's own")
    s.add_argument("--device", choices=["cpu", "cuda", "metal"], help="default: an NVIDIA card or the graphics chip of a Mac, if there is one")
    s.add_argument("--thinking", action="store_true", help="leave thinking on in a model that thinks before it answers")
    for x in SETTINGS:
        default = "" if x["default"] is None else f" (default {'yes' if x['default'] is True else format(x['default'], 'g')})"
        s.add_argument(flag(x["name"]), dest=x["name"], type={"whole": int, "number": float, "yes_no": yes_no}[x["type"]], help=x["text"].replace("%", "%%") + default)
    s.add_argument("--tag", help="a name of your own for this run. The same tag again returns the same run")
    s.add_argument("--note", help="a note to yourself, shown in yoomi runs --json")

    s = add("run", cmd_run, "start training and follow it")
    s.add_argument("run")
    s.add_argument("--detach", action="store_true", help="return at once")
    s = add("watch", cmd_watch, "follow a run")
    s.add_argument("run")
    s.add_argument("--once", action="store_true", help="show the status and all metrics once")
    add("stop", cmd_stop, "stop a run").add_argument("run")
    s = add("set-test", cmd_set_test, "give a run its test questions, or other ones, until yoomi release")
    s.add_argument("run")
    s.add_argument("--test", type=Path, required=True)
    s = add("limit", cmd_limit, "change the time limit of a run, also while it trains")
    s.add_argument("run")
    s.add_argument("minutes", type=float, nargs="?")
    s.add_argument("--none", action="store_true", help="no limit")
    s = add("answer", cmd_answer, "answer the practice questions, or the test questions after yoomi release")
    s.add_argument("run")
    s.add_argument("--test", action="store_true", help="answer the released test questions")
    s.add_argument("--base", action="store_true", help="answer with the model as it was before training")
    add("release", cmd_release, "give the test questions to one run, once").add_argument("run")
    s = add("import", cmd_import, "bring in a run from another computer or another tool")
    s.add_argument("--job", type=Path, help="a job folder that ran on another computer")
    s.add_argument("--metrics", type=Path, help="trainer_log.jsonl, logging.jsonl, metrics.jsonl or trainer_state.json")
    s.add_argument("--adapter", type=Path, help="folder with adapter_config.json and adapter_model.safetensors")
    s.add_argument("--answers", type=Path, help="answers in the save_answers.py format")
    s.add_argument("--part", choices=["practice", "test"], default="practice", help="which questions the answers belong to")
    s.add_argument("--to", metavar="RUN", help="add the answers to this run")
    s.add_argument("--data-set", help="data set the answers belong to (default: the latest)")
    s.add_argument("--name", help="a note to yourself")
    add("runs", cmd_runs, "every run ever made")
    s = add("results", cmd_results, "what a file with results holds: lm-eval, Inspect, promptfoo, CSV, JSON or JSON Lines")
    s.add_argument("file", type=Path)
    s = add("compare", cmd_compare, "is the new result better than the old one? Without training")
    s.description += ". Exit codes with --fail-if: 0 passed, 1 the condition is true, 3 still uncertain, 2 could not be compared"
    s.add_argument("old", type=Path)
    s.add_argument("new", type=Path, nargs="?", help="leave it out if one file holds both models")
    for what in ("metric", "task", "model"):
        s.add_argument(f"--{what}", help=f"which {what}, if there is more than one")
        s.add_argument(f"--new-{what}", help=f"the {what} on the new side, if it has another name")
    s.add_argument("--lower-is-better", action="store_true")
    s.add_argument("--fail-if", choices=["worse", "not-better"], help="for a release: a nonzero exit code when this is the case")
    add("comparisons", cmd_comparisons, "every comparison ever made in this project")
    return p


# What to type next, for errors that have an answer on the command line.
HINTS = {"not_installed": "yoomi tools install NAME"}


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return a.call(a) or 0
    except (Problem, OSError) as e:
        e = e if isinstance(e, Problem) else Problem(str(e), "file_error")
        if a.json:
            show_json(e.as_dict())
        else:
            more = "".join(f"\n  {x}" for x in ((e.detail or "").splitlines()[-6:] + ([e.link] if e.link else []) + ([f"Try: {HINTS[e.code]}"] if e.code in HINTS else [])))
            print(f"yoomi: {e}{more}", file=sys.stderr)
        return getattr(e, "exit", 1)


if __name__ == "__main__":
    sys.exit(main())
