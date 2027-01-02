"""Answers: get them, check them against the questions, and release test questions once."""

import re
import shutil
import time
from collections import Counter
from pathlib import Path

from . import Problem, data, hold, job, judge, models, tasks, thinking, tools
from .files import digest, is_locked, lines, read_json, read_lines, sha, write
from .project import Project
from .run import environment, refresh


def align(rows, path):
    """Every question answered exactly once, and nothing else. Returns the answers in question order."""
    path = Path(path)
    if not path.is_file():
        raise Problem(f"File not found: {path}", "not_found")
    try:
        found = read_lines(path)
        counts = Counter(r["id"] for r in found)
        if any(not isinstance(r["response"], str) for r in found):
            raise ValueError("response must be text")
    except (ValueError, KeyError, TypeError) as e:
        raise Problem(f"{path.name}: each line needs an id and a response ({e})") from None
    want = {r.id: r for r in rows}
    for text, bad in (
        ("missing", want.keys() - counts.keys()),
        ("answered twice", {k for k, n in counts.items() if n > 1}),
        ("not among the questions", counts.keys() - want.keys()),
    ):
        if bad:
            raise Problem(f"{path.name}: {len(bad)} IDs {text}, for example {sorted(map(str, bad))[0]}")
    for r in found:
        meta = r.get("meta") or {}
        if "inputHash" in meta and meta["inputHash"] != digest(want[r["id"]].question):
            raise Problem(f"{path.name}: the answer to {r['id']} was made for a different question")
    by_id = {r["id"]: r for r in found}
    return [by_id[r.id] for r in rows]


def same(row, answer):
    """A right answer that contains thinking is compared without it, because the model's thinking is kept apart."""
    said = answer["response"].strip()
    return bool(said) and not answer.get("capped") and said in (row.right.strip(), thinking.after(row.right).strip())


def count(rows, found):
    """How many answers are the same text as the right answer. Not a verdict."""
    right = sum(same(r, a) for r, a in zip(rows, found, strict=True))
    note = None if len(rows) >= judge.ENOUGH else f"{len(rows)} answers are too few to judge. At least {judge.ENOUGH} are needed."
    return dict(rows=len(rows), matches=None if note else right, note=note)


def groups(path):
    """{question: (group, its size)} of a file of answers, or None if it does not say. An answer without a group was given alone."""
    if not path.is_file():
        return None
    found = {}
    for r in read_lines(path):
        meta = r.get("meta")
        if not isinstance(meta, dict) or "promptHash" not in meta:
            return None
        group = meta.get("group")
        found[r["id"]] = (group["key"], group["size"]) if group else (r["id"], 1)
    return found


def at_once(project, run, part):
    """How many questions were asked together on each side, and whether both sides were asked in the same groups."""
    try:
        sides = {name: groups(file_of(project, run, part, base)) for name, base in (("trained", False), ("before", True))}
    except (ValueError, KeyError, TypeError):  # brought in from elsewhere
        return None
    if not any(sides.values()):
        return None
    sizes = lambda found: {str(n): c for n, c in sorted(Counter(size for _, size in found.values()).items(), reverse=True)} if found else None  # noqa: E731
    result = dict(sameWay=None, trained=sizes(sides["trained"]), before=sizes(sides["before"]), text=None)
    if all(sides.values()) and sides["trained"].keys() == sides["before"].keys():
        other = [k for k, v in sides["trained"].items() if v != sides["before"][k]]
        result["sameWay"] = not other
        if other:
            said = [", ".join(map(str, sorted({found[k][1] for k in other}, reverse=True))) for found in sides.values()]
            result["text"] = (f"{len(other)} of {len(sides['trained'])} questions were not answered in the same way on both sides. Asked at once with the trained model: {said[0]}. "
                              f"Before training: {said[1]}. This happens when memory runs out on the second side. Long answers can differ a little because of it.")
    return result


def keep(project, run, part, path, base=False):
    """Check an answers file and write the count into the history."""
    rows = project.part(run, part)
    result = dict(count(rows, align(rows, path)), atOnce=at_once(project, run, part))
    name = part + ("-before" if base else "")
    # A total alone cannot distinguish a fix from a regression elsewhere.
    # Keep the fingerprint in history only. Older projects have counts only.
    evidence = {"practiceSha": sha(path)} if part == "practice" else {}
    with project.lock():
        project.add("answered", run, part=name, **result, **evidence)
    return dict(run=run, part=name, file=str(path), **result)


def needs_finished(project, run):
    made = project.made(run)
    status = refresh(project, run)
    # A run made elsewhere may not show how it ended. Its practice answers are enough to choose it.
    if not status or not (status["state"] == "finished" or status["state"] == "unknown" and made["origin"] != "made here"):
        raise Problem(f"{run} has not finished training (it is {status['state'] if status else 'ready'})", "not_ready")
    return made


def file_of(project, run, part, base=False):
    return project.folder(run) / "answers" / f"{part}{'-before' if base else ''}.jsonl"


def answer(project, run, part="practice", base=False):
    """Start answering all practice questions, or the test questions after their release."""
    if part not in ("practice", "test"):
        raise Problem("The part must be practice or test")
    folder = project.folder(run)
    made = needs_finished(project, run)
    if made["origin"] != "made here" or not (folder / "job.json").is_file():
        raise Problem(f"{run} was made elsewhere. Get its answers there and import them", "not_supported")
    if part == "test" and project.used().get(project.test(run)[0].key) != run:
        raise Problem(f"The test questions have not been released to {run}", "test_questions")
    environment(folder)
    if not base and job.adapter_sha(folder) != refresh(project, run)["adapter"]:
        raise Problem("The trained model in out/ was changed after training", "changed")
    spec = read_json(folder / "job.json")
    models.here(spec["base"]["model"], spec["base"]["revision"])
    name = part + ("-before" if base else "")
    id = f"answer-{digest(str(project.root.resolve()))[:8]}-{run}-{name}"
    if not (is_locked(tasks.place(id) / "alive")):
        hold.refuse_if_busy()
    return tasks.begin("answer", dict(project=str(project.root), run=run, part=part, base=base), dict(root=str(project.root), run=run, part=part, base=base),
                       id=id, total=len(project.part(run, part)), unit="questions")


def work(task, root, run, part, base):
    project = Project(root)
    folder = project.folder(run)
    if part == "practice" or not (folder / "questions/test.jsonl").is_file():
        write(folder / f"questions/{part}.jsonl", lines(data.questions(project.part(run, part))))
    env = environment(folder)

    def wait():
        task.check()
        time.sleep(0.2)

    def line(text):
        if m := re.match(r"answered ([\d,]+) / ([\d,]+)", text):
            task.tell("Answering", total=int(m[2].replace(",", "")), done=int(m[1].replace(",", "")))
        elif text == "Measuring the time of one answer.":
            task.tell("Measuring the time of one answer")

    task.tell("Waiting for the computer")
    with hold.computer(f"the answers of {run}", wait, kind="answer", project=root, run=run, env=str(env)) as lock:
        task.tell("Loading the model")
        code, last = task.run(["bash", "run.sh", "answer", part, *(["--base"] if base else [])], line, cwd=folder, env=tools.clean_env(BLUEFOLD_ENV=str(env)), pass_fds=(lock.fileno(),))
    if code:
        raise judge.no_memory("\n".join(last)) or Problem("The questions could not be answered", "tool_failed", detail="\n".join(last[-8:]))
    return keep(project, run, part, file_of(project, run, part, base), base)


def listing(project, run, part="practice", base=False):
    """Every question with the right answer and the model's, to look at one by one."""
    if part not in ("practice", "test"):
        raise Problem("The part must be practice or test")
    made = project.made(run)
    if not made.get("set"):
        raise Problem("This run has no questions", "not_found")
    path = file_of(project, run, part, base)
    if not path.is_file():
        raise Problem(f"{run} has no answers to these questions yet", "not_ready")
    rows = project.part(run, part)
    return [dict(id=r.id, question=r.question, right=r.right, response=a["response"], thinking=a.get("thinking"), matches=same(r, a), tokens=a.get("tokens"), inputTokens=a.get("inputTokens"), ms=a.get("ms"), capped=a.get("capped"))
            for r, a in zip(rows, align(rows, path), strict=True)]


def set_test(project, run, path):
    """Test questions for a run that has none yet, or others instead of the ones it has, until they are released."""
    ignored = set()
    rows = data.read(path, ignored=ignored, part="test")
    system = (read_json(project.folder(run) / "job.json") or {}).get("systemPrompt")
    if system and any(r.turns[0].role == "system" for r in rows):
        raise Problem("Some rows have a system message, and this run already has a system prompt. Remove it from the file")
    project.give_test(run, rows, sorted(ignored))
    return dict(run=run, rows=len(rows), ignored=sorted(ignored))


def release(project, run):
    """Give the test questions to one run, chosen on its practice results. Once.

    After that both sides can answer them: the trained model, and with `base` the same model before training.
    """
    made = needs_finished(project, run)
    folder = project.folder(run)
    rows = project.rows(made["set"], "practice")
    try:
        align(rows, folder / "answers/practice.jsonl")
    except Problem:
        raise Problem("Get the practice answers first and choose on those", "not_ready") from None
    questions = data.questions(project.use_test(run, "released"))
    path = folder / "questions/test.jsonl"
    write(path, lines(questions))
    return dict(run=run, questions=len(questions), file=str(path))


def bring(project, run, path, part):
    """Answers that were made somewhere else."""
    made = project.made(run)
    rows = project.part(run, part) if made.get("set") else None
    if rows is None:
        raise Problem("This run has no questions to check the answers against")
    align(rows, path)
    if part == "test" and set(project.used().get(r.key) for r in rows) != {run}:
        # Answering test questions uses them, released or not.
        project.use_test(run, "answered before release")
    target = project.folder(run) / "answers" / f"{part}.jsonl"
    if target.exists():
        raise Problem(f"{run} already has {part} answers", "not_ready")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    return keep(project, run, part, target)
