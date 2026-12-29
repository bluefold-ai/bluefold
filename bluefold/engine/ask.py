"""Single questions to a model that stays loaded, and counting tokens.

Questions are files, so any process can ask, watch and cancel. One process of ours takes them in order and passes them
to a tool's own Python, which holds the model. It leaves after a few minutes without a question.
"""

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import Problem, data, device, hold, judge, models, tasks, tools
from .files import awake, home, is_locked, locked, now, read_json, write_json
from .job import adapter_sha, trained_in
from .project import Project
from .run import environment, refresh

IDLE = float(os.environ.get("BLUEFOLD_IDLE_SECONDS", 300))  # how long a model stays loaded without a question
SERVE = tools.HERE / "templates/serve.py"


def subject(model=None, revision=None, project=None, run=None, base=False, tool=None, think=False):
    """What to load: a base model, or a run with the version of the tool it was made with."""
    if run is None:
        name, commit, source = models.here(model, revision)
        runs = [t for t in ("mlx-lm", "trl", *tools.ADAPTERS) if tools.TOOLS[t]["label"] == tools.RUNS]
        able = runs if tool is None else [t for t in runs if t == tool]
        if not able:
            raise Problem(f"Loopomi does not answer with {tools.known(tool)['name']}", "not_supported")
        found = next((t for t in able if tools.can_run(t) is None and tools.ready(t)), None)
        if not found:
            raise Problem("Install TRL or MLX-LM first" if tool is None else f"Install {tools.known(tool)['name']} first", "not_installed")
        spec = dict(base=dict(model=name, revision=commit), template=(shown := models.shown(source, think))[0], thinking=shown[1], adapter=None, system="")
        env, place, dtype = tools.find(found), device.usual(), None
    else:
        project = Project(project)
        folder = project.folder(run)
        made = project.made(run)
        job = read_json(folder / "job.json")
        if not job or made["origin"] != "made here":
            raise Problem(f"{run} was made elsewhere, so Loopomi does not know how to load it", "not_supported")
        name, commit, source = models.here(job["base"]["model"], job["base"]["revision"])
        if think and job.get("thinking") == "off":
            raise Problem(f"{run} was trained without thinking, so it answers without it. Ask the model by its name, or make a run with thinking")
        found, env = job["tool"]["id"], environment(folder)
        # It answers where it was trained. A run brought in from a computer with an NVIDIA card may not find one here.
        place, dtype = job.get("device", "cpu"), trained_in(folder, job)[0]
        if place not in ("cpu", device.usual()):
            place, dtype = device.usual(), None
        if tools.can_run(found):
            raise Problem(tools.can_run(found), "not_supported")
        status = refresh(project, run) or {}
        if not base and status.get("state") != "finished":
            raise Problem(f"{run} has not finished training (it is {status.get('state', 'ready')})", "not_ready")
        trained = None
        if status.get("state") == "finished":
            if adapter_sha(folder) != status.get("adapter"):
                raise Problem("The trained model in out/ was changed after training", "changed")
            trained = str(folder / "out")
        spec = dict(base=dict(model=name, revision=commit), template=(folder / "chat_template.jinja").read_text(encoding="utf-8"), thinking=job.get("thinking"), adapter=trained,
                    system=job["systemPrompt"], limit=job["limits"]["maxNewTokens"], sha=status.get("adapter"))
    spec.update(tool=found, env=str(env), engine=tools.ADAPTERS[found]["engine"], device="metal" if found == "mlx-lm" else place,
                dtype=dtype or device.precision(place, models.parameters(source))[0], maxTokens=models.longest(source), name=name)
    return spec


def with_system(rows, system):
    turn = [{"role": "system", "content": system.strip()}] if system and system.strip() else []
    if turn and any(r.turns[0].role == "system" for r in rows):
        raise Problem("Some questions already have a system message. Leave out the system prompt")
    return [dict(id=r.id, messages=turn + [t.model_dump() for t in r.turns], answer=r.right) for r in rows]


def refuse_test_questions(project, run, rows):
    """Test questions work once, through a release. Asking one here would show its answer early."""
    project = Project(project)
    used, kept = project.used(), project.kept_back()
    if bad := next((r for r in rows if r.key in kept and (run is None or used.get(r.key) != run)), None):
        raise Problem(f"The question {bad.id!r} is one of this project's test questions. They are kept back until they are released to a run", "test_questions")


def ask(questions, model=None, revision=None, project=None, run=None, base=False, system=None, max_new_tokens=None, tool=None, think=False):
    rows = data.asked(questions)
    if project is not None:
        refuse_test_questions(project, run, rows)
    spec = subject(model, revision, project, run, base, tool, think)
    limit = max_new_tokens or spec.pop("limit", None) or 256
    if not isinstance(limit, int) or limit < 1:
        raise Problem("The longest answer must be a whole number of tokens")
    asked = with_system(rows, spec["system"] if system is None else system)
    hold.refuse_if_busy()
    id = f"ask-{uuid.uuid4().hex[:10]}"
    tasks.tidy()
    about = dict(model=spec["name"], revision=spec["base"]["revision"], tool=spec["tool"], run=run, project=str(Path(project).absolute()) if project else None, base=bool(base or run is None))
    with locked(home() / "tasks" / f".{id}.lock"), locked(home() / "tasks/.asking.lock"):
        tasks.write_new(id, "ask", about, dict(spec=spec, questions=asked, limit=limit, base=bool(base)), len(asked), "questions", "Waiting for the model")
        if not is_locked(home() / "asking.lock"):
            tasks.detach(["bluefold.engine.ask"], home() / "asking.log", lambda: is_locked(home() / "asking.lock"))
    return tasks.view(id)


def waiting():
    """Questions nobody has answered yet, oldest first."""
    found = []
    for file in (home() / "tasks").glob("ask-*/status.json"):
        status = read_json(file)
        if status and status["state"] not in tasks.ENDED:
            found.append((file.stat().st_mtime, file.parent.name))
    return [name for _, name in sorted(found)]


class Loaded:
    """The tool's own process with the model in it."""

    def __init__(self, spec):
        self.key = key_of(spec)
        self.log = tempfile.TemporaryFile("w+")
        self.place = tempfile.TemporaryDirectory(prefix="bluefold-")
        self.child = subprocess.Popen(
            [str(Path(spec["env"]) / "bin/python"), str(SERVE), spec["engine"]], cwd=self.place.name, text=True, encoding="utf-8",
            env=tools.clean_env(HF_HOME=str(Path(self.place.name) / "hf"), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false"),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
        )
        self.lines = queue.Queue()
        threading.Thread(target=self.listen, daemon=True).start()
        self.say({**{k: spec[k] for k in ("base", "template", "adapter", "device", "dtype", "thinking", "maxTokens")}, "target": str(Path(self.place.name) / "base")})

    def listen(self):
        for line in self.child.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def say(self, value):
        try:
            self.child.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
            self.child.stdin.flush()
        except BrokenPipeError:
            pass  # reading its last lines says why

    def hear(self, check):
        while True:
            check()
            try:
                line = self.lines.get(timeout=0.05)
            except queue.Empty:
                continue
            if line is None:
                self.child.wait()
                self.log.seek(0)
                log = self.log.read()
                raise judge.no_memory(log) or Problem("The model could not be used", "tool_failed", detail="\n".join(log.splitlines()[-8:]))
            return json.loads(line)

    def end(self):
        self.child.kill()
        self.child.wait()
        self.place.cleanup()


def key_of(spec):
    return json.dumps([spec[k] for k in ("env", "base", "template", "adapter", "device", "dtype", "thinking")] + [spec.get("sha")])


def serve():
    """Take questions in order until nobody has asked for a while."""
    model, last = None, awake()
    with locked(home() / "asking.lock", wait=2) as mark:  # someone may be looking at this very moment
        if not mark:
            return
        while True:
            for id in waiting():
                model = one(tasks.Task(id), model)
                last = awake()
            close = home() / "tasks/.close"
            if awake() - last > IDLE or hold.wanted() or close.exists():
                with locked(home() / "tasks/.asking.lock"):  # nobody can ask while we decide to leave
                    if not waiting():
                        close.unlink(missing_ok=True)
                        if model:
                            model[0].end()
                            model[1].__exit__(None, None, None)
                        mark.close()
                        return
            time.sleep(0.05)


def one(task, model):
    if task.status["state"] in tasks.ENDED:
        return model
    request = read_json(task.folder / "request.json")
    spec = request["spec"]
    result = dict(model=spec["name"], device=spec["device"], answers=[])
    try:
        task.check()
        if model and model[0].key != key_of(spec):
            model[0].end()
            model[1].__exit__(None, None, None)
            model = None
        if not model:

            def wait():
                task.tell("Waiting for the computer")
                task.check()
                time.sleep(0.2)

            place = hold.computer("a loaded model", wait, kind="loaded", env=spec["env"], model=spec["name"])
            place.__enter__()
            task.tell("Loading the model", state="running", at_once=True)
            model = (Loaded(spec), place)
            try:
                model[0].hear(task.check)
            except BaseException:
                model[0].end()
                place.__exit__(None, None, None)
                model = None
                raise
        task.tell("Answering", state="running", done=0, at_once=True)
        for q in request["questions"]:
            model[0].say(dict(messages=q["messages"], limit=request["limit"], base=request["base"]))
            said = model[0].hear(task.check)
            if "tooLong" in said:
                raise Problem(f"The question {q['id']!r} has {said['tooLong']} tokens. With {request['limit']} for the answer that is more than the {spec['maxTokens']} this model can take", "too_long")
            result["answers"].append(dict(id=q["id"], **said))
            task.tell(done=len(result["answers"]), result=result, at_once=True)
        end = dict(state="done", reason="Done", result=result)
    except tasks.Cancelled:
        end = dict(state="cancelled", reason="Cancelled by you", code="cancelled")
        busy = True
    except Exception as e:  # noqa: BLE001 - the person who asked has to hear about it
        end = dict(state="failed", **tasks.failure(e))
        busy = not isinstance(e, Problem) or e.code != "too_long"
    else:
        busy = False
    task.tell(**end, endedAt=now(), at_once=True)
    (task.folder / "request.json").unlink(missing_ok=True)
    if model and busy:  # it may still be in the middle of an answer
        model[0].end()
        model[1].__exit__(None, None, None)
        model = None
    return model


def close_model():
    """Take the loaded model out of memory now. Questions that are already waiting are answered first."""
    lock = home() / "asking.lock"
    if not is_locked(lock):
        return dict(closed=False)
    (home() / "tasks/.close").touch()
    end = time.monotonic() + 30
    while is_locked(lock) and time.monotonic() < end:
        time.sleep(0.05)
    (home() / "tasks/.close").unlink(missing_ok=True)
    return dict(closed=not is_locked(lock))


def count_tokens(questions, model=None, revision=None, project=None, run=None, system=None, max_new_tokens=0, limit=None, think=False):
    rows = data.asked(questions)
    spec = subject(model, revision, project, run, base=True, think=think)
    asked = with_system(rows, spec["system"] if system is None else system)
    return tasks.begin("count", dict(model=spec["name"], revision=spec["base"]["revision"], run=run),
                       dict(env=spec["env"], base=spec["base"], template=spec["template"], questions=asked, room=int(max_new_tokens or 0), limit=limit or spec["maxTokens"]),
                       total=len(asked), unit="questions")


def work(task, env, base, template, questions, room, limit):
    """Counts with the tokenizer only, so it needs no model in memory and does not wait for a run."""
    request, target = task.folder / "count.json", task.folder / "counts.json"
    write_json(request, dict(base=base, template=template, questions=questions))

    def line(text):
        if text.startswith('{"done"'):
            task.tell(done=json.loads(text)["done"])

    task.tell("Counting")
    try:
        code, last = task.run([str(Path(env) / "bin/python"), str(SERVE), "count", str(request), str(target)], line, cwd=task.folder,
                              env=tools.clean_env(HF_HOME=str(task.folder / "hf"), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="true"))
        if code:
            raise Problem("The tokens could not be counted", "tool_failed", detail="\n".join(last[-8:]))
        counts = [dict(id=id, tokens=n, tooLong=bool(limit) and n + room > limit) for id, n in read_json(target)]
    finally:
        request.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        tools.shutil.rmtree(task.folder / "hf", ignore_errors=True)
    task.tell(done=len(counts))
    return dict(counts=counts, longest=max(c["tokens"] for c in counts), limit=limit, tooLong=sum(c["tooLong"] for c in counts))


if __name__ == "__main__":
    os.chdir("/")
    serve()
    sys.exit()
