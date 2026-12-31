"""A bounded training loop running in the existing detached improvement worker."""

import time
from difflib import unified_diff

from . import (
    agents,
    computers,
    diagnosis,
    platforms,
    reading_training,
    spent,
    traces,
    training_comparison,
)
from .engine import Problem, job, judge, models, tasks, tools
from .engine.api import call
from .engine.files import digest, home, locked, now, read_json, sha, write, write_json
from .engine.project import Project
from .engine.run import environment

_GOALS = ("quality", "memory", "speed")
_AXES = ("batch", "learningRate", "maxSteps")
_STALE = "The job, evidence, plan or destination changed. Preview the training loop again."


def _bounds(setting, values, goal, runs, minutes):
    if goal not in _GOALS or setting not in ("auto", *_AXES):
        raise Problem("Choose an optimization goal and one supported training parameter.")
    if type(runs) is not int or not 1 <= runs <= 8 or type(minutes) is not int or not 1 <= minutes <= 1440:
        raise Problem("Choose 1 to 8 trials and 1 to 1,440 whole minutes.")
    if values is not None:
        if setting == "auto" or not isinstance(values, list) or not 1 <= len(values) <= 8:
            raise Problem("Choose one parameter and enter one to eight trial values.")
        for value in values:
            if type(value) not in (int, float) or not 0 < value < 2**53:
                raise Problem("Choose positive trial values.")
            job.checked({setting: value})


def _source(p, run, *, verify_answers):
    reasons = []
    events = p.events()
    side = training_comparison._snapshot(p, run, events, reasons)
    if reasons:
        raise Problem(reasons[0], "not_ready")
    fields, ended = side["fields"], side["ended"]
    if ended.get("endedBy") != "done" or ended.get("step") != fields["maxSteps"]:
        raise Problem("Choose a baseline that completed every scheduled step.", "not_ready")
    if len(side["rows"]) < judge.ENOUGH:
        raise Problem(f"Use at least {judge.ENOUGH} practice questions for paired comparisons.", "not_ready")
    if (fields["toolVersion"] != tools.known(fields["tool"])["version"]
            or fields["dependencies"] != sha(tools.lock(fields["tool"]))):
        raise Problem("Restore the trainer version and dependencies used for this run.", "changed")
    if len({row.key for row in side["rows"]}) != len(side["rows"]):
        raise Problem("Use distinct practice questions before starting a training loop.", "not_ready")
    splits = {e["run"]: e.get("testSet") for e in events if e["event"] in ("created", "test given")}
    used = {e["run"] for e in events if e["event"] == "test used"}
    if run in used or splits.get(run) and any(splits.get(r) == splits[run] for r in used):
        raise Problem("The held-out set was already released. Attach fresh questions before starting a loop.", "not_ready")
    answered = any(e["event"] == "answered" and e.get("part") == "practice" for e in side["events"])
    evidence = []
    if answered and verify_answers:
        records = training_comparison._records(p, side, False, evidence)
        if any(item["capped"] for item in records):
            raise Problem("Some practice answers hit the token limit. Collect uncapped baseline answers first.", "not_ready")
    path = p.folder(run) / "metrics.jsonl"
    training_comparison._plain(p.root, path)
    sent = next((e for e in reversed(side["events"]) if e["event"] == "sent"), {})
    return dict(fields=fields, answered=answered, sent=sent, proof=digest([fields, ended, sent, splits.get(run), evidence,
                sha(path) if path.is_file() else None, p.made(run)["jobSha"]]))


def _recipient(agent, model, effort):
    if not isinstance(agent, str) or (effort is not None and not isinstance(effort, str)):
        raise Problem("Choose a configured planner.")
    info = agents.wanted(agent, model, effort)
    profile = agents.active_profile(agent)
    return digest([agent, model, effort, profile.cache_key if profile else None, info.get("name"),
                   info.get("program"), info.get("address"), info.get("model"),
                   read_json(home() / "agents.json", {}).get(agent) if info.get("own") else None])


@call
def training_loop_preview(project, run, on=None, goal="quality", setting="auto", values=None,
                          runs=3, minutes=60, agent="fixed", model=None, effort=None, reading_draft=None):
    """Local preview only. No trainer, remote connection or model invocation."""
    return _preview(project, run, on, goal, setting, values, runs, minutes, agent, model, effort, reading_draft)[0]


def _preview(project, run, on, goal, setting, values, runs, minutes, agent, model, effort, reading_draft=None):
    from . import training_policy

    platforms.require_training()
    _bounds(setting, values, goal, runs, minutes)
    if not isinstance(run, str) or (on is not None and (not isinstance(on, str) or not on.strip())):
        raise Problem("Choose a baseline and a training computer.")
    p = Project(project)
    made = p.made(run)
    if made.get("origin") != "made here" or not made.get("settings"):
        raise Problem("Choose a training job created in this project.", "not_supported")
    selection = None
    if reading_draft is not None:
        if (on is not None or agent != "fixed" or model or effort or goal != "quality" or setting != "maxSteps"
                or not values or len(values) != runs or not isinstance(reading_draft, str)):
            raise Problem("Review one local trial per listed step limit with the fixed planner.")
        selection = reading_training.loop_selection(p, run, reading_draft, values)
    target = computers.loop_target(on) if on else None
    if target:
        if made["tool"] == "mlx-lm":
            raise Problem("MLX-LM runs on this Mac. Choose a CUDA trainer for a remote loop.", "not_supported")
        if f"{made['model']}@{made['revision']}" in models.added():
            raise Problem("The model is only available locally. Choose a model the GPU host can download.", "not_supported")
    else:
        if computers.where(p, run) or computers.exports(made["tool"]):
            raise Problem("Choose a saved NVIDIA GPU computer for this run.", "not_supported")
        environment(p.folder(run))
        models.here(made["model"], made["revision"])
    last = next((e for e in reversed(p.events()) if e["event"] == "sent" and e["run"] == run), {})
    source = _source(p, run, verify_answers=not target or last.get("target") == target)
    fresh = bool(target and (source["sent"].get("target") != target or not source["answered"]))
    identity = _recipient(agent, model, effort)
    plan = training_policy.proposal(project, run, goal, setting, values, [], fresh=fresh, reading_draft=reading_draft)
    packet = dict(target=target, needsReference=fresh, trainRows=made["rows"]["train"],
                  practiceRows=made["rows"]["practice"], **plan)
    if selection:
        packet["reading"] = selection
        # Never authorize an intermediate value omitted from the approval dialog.
        if plan["candidates"] and [item["after"] for item in plan["candidates"]] != values:
            raise Problem("A step limit is no longer available. Check prior trials or choose fewer limits.", "changed")
    packet["stamp"] = digest([str(p.root.resolve()), run, source["proof"], goal, setting, values, runs, minutes,
                              identity, packet, [e["run"] for e in p.events() if e["event"] == "created"]])
    if selection:
        # Creating a session consumes this exact approval even if the user
        # cancels while the baseline is still being scored, before trial one.
        previous = sorted(path.name for path in (p.root / "improve").glob("improve-*"))
        packet["stamp"] = digest([packet["stamp"], previous])
    return packet, source, identity


@call
def start_training_loop(project, run, stamp, approved=False, on=None, goal="quality", setting="auto",
                        values=None, runs=3, minutes=60, agent="fixed", model=None, effort=None, reading_draft=None):
    """Start only the reviewed loop. A fresh target gets a separate matched reference."""
    from . import improve

    if approved is not True:
        raise Problem("Review and approve the training loop and its budget.", "needs_permission")
    p = Project(project)
    with locked(p.root / "improve" / ".start.lock"):
        packet, source, identity = _preview(project, run, on, goal, setting, values, runs, minutes, agent, model, effort, reading_draft)
        if stamp != packet["stamp"]:
            raise Problem(_STALE, "changed")
        if not packet["candidates"]:
            raise Problem(packet["diagnosis"], "not_ready")
        target, fresh = packet["target"], packet["needsReference"]
        loop = dict(goal=goal, setting=setting, values=values, target=target, needsReference=fresh,
                    baseline=None if fresh else run, phase="Checking the baseline", stamp=stamp,
                    source=source["proof"], recipient=identity,
                    deadline=time.time() + 60 * minutes)
        if "reading" in packet:
            loop["reading"] = packet["reading"]
        return improve.start(project, run, agent, runs, minutes, model=model, effort=effort, on=on, loop=loop)


def _config_diff(p, original, candidate):
    """Record the actual isolated trainer patch. No arbitrary executable edits in automatic mode."""
    specs = []
    for run in (original, candidate):
        spec = job.verify(p.folder(run), p.made(run)["jobSha"])
        specs.append({key: value for key, value in spec["files"].items() if key != "config.yaml"})
    if specs[0] != specs[1]:
        raise Problem("The trainer code or inputs changed. Review the generated job.", "changed")
    a, b = ((p.folder(run) / "config.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
            for run in (original, candidate))
    patch = "".join(unified_diff(a, b, "a/config.yaml", "b/config.yaml", n=0))
    if not patch:
        raise Problem("The training configuration did not change. No job was launched.", "not_ready")
    return patch


def checkpoint(p, session):
    # A project can be copied from elsewhere. A project file alone must not authorize
    # continuing work on this machine or changing the approved recipient or budget.
    write_json(tasks.place(session["id"]) / "loop.json", dict(project=str(p.root.resolve()), state=digest(session)))


def _authorized(p, session):
    identity = session["id"]
    mark = read_json(tasks.place(identity) / "loop.json")
    if mark != dict(project=str(p.root.resolve()), state=digest(session)):
        raise Problem("This plan changed or was approved elsewhere. Preview a new training loop.", "changed")
    target = session["loop"]["target"]
    if target:
        computers.check_target(session["on"], target)


def check_resume(p, session):
    _authorized(p, session)
    if time.time() >= session["loop"]["deadline"]:
        raise Problem("The original training deadline passed. Preview a new loop.", "not_ready")
    if any(t["state"] not in tasks.ENDED and t["id"] != session["id"]
           and t["about"].get("project") == str(p.root.resolve()) for t in tasks.listing("improve")):
        raise Problem("Another plan is running in this project.", "busy")


class _Expired(Exception):
    pass


class _Loop:
    def __init__(self, task, p, session):
        from . import improve

        self.task, self.project, self.root = task, p, str(p.root)
        self.session, self.config = session, session["loop"]
        self.folder = improve.folder_of(p, session["id"])
        self.target = self.config["target"]
        self.deadline = self.config["deadline"]

    def check(self):
        self.task.check()
        if time.time() >= self.deadline:
            raise _Expired

    def save(self, phase):
        s = self.session
        self.config["phase"] = phase
        s["minutesUsed"] = round(max(0, s["minutes"] - (self.deadline - time.time()) / 60), 2)
        checkpoint(self.project, s)
        write_json(self.folder / "session.json", s)
        done = sum("result" in row for row in s["rounds"])
        self.task.tell(phase, done=done, at_once=True)

    def finish(self, text):
        s = self.session
        candidates = [row for row in s["rounds"] if row.get("result", {}).get("status") == "candidate"]
        if candidates and not s["best"]:  # a gain that can be luck is named here, and never the best run
            top = max(candidates, key=lambda row: row["result"]["fixed"])  # the earliest of equals
            self.config["candidate"] = top["run"]
            text += (f" {top['run']} is the strongest candidate. {top['result']['reason']} "
                     f"Compare it with {self.config['baseline']} on fresh questions before adopting it.")
        s.update(sentence=text, outcome=text)
        self.save("Finished")
        return dict(id=s["id"], best=s["best"], sentence=text, outcome=text,
                    runs=[r["run"] for r in s["rounds"] if r["run"]])

    def create(self, source, change, n):
        from . import improve

        self.check()
        if self.target:
            computers.check_target(self.session["on"], self.target)
        p = self.project
        original = next(row for row in p.runs() if row["run"] == source)
        if len(change) > 1 or change.keys() - set(_AXES):
            raise Problem("Choose a single supported change.")
        settings = job.checked({**original["settings"], **change})
        limit = (self.deadline - time.time()) / 60
        if limit < .01:
            raise _Expired
        settings["timeLimitMinutes"] = min(settings["timeLimitMinutes"] or limit, limit)
        # Stable tags also cover a crash between job creation and saving its run ID.
        tag = f"{self.session['id']}/{n}"
        note = f"Auto training from {source}" if n else f"GPU reference for {source}"
        selection = self.config.get("reading")
        if selection and n == 1:
            run = selection["draft"]
            if reading_training.loop_selection(p, source, run, self.config["values"]) != selection:
                raise Problem(_STALE, "changed")
        else:
            made = improve.again(p, source, settings, note, tag, self.session["on"],
                                 device="cuda" if self.target else None)
            run = made["run"]
        trial = p.made(run)
        spec = job.verify(p.folder(run), trial["jobSha"])
        initial = read_json(p.folder(source) / "job.json")
        keep = ("model", "revision", "tool", "toolVersion", "method", "set")
        if (any(trial[k] != original[k] for k in keep)
                or spec["systemPrompt"] != initial["systemPrompt"]
                or spec["device"] != ("cuda" if self.target else original["device"])
                or any(spec["files"][k] != initial["files"][k] for k in ("chat_template.jinja", "requirements.lock"))
                or any(trial["settings"][k] != v for k, v in settings.items() if k != "timeLimitMinutes")):
            raise Problem("The generated job differs from the reviewed settings. Training was not started.", "changed")
        if selection:
            if n == 1:
                from .engine.run import set_time_limit

                # Respect a shorter per-job deadline the user may already have set.
                allowed = settings["timeLimitMinutes"]
                set_time_limit(p, run, min(p.time_limit(run) or allowed, allowed))
            else:
                reading_training.link_follow_up(p, selection, run, change["maxSteps"])
        return run

    def train(self, run, title):
        from . import api, improve

        self.check()
        self.save(f"{title} · {run} on {self.session['on'] or 'this computer'}")
        status = api.run(self.root, run)
        self.check()
        selection = self.config.get("reading")
        draft = selection and run == selection["draft"]
        if draft and status["state"] != "ready" and not self.config.get("startedDraft"):
            # A saved draft is also launchable from Runs. Never cancel or
            # attribute someone else's job to this plan after a restart.
            raise Problem("The draft started separately. Review it in Runs.", "changed")
        if status["state"] == "ready":
            if draft and (self.config.get("startedDraft") or reading_training.loop_selection(
                    self.project, self.config["baseline"], run, self.config["values"]) != selection):
                raise Problem(_STALE, "changed")
            if self.target:
                computers.start(self.project, run, self.session["on"], target=self.target, deadline=self.deadline)
            else:
                api.start(self.root, run)
                if draft:
                    self.config["startedDraft"] = True
                    self.save(f"Training approved draft · {run}")
        # These jobs belong to this plan. Cancellation and timeout stop the same job,
        # including its remote watcher, without ever touching the original baseline.
        row = improve.wait_for_run(self, self.root, run)
        if row["state"] == "finished" and not self.target:
            self.save(f"Scoring practice answers · {run}")
            self.check()
            improve.practice(self, self.root, run)
        return row

    def reference(self):
        from . import improve

        self.check()
        config = self.config
        source = self.session["startingRun"]
        existing = config["baseline"]
        if config.get("proof"):
            if _source(self.project, existing, verify_answers=True)["proof"] != config["proof"]:
                raise Problem(_STALE, "changed")
            return existing
        original = _source(self.project, source, verify_answers=not config["needsReference"])
        if original["proof"] != config["source"]:
            raise Problem(_STALE, "changed")
        if config["needsReference"]:
            if not existing:
                config["baseline"] = existing = self.create(source, {}, 0)
                self.save("Preparing the GPU reference")
            row = self.train(existing, "Training the GPU reference")
            if row["state"] != "finished":
                raise Problem("Reference training did not finish. Inspect the reference before trying again.", "not_ready")
        elif not original["answered"]:
            self.save("Scoring the baseline on practice questions")
            self.check()
            improve.practice(self, self.root, source)
        reviewed = _source(self.project, existing, verify_answers=True)
        if not reviewed["answered"] or reviewed["sent"].get("target") != self.target:
            raise Problem("Missing verified practice answers on the selected computer.", "not_ready")
        config["proof"] = reviewed["proof"]
        self.save("Reference verified")
        return existing

    def select(self, n, packet):
        from . import improve

        s = self.session
        candidates = packet["candidates"]
        row = dict(n=n, at=now(), reason="", changed={}, run=None, stopped=False, inputTokens=None, outputTokens=None,
                   questions=0, agentSeconds=0, fenced=None, model=None)
        if s["agent"] == agents.FIXED:
            chosen = candidates[0]
        else:
            here = self.folder / f"round-{n}"
            fields = ("observation", "hypothesis", "check", "stop")
            schema = diagnosis._object(choice=dict(type="integer", enum=list(range(len(candidates) + 1))),
                                       **dict.fromkeys(fields, diagnosis.TEXT))
            # Never automatically repeat an interrupted or paid request.
            if self.config.get("asking") == n:
                raise Problem("That agent request was interrupted. Preview a new loop to authorize another request.", "not_ready")
            with agents.account_scope(s["agent"], profile=improve._profile(s)):
                if _recipient(s["agent"], s["model"], s["effort"]) != self.config["recipient"]:
                    raise Problem("The agent account or configuration changed. Preview a new training loop.", "changed")
                self.config["asking"] = n
                self.save(f"Requesting trial {n} from {s['agentName']}")
                self.check()
                write(here / "sent.txt", packet["message"])
                said = agents.ask(s["agent"], packet["message"], schema, s["model"], effort=s["effort"],
                                  keep_out=[self.project.root, home()], check=self.check, use="improve", role=diagnosis.ROLE)
            write_json(here / "answer.json", said)
            spent.add(s["spent"], said["inputTokens"], said["outputTokens"])
            self.save("Checking the proposed experiment")
            answer = said["answer"]
            if (not isinstance(answer, dict) or set(answer) != {"choice", *fields} or type(answer["choice"]) is not int
                    or not 0 <= answer["choice"] <= len(candidates)):
                raise Problem("The agent must select a reviewed candidate or stop.", "agent_reply")
            review = {k: traces.field(answer[k], 900, "a short explanation", multiline=True) for k in fields}
            row.update(review=review, questions=1, inputTokens=said["inputTokens"], outputTokens=said["outputTokens"],
                       agentSeconds=said["seconds"], fenced=said.get("fenced"), model=said.get("model"))
            self.config.pop("asking")
            if not answer["choice"]:
                return dict(row, stopped=True, reason=review["observation"])
            chosen = candidates[answer["choice"] - 1]
        return dict(row, changed={chosen["setting"]: chosen["after"]}, reason=chosen["reason"])


    def execute(self):
        from . import training_policy

        s, cfg = self.session, self.config
        base = self.reference()
        rows = s["rounds"]
        while True:
            self.check()
            last = rows[-1] if rows else None
            if last and last["stopped"]:
                return self.finish(f"{s['agentName']} stopped. {last['reason']}")
            if last and "result" in last:
                result = last["result"]
                if result["status"] == "improved":
                    s["best"] = last["run"]
                    return self.finish(f"{last['run']} improved on {base}. {result['reason']} Verify on fresh questions before adopting it.")
                if result["status"] == "candidate" and result["after"] == result["paired"]:
                    return self.finish(f"{last['run']} gets every practice answer right, so these questions cannot show more.")
                if result["status"] in ("inconclusive", "failed") and result.get("code") != "out_of_memory":
                    return self.finish(f"Stopped after {last['run']}. {result['reason']}")
            if not last or "result" in last:
                if len(rows) >= s["runs"]:
                    return self.finish("The trial limit was reached. No improvement was verified.")
                self.save("Reviewing measurements and prior trials")
                draft = cfg.get("reading", {}).get("draft")
                proposal = training_policy.proposal(self.root, base, cfg["goal"], cfg["setting"], cfg["values"], rows,
                                                    reading_draft=draft)
                if draft and not rows and proposal["candidates"] and proposal["candidates"][0]["after"] != cfg["values"][0]:
                    raise Problem(_STALE, "changed")
                if not proposal["candidates"]:
                    return self.finish(proposal["diagnosis"])
                self.check()
                rows.append(self.select(len(rows) + 1, proposal))
                self.save("Experiment reviewed")
                continue
            if not last["run"]:
                # Recheck evidence after the agent returns and after any restart.
                self.reference()
                last["run"] = self.create(base, last["changed"], last["n"])
                last["patch"] = _config_diff(self.project, base, last["run"])
                write(self.folder / f"round-{last['n']}" / "config.patch", last["patch"])
                self.save("Experiment prepared")
            run = last["run"]
            self.train(run, f"Training trial {last['n']} of {s['runs']}")
            self.save(f"Verifying {run} against {base}")
            self.reference()
            last["result"] = training_policy.assess(self.root, base, run, cfg["goal"], next(iter(last["changed"])))
            self.save(f"Recorded {run} · {last['result']['status']}")


def run_loop(task, project, session):
    _authorized(project, session)
    worker = _Loop(task, project, session)
    try:
        return worker.execute()
    except _Expired:
        return worker.finish("The time budget expired. No further trials will start.")
