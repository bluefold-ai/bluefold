"""Bounded local search. Only a separately accepted, replicated winner edits a team worktree."""

import json
import time

from . import projects, team_git, team_runtime
from .diagnosis import TEXT, _object
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, home, now
from .team_plan import approved_only, profile_for, require_stamp
from .team_store import changes, event, idle, member, remember, transaction, view
from .team_terminal import _command, checkout
from .team_trials import LOWER, REPEATS, prepare, result, verdict

_ADVISOR = """Write explanations in English. Preserve source text, identifiers and values.
Choose the next index (zero-based) into the remaining numeric candidates for a bounded experiment.
Prefer measured improvements without regressions. Try a different region after failures.
Return a short reason as message and the index as choice. No code, commands or tools."""
_SCHEMA = _object(message=TEXT, choice=dict(type="integer"))
_STALE = "The worktree or experiment settings changed. Review the experiment again."


@call
def start_team_loop(project, id, worker, config, stamp, approved=False):
    from .team import _launch

    approved_only(approved)
    with transaction(project, id) as session:
        row = member(session, worker)
        idle(row)
        plan, _, _, _ = prepare(session, row, config)
        if plan["stamp"] != require_stamp(stamp):
            raise Problem(_STALE, "changed")
        row["loop"] = dict(plan=plan, state="running", startedAt=now(), reason="Preparing baseline",
                           runs=[], requests=0, retries=0, winner=None)
        row["terminal"] = dict(loop=True, command=plan["config"]["command"], running=True, code=None, output="")
        event(row, "system", f"Started an experiment on {plan['setting']['name']}.")
        _launch(session, row, terminal=True)
        if not row["terminal"]["running"]:
            row["loop"].update(state="failed", reason="Could not start the experiment.")
    return view(session)


def _unchanged(session, row, plan):
    current, _, patch, versions = prepare(session, row, plan["config"])
    if current["stamp"] != plan["stamp"]:
        raise Problem(_STALE, "changed")
    return patch, versions


@call
def keep_team_trial(project, id, worker, stamp, approved=False):
    approved_only(approved)
    with transaction(project, id) as session:
        row = member(session, worker)
        idle(row)
        loop = row.get("loop") or {}
        win = loop.get("winner")
        if loop.get("state") != "verified" or not win or require_stamp(stamp) != win["stamp"]:
            raise Problem("Verify a candidate before using it.", "changed")
        plan = loop["plan"]
        _, versions = _unchanged(session, row, plan)
        team_git.edit(row["tree"], {plan["setting"]["path"]: versions[win["value"]]})
        loop.update(state="kept", reason="Saved in the worktree. Review Changes before applying to your project.")
        changes(session, row)
        loop["keptStamp"] = row.get("diffStamp")
        event(row, "system", loop["reason"])
    return view(session)


def _next(values, center, results):
    # Explore on either side of the best observed setting, preferring the nearest value.
    if not results:
        return values[0]
    successes = [r for r in results if r["verdict"] == "improved"]
    direction = 0 if successes else center - results[-1]["setting"]
    return min(values, key=lambda v: (direction * (v - center) < 0, abs(v - center)))


def _choice(session, row, remaining, history, check, seconds):
    plan = row["loop"]["plan"]
    config = plan["config"]
    # The advisor only sees numbers, fixed labels, and aggregate outcomes.
    data = dict(area=session["area"], metric=config["metric"], minimize=config["metric"] in LOWER,
                remaining=remaining, measurements=history)
    answer = team_runtime.invoke(profile_for(row), json.dumps(data), _SCHEMA, _ADVISOR,
                                 row["model"], row["effort"], check=check, seconds=seconds,
                                 keep_out=[home(), projects.place(), *projects.known(), session["project"], session["root"]])["answer"]
    idx = answer.get("choice") if isinstance(answer, dict) else None
    if type(idx) is not int or not 0 <= idx < len(remaining):
        raise Problem("The agent did not choose an approved value.", "agent_reply")
    return remaining[idx]


def _summary(run):
    return {k: run[k] for k in ("setting", "value", "verdict", "passed", "total")}


class _Experiment:
    def __init__(self, session, row, task, check):
        self.session, self.row, self.task = session, row, task
        self.loop = row["loop"]
        self.plan = self.loop["plan"]
        self.config = self.plan["config"]
        self.metric = self.config["metric"]
        self.setting = self.plan["setting"]
        self.stop_check = check
        self.deadline = time.monotonic() + self.config["seconds"]
        self.patch, self.versions = _unchanged(session, row, self.plan)
        self.base = None
        self.results = []
        self.fresh = {"baseline": [], "candidate": []}

    def check(self):
        self.stop_check()
        if time.monotonic() >= self.deadline:
            raise Problem("The time budget is exhausted. No further checks will run.", "budget")

    def publish(self, reason):
        self.loop.update(reason=reason)
        self.task.tell(reason=reason)
        with transaction(self.session["project"], self.session["id"], recover=False) as active:
            target = member(active, self.row["id"])
            if target["terminalJob"] != self.task.id or target["terminalStop"]:
                raise tasks.Cancelled
            target["loop"] = self.loop
            target["terminal"]["output"] = reason

    def measure(self, label, value):
        while True:
            self.check()
            if len(self.loop["runs"]) >= self.plan["maxRuns"]:
                raise Problem("The run budget is exhausted.", "budget")
            self.publish(f"{label} · {self.setting['name']} = {value}")
            patch = self.patch.copy()
            base = value == self.setting["value"]
            if not base:
                patch[self.setting["path"]] = self.versions[value]
            with checkout(self.session, self.row, self.task, "baseline" if base else "candidate") as tree:
                if patch:
                    team_git.edit(tree, patch)
                self.check()
                # Up to 500 case IDs of 128 characters each, possibly JSON-escaped.
                # Only keep the larger buffer while parsing this measurement.
                start = time.monotonic()
                try:
                    attempt = _command(self.config["command"], tree, self.check, None, limit=1024 * 1024)
                except Problem as error:
                    if error.code != "timeout":
                        raise
                    attempt = dict(code=124, seconds=round(time.monotonic() - start, 3), output=str(error), timeout=True)
            record = dict(label=label, setting=value, seconds=attempt["seconds"], code=attempt["code"],
                          value=None, passed=None, total=None, verdict="failed", reason="", output=attempt["output"][-2048:])
            cases = {}
            if attempt["code"]:
                record["reason"] = attempt["output"] if attempt.get("timeout") else f"Command exited with code {attempt['code']}."
            else:
                try:
                    metric, cases = result(attempt["output"], self.metric)
                    record.update(value=metric, passed=sum(cases.values()), total=len(cases), verdict="baseline")
                except Problem as error:
                    record.update(reason=str(error))
            self.loop["runs"].append(record)
            if cases:
                measured = dict(record, cases=cases)
                if not base:
                    decision = verdict(self.metric, self.base, measured)
                    record["verdict"] = measured["verdict"] = decision
                    if decision == "regression":
                        lost = [k for k, ok in self.base["cases"].items() if ok and not cases[k]]
                        record["reason"] = "Lost previously passing cases · " + ", ".join(lost[:5])
                    elif decision == "inconclusive":
                        record["reason"] = ("The check returned different case IDs." if cases.keys() != self.base["cases"].keys()
                                            else "No case passed. Check correctness before optimizing this metric.")
                return measured
            if self.loop["retries"] >= self.config["retries"]:
                return dict(record, cases={})
            self.loop["retries"] += 1
            label = "Retry"
            self.publish("Retrying the failed measurement in a clean worktree")

    def choose(self, remaining, best):
        if self.config["advisor"] and len(remaining) > 1:
            self.loop["requests"] += 1
            self.publish("Asking the assigned agent to choose the next value")
            self.check()
            try:
                choice = _choice(self.session, self.row, remaining, [_summary(r) for r in [self.base, *self.results]],
                                 self.check, min(60, max(1, int(self.deadline - time.monotonic()))))
                self.check()
                return choice
            except Problem as error:
                if error.code not in ("agent_reply", "agent_network", "agent_failed", "timeout"):
                    raise
                self.loop["fallback"] = "The agent could not choose. Continuing locally within the approved values."
        return _next(remaining, best["setting"], self.results)

    def save_results(self, winner):
        if not self.results:
            return
        with transaction(self.session["project"], self.session["id"], recover=False) as active:
            row = member(active, self.row["id"])
            for item in self.results:
                # A confirmed lesson gets the numbers of the fresh runs, not the lucky one of the search.
                baseline, candidate = (self.middle("baseline"), self.middle("candidate")) if winner is item else (self.base, item)
                comparison = dict(stamp=self.plan["stamp"], at=now(), command=self.config["command"], metric=self.metric,
                                  baseline=baseline, candidate=candidate, before=self.setting["value"], after=item["setting"],
                                  setting=self.setting["name"], verdict=item["verdict"], confirmed=winner is item)
                remember(active, row, comparison)

    def execute(self):
        before = self.setting["value"]
        self.base = self.measure("Baseline", before)
        if not self.base["cases"]:
            raise Problem("The baseline failed. " + self.base["reason"], "measurement")
        # Pass rate comes from the actual case map. A perfect baseline leaves
        # no strict gain for a search. Honor an explicit one-value comparison.
        if self.metric == "pass_rate" and self.base["value"] == 1 and len(self.config["values"]) > 1:
            return None, "The baseline passed every case. Use harder cases to measure a gain or choose a performance metric."
        remaining = self.config["values"].copy()
        best = self.base
        for index in range(self.config["trials"]):
            self.check()
            value = self.choose(remaining, best)
            remaining.remove(value)
            candidate = self.measure(f"Trial {index + 1}", value)
            self.results.append(candidate)
            if candidate["verdict"] == "improved" and (best is self.base or
                    (candidate["value"] < best["value"] if self.metric in LOWER else candidate["value"] > best["value"])):
                best = candidate
                if self.metric == "pass_rate" and best["value"] == 1:
                    break  # Confirm this result on fresh repetitions below.
        if best is self.base:
            if all(r["verdict"] == "failed" for r in self.results):
                raise Problem("No candidate produced a valid measurement. Inspect the check output.", "measurement")
            return None, "No candidate improved the metric while protecting the same cases."
        # The search kept its luckiest measurement, so only fresh runs decide. The two sides
        # take turns going first, and one pair that does not hold ends the confirmation.
        turns = [("candidate", best["setting"]), ("baseline", before)]
        for n in range(REPEATS):
            for side, value in turns if n % 2 == 0 else turns[::-1]:
                self.fresh[side].append(self.measure(f"Confirm {side}", value))
                if not self.holds():
                    return None, "The improvement did not hold on repeat checks. The worktree is unchanged."
        _unchanged(self.session, self.row, self.plan)
        self.check()
        return best, f"All {REPEATS} repeats of the candidate beat all {REPEATS} repeats of the baseline without losing passing cases."

    def holds(self):
        baselines, candidates = self.fresh["baseline"], self.fresh["candidate"]
        return (all(run["cases"] for run in baselines + candidates)
                # Even a single pass lost since the first measurement disqualifies a value.
                and not any(verdict(self.metric, self.base, c) == "regression" for c in candidates)
                and all(verdict(self.metric, b, c) == "improved" for b in baselines for c in candidates))

    def middle(self, side):
        return sorted(self.fresh[side], key=lambda run: run["value"])[REPEATS // 2]


def report(loop):
    """A reviewable follow-up summary. No command, case identifier, shell output or agent text."""
    plan = loop["plan"]
    labels = []
    for sample in loop["runs"]:
        setting, value = sample["setting"], sample["value"]
        passed = f" ({sample['passed']}/{sample['total']} passed)" if sample["total"] else ""
        labels.append(f"{sample['label']} at {setting} → {value if value is not None else 'failed'}{passed}")
    status = "Confirmed improvement" if loop["winner"] else "No confirmed improvement"
    return f"{status} · {plan['setting']['name']} · {plan['config']['metric']}\n" + " · ".join(labels)


def run(session, row, task, check):
    trial = _Experiment(session, row, task, check)
    winner = None
    try:
        winner, reason = trial.execute()
        trial.check()
        if winner:
            trial.loop["winner"] = dict(value=winner["setting"], score=trial.middle("candidate")["value"], baseline=trial.middle("baseline")["value"],
                                        stamp=digest([task.id, trial.plan["stamp"], winner["setting"]]))
        trial.loop.update(state="verified" if winner else "inconclusive", reason=reason)
        return dict(code=0, output=reason), reason
    finally:
        trial.save_results(winner if trial.loop["state"] == "verified" else None)
