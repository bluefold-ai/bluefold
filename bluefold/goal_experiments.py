"""Replay recorded predictions through the same goal-driven search as Python callers."""

import json
import os
from contextlib import nullcontext
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from yoomi import auto_research, experiment
from yoomi.improvement import Goal
from yoomi.study import Estimate, Study

from . import project_reports, projects
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home

_REDUCERS = {
    "mean": fmean, "max": max, "min": min, "sum": sum,
    "p95": lambda values: sorted(values)[(95 * len(values) - 1) // 100],
}
_RESERVED = {"response", "correct", "total", "accuracy", "requiredFailures"}
_GOAL_KEYS = {"minGain": "min_gain", "maxIncreasePct": "max_increase_pct", "maxRegressions": "max_regressions"}
_POLICY_KEYS = {
    "minSimilarity": "min_similarity", "minAgreement": "min_agreement",
    "maxAgeDays": "max_age_days", "minProjects": "min_projects",
}
_SAMPLE_GOAL = dict(metric="accuracy", direction="maximize", target=100, maximums={"ms": 150})


def _sample(source=0):
    def row(id, message, expected, before, ms):
        # Previous workloads favored the larger model. The current one has
        # higher latency for that method, so the initial plan needs revising.
        return dict(
            id=id, input=message, expected=expected, required=id == "d1",
            baseline=dict(response=before, ms=ms, cost=0.02),
            candidates=dict(
                compact=dict(response=before if source else expected, ms=ms - 20, cost=0.01),
                full=dict(response=expected, ms=ms + (10 if source else 80), cost=0.04),
            ),
        )

    examples = [
        ("I need an invoice", "billing", "billing", 80),
        ("I forgot my password", "access", "support", 95),
        ("Reset my PIN", "access", "access", 90),
        ("I was charged twice", "billing", "support", 120),
    ] if not source else {
        1: [("Sales tax", "billing", "billing", 90), ("Sign in", "access", "support", 110)],
        2: [("Renewal", "billing", "billing", 95), ("Missing password", "access", "support", 100)],
        3: [("Poetry", "verse", "verse", 80), ("Novel", "fiction", "verse", 90)],
    }[source]
    return dict(
        example=True, protocol="exact-label@1",
        context=dict(task="routing", domain="support") if source != 3 else dict(task="tagging", domain="books"),
        methods=["compact", "full"], metrics={"ms": "p95", "cost": "mean"},
        development=[row(f"d{i}", *case) for i, case in enumerate(examples, 1)],
        validation=[] if source else [
            row("v1", "I am locked out", "access", "support", 110),
            row("v2", "Where is my receipt?", "billing", "billing", 85),
        ],
    )


@call
def goal_experiment_example():
    return dict(data=json.dumps(_sample(), indent=2), goal=_SAMPLE_GOAL, budget=2)


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise Problem("Use each JSON field only once.")
    return fields


def _load(data):
    try:
        if not isinstance(data, str) or len(data.encode()) > 4 * 1024**2:
            raise Problem("Provide up to 4 MiB of UTF-8 JSON for the experiment.")
        payload = json.loads(data, object_pairs_hook=_unique)
        # Reject non-finite values and unpaired surrogates even inside nested inputs.
        json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, RecursionError) as exc:
        raise Problem("Check the experiment JSON and use finite numbers.") from exc
    return payload


def _name(value):
    return isinstance(value, str) and 0 < len(value) <= 128 and value.strip() == value and value.isprintable()


def _options(goal, budget, history):
    if type(budget) is not int or not 1 <= budget <= 64:
        raise Problem("Choose a trial budget from 1 to 64.")
    if type(history) is not bool or not isinstance(goal, dict):
        raise Problem("Provide a goal object and a boolean history switch.")
    allowed = {"metric", "direction", "target", "minimums", "maximums", "satisfy", *_GOAL_KEYS}
    if goal.keys() - allowed:
        raise Problem("Use only supported experiment goal fields.")
    return Goal(**{_GOAL_KEYS.get(k, k): v for k, v in goal.items()})


def _canonical(value):
    # Match JSON types too. Python equality alone would accept true for 1.
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _check(prediction, expected):
    return prediction["response"] == expected


def _reducers(payload):
    reducers = payload.get("metrics", {})
    if (not isinstance(reducers, dict) or len(reducers) > 16 or _RESERVED.intersection(reducers)
            or not all(_name(k) and isinstance(v, str) and v in _REDUCERS for k, v in reducers.items())):
        raise Problem("Give up to 16 custom metrics a reducer of mean, p95, max, min or sum.")
    return reducers


def _metrics(reducers, predictions):
    return {name: _REDUCERS[op]([p[name] for p in predictions]) for name, op in reducers.items()}


def _policy(policy):
    if policy is None:
        return {}
    if not isinstance(policy, dict) or policy.keys() - _POLICY_KEYS.keys() or any(v is None for v in policy.values()):
        raise Problem("Use a policy object with minSimilarity, minAgreement, maxAgeDays or minProjects.")
    return {_POLICY_KEYS[k]: v for k, v in policy.items()}


def _valid_reading(reading, reducers):
    return (isinstance(reading, dict) and reading.keys() == {"response", *reducers}
            and reading["response"] is not None
            and all(type(reading[k]) in (int, float) and abs(reading[k]) < 2**53 for k in reducers))


class _Replay:
    def __init__(self, payload):
        fields = {"protocol", "context", "methods", "metrics", "development", "validation", "example",
                  "study", "regression"}
        if not isinstance(payload, dict) or payload.keys() - fields:
            raise Problem("Use one experiment object with the fields shown in the example.")
        self.example = payload.get("example", False)
        self.protocol = payload.get("protocol", "")
        self.context = payload.get("context", {})
        if (type(self.example) is not bool or self.protocol != "" and not _name(self.protocol)
                or not isinstance(self.context, dict) or len(self.context) > 31 or "baselineAccuracy" in self.context
                or not all(_name(k) and _name(v) for k, v in self.context.items())):
            raise Problem("Use a text protocol and up to 31 text context fields. Yoomi adds baselineAccuracy.")
        self.methods = payload.get("methods")
        if (not isinstance(self.methods, list) or not 1 <= len(self.methods) <= 64
                or not all(map(_name, self.methods)) or len(set(self.methods)) != len(self.methods)):
            raise Problem("List 1 to 64 distinct method names in the order you would try them.")
        self.reducers = _reducers(payload)
        dev, self.validation = payload.get("development"), payload.get("validation", [])
        self.regression = payload.get("regression", [])
        if (not isinstance(dev, list) or not dev or not isinstance(self.validation, list)
                or not isinstance(self.regression, list) or len(dev) + len(self.validation) + len(self.regression) > 5000):
            raise Problem("Provide development cases and optional regression and validation cases, up to 5,000 in total.")
        self.study = self.policy(payload["study"]) if "study" in payload else None
        if self.regression and not self.study:
            raise Problem("Specify study settings to run regression checks.")
        self.predictions = {}
        self.ids = set()
        self.development = self.cases(dev)
        self.baseline = experiment._measure(self.predict(None), self.development, _check, self.metrics)
        score = self.baseline.metrics["accuracy"]
        band = "under 50%" if score < 50 else "50–89%" if score < 90 else "90–100%"
        self.context = {**self.context, "baselineAccuracy": band}

    def policy(self, options):
        if not isinstance(options, dict) or options.keys() - {"area", "pilotSize", "estimates", "workBudget"}:
            raise Problem("Use study settings with area, pilotSize, estimates or workBudget.")
        prices = options.get("estimates", {})
        if not isinstance(prices, dict) or any(
            not isinstance(v, dict) or not {"benefit", "cost"} <= v.keys() <= {"benefit", "cost", "probability"}
            for v in prices.values()
        ):
            raise Problem("Supply benefit, cost and optional probability for each method.")
        # Probe JSON type distinctions before accepting even a historical replay.
        spec = Study(
            area=options.get("area", "agent"), pilot_size=options.get("pilotSize", 16),
            estimates={k: Estimate(**v) for k, v in prices.items()}, work_budget=options.get("workBudget"),
            controls=((dict(response=_canonical(True)), _canonical(True), True),
                      (dict(response=_canonical(1)), _canonical(True), False)),
            regression=(lambda: self.cases(self.regression, held_out=True)) if self.regression else None,
        )
        spec.order(self.methods)
        return spec

    def cases(self, rows, *, held_out=False):
        cases = []
        for row in rows:
            if (not isinstance(row, dict) or row.keys() - {"id", "input", "expected", "required", "baseline", "candidates"}
                    or not _name(row.get("id")) or row.get("input") is None or row.get("expected") is None
                    or type(row.get("required", False)) is not bool):
                raise Problem("Give each row a text ID, input, expected answer and optional boolean required flag.")
            key = _canonical(row["input"])
            if key in self.predictions or row["id"] in self.ids:
                raise Problem("Use distinct IDs and inputs within and across both splits.")
            self.ids.add(row["id"])
            candidates = row.get("candidates")
            if not isinstance(candidates, dict) or candidates.keys() - set(self.methods):
                raise Problem(f"Use only listed methods in the candidates on {row['id']}.")
            self.predictions[key] = (row["id"], {None: row.get("baseline"), **candidates})
            if not held_out:
                # Check development coverage before preview, even with a small
                # budget. Held-out readings are opened on demand by predict().
                for name in self.methods:
                    self.reading(key, name)
            cases.append(experiment.Case(row["id"], key, _canonical(row["expected"]), row.get("required", False)))
        return cases

    def reading(self, key, method):
        id, predictions = self.predictions[key]
        if method not in predictions:
            raise Problem(f"Provide the {method} prediction for {id}.")
        reading = predictions[method]
        if not _valid_reading(reading, self.reducers):
            raise Problem(f"Include a response and every declared numeric metric in the prediction on {id}.")
        # Canonical strings preserve nested JSON types and avoid passing large
        # recursive objects through the predictor snapshot machinery.
        return {**reading, "response": _canonical(reading["response"])}

    def predict(self, method):
        return lambda key: self.reading(key, method)

    def metrics(self, predictions):
        return _metrics(self.reducers, predictions)

    def history(self, project, memory, **policy):
        if not self.protocol or len(self.context) < 2:
            raise Problem("Set a versioned protocol and at least one context field before using history.")
        return experiment.History(
            project=project, memory=memory, context=self.context,
            protocol=digest(["desktop-exact-json-v1", self.protocol, self.reducers]), **policy,
        )

    def preview(self, goal, history):
        experiment._guarded(goal)._check(self.baseline, baseline=True)
        info = dict(
            example=self.example, development=len(self.development), validation=len(self.validation),
            required=sum(row.required for row in self.development), baseline=dict(self.baseline.metrics),
            methods=self.methods, metrics=["accuracy", *self.reducers], reducers=self.reducers,
            context=self.context, protocol=self.protocol,
            plan=history.plan(self.methods, goal=goal) if history else None,
        )
        if self.study:
            order = self.study.order(info["plan"]["transfer"] if history else self.methods)
            info["study"] = dict(area=self.study.area, pilotSize=min(len(self.development), self.study.pilot_size),
                                 regression=len(self.regression), order=order, workBudget=self.study.work_budget)
        return info

    def run(self, goal, history, budget):
        report = experiment.run(
            self.predict(None),
            {name: lambda name=name: self.predict(name) for name in self.methods},
            development=self.development, goal=goal, budget=budget, history=history,
            validation=(lambda: self.cases(self.validation, held_out=True)) if self.validation else None,
            metrics=self.metrics, check=_check, study=self.study,
        )
        if self.study:
            report["study"]["replay"] = True
        return report


def _project(project):
    if not isinstance(project, (str, Path)) or str(project) not in projects.known() or not Path(project).is_dir():
        raise Problem("Open a project before using cross-project history.")
    return os.path.normcase(str(Path(project).resolve()))


def _experiment(data, goal, budget, project, history, policy, *, preview, save=False):
    thresholds = _policy(policy)
    goal = _options(goal, budget, history)
    payload = _load(data)
    replay = _Replay(payload)
    project_reports.check_save(project, save, replay.example)
    with TemporaryDirectory() if replay.example and history else nullcontext() as temporary:
        if temporary:
            # Synthetic history lives only for this call, even if a project is open.
            memory = Path(temporary) / "demo.json"
            for source in (1, 2, 3):
                sample = _Replay(_sample(source))
                sample.run(_options(_SAMPLE_GOAL, 2, False), sample.history(f"source-{source}", memory), 2)
            local = replay.history("demo", memory, **thresholds)
        elif history:
            local = replay.history(_project(project), home() / "goal-experiments.json", **thresholds)
        else:
            local = None
        if preview:
            return replay.preview(goal, local)
        report = replay.run(goal, local, budget)
    report["research"] = auto_research.plan(report, enabled=False)
    if not replay.example:
        project_reports.imported_study(report)
    if save:
        item = project_reports.record(
            project, "replay", report, budget=budget, source_digest=digest(payload),
            splits=dict(development=payload["development"], validation=replay.validation,
                        regression=replay.regression if "regression" in report["splits"] else []),
        )
        if item:
            report["record"] = item
    return report


@call
def preview_goal_experiment(data, goal, budget, project=None, history=False, policy=None):
    """Inspect the development baseline and the order before trying local candidates."""
    return _experiment(data, goal, budget, project, history, policy, preview=True)


@call
def run_goal_experiment(data, goal, budget, project=None, history=False, policy=None, save=False):
    """Replay predictions locally. Only the selected method receives a validation check."""
    return _experiment(data, goal, budget, project, history, policy, preview=False, save=save)
