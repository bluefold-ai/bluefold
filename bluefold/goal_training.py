"""Run reviewed local model training and adaptive proposals as desktop tasks."""

import json
import re
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from yoomi import auto_research, evaluation_audit, experiment, text_trainer
from yoomi.study import Study

from . import project_reports, trainer_bridge
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, home, read_json, write_json
from .goal_experiments import (
    _canonical,
    _load,
    _metrics,
    _name,
    _options,
    _policy,
    _project,
    _reducers,
    _valid_reading,
)

_KIND = "goal_training"
tasks.WORK[_KIND] = __name__
_BUILTIN = "text-classifier-v1"


@call
def goal_training_example():
    return dict(
        data=json.dumps(text_trainer.example(), indent=2, ensure_ascii=False),
        goal=dict(metric="accuracy", direction="maximize", target=100),
        budget=4, dynamic=True, timeout=300,
        starter=Path(__file__).with_name("trainer_example.py").read_text(encoding="utf-8"),
    )


def _splits(data):
    train, dev, validation = data.get("training"), data.get("development"), data.get("validation", [])
    if (not all(isinstance(rows, list) for rows in (train, dev, validation))
            or not train or not dev or len(train) + len(dev) + len(validation) > 5000):
        raise Problem("Provide training and development arrays and optional validation cases, up to 5,000 rows in total.")
    ids, inputs = set(), set()
    for rows in (train, dev, validation):
        fields = {"id", "input", "expected"}
        if rows is not train:
            fields.add("required")
        for row in rows:
            if (not isinstance(row, dict) or row.keys() - fields or not _name(row.get("id"))
                    or row.get("input") is None or row.get("expected") is None
                    or type(row.get("required", False)) is not bool):
                raise Problem("Each row needs a text ID, input and expected output. Only evaluation cases may be required.")
            key = _canonical(row["input"])
            if row["id"] in ids or key in inputs:
                raise Problem("Keep IDs and inputs distinct across training, development and validation.")
            ids.add(row["id"])
            inputs.add(key)
    return train, dev, validation


def _config(value):
    if not isinstance(value, dict) or len(_canonical(value)) > 16384:
        raise Problem("Provide a small JSON object of model settings for each configuration.")
    return value


def _candidate(row, configs, *, builtin, generated=False):
    fields = {"name", "config", "reason"} if generated else {"name", "config"}
    if generated and isinstance(row, dict) and "repairOf" in row:
        if not _name(row["repairOf"]):
            raise Problem("Name a rejected trial to repair.")
        fields.add("repairOf")
    if (not isinstance(row, dict) or row.keys() != fields or not _name(row.get("name"))
            or row["name"] in configs):
        raise Problem("Use distinct candidate names with a config object. The name 'baseline' is reserved.")
    if generated and (not isinstance(row["reason"], str) or not row["reason"].strip() or len(row["reason"]) > 1000):
        raise Problem("Each proposal must explain its choice in up to 1,000 characters.")
    config = _config(row["config"])
    if builtin:
        config = text_trainer.trial_settings(config) if generated else text_trainer.settings(config)
    if any(_canonical(previous) == _canonical(config) for previous in configs.values()):
        raise Problem("Choose a different model configuration for each trial, including the baseline.")
    return row["name"], config


class _Experiment:
    """Validate the complete request without importing or fitting a selected trainer."""

    def __init__(self, *, data, goal, budget, dynamic, timeout, project, trainer, history, policy,
                 autoResearch=False, library=False, staged=False, save=False):
        self.goal = _options(goal, budget, history)
        if type(dynamic) is not bool or type(timeout) is not int or not 1 <= timeout <= 86400:
            raise Problem("Choose whether to generate candidates and set a time limit of 1–86,400 seconds.")
        self.budget, self.dynamic, self.timeout = budget, dynamic, timeout
        if (type(autoResearch) is not bool or type(library) is not bool
                or library and not autoResearch or autoResearch and (not dynamic or trainer)):
            raise Problem("Use automatic research with the built-in classifier and candidate generation.")
        self.research, self.library = autoResearch, library
        if type(staged) is not bool or staged and trainer:
            raise Problem("Use pilot checks with the built-in text classifier.")
        self.staged = staged
        self.project = _project(project) if project is not None else None
        if trainer is not None and not isinstance(trainer, str):
            raise Problem("Select a project trainer or use the built-in classifier.")
        if trainer and not self.project:
            raise Problem("Open a project to review a Python trainer.")
        self.trainer = trainer_bridge.preview(project, trainer) if trainer else None
        if self.trainer and dynamic and not self.trainer["canPropose"]:
            raise Problem("Define propose(feedback) in your trainer or turn off candidate generation.")
        payload = _load(data)
        fields = {"training", "development", "validation", "baseline", "candidates", "metrics",
                  "protocol", "context", "example"}
        if not isinstance(payload, dict) or payload.keys() - fields:
            raise Problem("Use the training JSON format. Select Python code separately from your data.")
        self.example = payload.get("example", False)
        self.protocol = payload.get("protocol", "")
        self.context = payload.get("context", {})
        if (type(self.example) is not bool or self.protocol != "" and not _name(self.protocol)
                or not isinstance(self.context, dict) or len(self.context) > 32
                or not all(_name(k) and _name(v) for k, v in self.context.items())):
            raise Problem("Use a text protocol and up to 32 named text context attributes.")
        project_reports.check_save(project, save, self.example)
        self.save = save
        self.source_digest = digest(payload) if save else None
        self.training, self.dev, self.validation = _splits(payload)
        self.reducers = _reducers(payload)
        self.configs = {"baseline": _config(payload.get("baseline"))}
        if not self.trainer:
            self.configs["baseline"] = text_trainer.settings(self.configs["baseline"])
        candidates = payload.get("candidates", [])
        if not isinstance(candidates, list) or len(candidates) > 64 or not (candidates or dynamic):
            raise Problem("List up to 64 candidates. Enable generation to start without any candidates.")
        for row in candidates:
            name, config = _candidate(row, self.configs, builtin=not self.trainer)
            self.configs[name] = config
        self.methods = list(self.configs)[1:]
        if not self.trainer:
            if self.reducers and self.reducers != {"features": "max"}:
                raise Problem("For the built-in classifier use features with the max reducer or omit metrics.")
            text_trainer.validate(self.training, list(self.configs.values()))
            text_trainer.validate_cases(self.dev)
            text_trainer.validate_cases(self.validation)
        self.audit = evaluation_audit.audit(self.training, self.dev, classification=not self.trainer)
        # Validate goals at preview without fabricating a trained baseline.
        guarded = experiment._guarded(self.goal)
        needed = {guarded.metric, *guarded.minimums, *guarded.maximums, *guarded.max_increase_pct}
        missing = needed - {"accuracy", "correct", "total", "requiredFailures", *self.reducers}
        if missing:
            raise Problem("Declare a reducer for " + ", ".join(sorted(missing)) + ".")
        self.history = None
        thresholds = _policy(policy)
        if history:
            if self.example or not self.project or not self.context or not self.protocol:
                raise Problem("Use your own data with a protocol, context and an open project to share history.")
            # A name only identifies the same intervention under the same
            # trainer, settings, baseline, metric reductions and checks.
            impl = digest(self.trainer["source"]) if self.trainer else _BUILTIN
            profile = digest(["training-v1", impl, self.protocol, self.configs, self.reducers])
            self.history = experiment.History(
                project=self.project, protocol=profile, context=self.context,
                memory=home() / "goal-training-history.json", **thresholds,
            )
        self.plan = self.history.plan(self.methods, goal=self.goal) if self.history else None
        self.stamp = digest([
            "goal-training-v1", self.project, payload, goal, budget, dynamic, timeout,
            self.trainer["stamp"] if self.trainer else _BUILTIN, self.plan, self.research, self.library, self.staged,
        ])

    def preview(self):
        return dict(
            example=self.example, training=len(self.training), development=len(self.dev),
            validation=len(self.validation), required=sum(row.get("required", False) for row in self.dev),
            methods=self.methods, metrics=["accuracy", *self.reducers], reducers=self.reducers,
            context=self.context, protocol=self.protocol, plan=self.plan, trainer=self.trainer,
            dynamic=self.dynamic, timeout=self.timeout, stamp=self.stamp,
            autoResearch=self.research, library=self.library, staged=self.staged, audit=self.audit,
        )


def _verified(args, stamp):
    job = _Experiment(**args)
    if stamp != job.stamp:
        raise Problem("The training request, project code or history changed. Review the new preview.", "changed")
    return job


@call
def preview_goal_training(data, goal, budget, dynamic=True, timeout=300, project=None, trainer=None,
                          history=False, policy=None, autoResearch=False, library=False, staged=False):
    return _Experiment(data=data, goal=goal, budget=budget, dynamic=dynamic, timeout=timeout,
                       project=project, trainer=trainer, history=history, policy=policy,
                       autoResearch=autoResearch, library=library, staged=staged).preview()


@call
def start_goal_training(data, goal, budget, stamp, dynamic=True, timeout=300, project=None, trainer=None,
                        history=False, policy=None, approved=False, autoResearch=False, library=False, staged=False,
                        save=False):
    if trainer and approved is not True:
        raise Problem("Review and approve your trusted Python trainer before starting.", "not_ready")
    args = dict(data=data, goal=goal, budget=budget, dynamic=dynamic, timeout=timeout,
                project=project, trainer=trainer, history=history, policy=policy, staged=staged,
                autoResearch=autoResearch, library=library, save=save)
    job = _verified(args, stamp)
    about = dict(projectId=digest(job.project), example=job.example, custom=bool(job.trainer), dynamic=job.dynamic)
    return tasks.begin(_KIND, about, dict(args=args, stamp=stamp), total=budget, unit="trials")


@call
def goal_training_runs(project=None):
    scope = digest(_project(project) if project is not None else None)
    return [t for t in tasks.listing(_KIND) if t["about"].get("projectId") == scope][:12]


def _saved(id, project, *, model=False):
    scope = digest(_project(project) if project is not None else None)
    if not isinstance(id, str) or not re.fullmatch(r"goal_training-[0-9a-f]{10}", id):
        raise Problem("Choose a saved training task.")
    row = tasks.view(id)
    if (row["kind"] != _KIND or row["about"].get("projectId") != scope or row["state"] != "done"
            or model and not row["result"]["hasModel"]):
        raise Problem("This training result is unavailable in the selected project.", "not_found")
    folder = tasks.place(id)

    def load(name):
        path = folder / name
        if folder.is_symlink() or path.is_symlink() or not path.is_file():
            raise Problem("The saved training file is unavailable.", "not_found")
        return read_json(path)

    try:
        report = load("report.json")
        if (not isinstance(report, dict) or not isinstance(report.get("training"), dict)
                or not isinstance(report.get("record", {}), dict)
                or "record" in report and report["record"].get("taskId") != id):
            raise Problem("The saved training report is invalid.", "changed")
        if not model:
            project_reports.check_artifacts(project, report)
            return report
        artifact = load("model.json")
        project_reports.check_artifacts(project, report, model=artifact)
        if not report["training"].get("hasModel") or "record" in report and not report["record"].get("modelDigest"):
            raise Problem("The trainer or model has changed. Export is unavailable.", "changed")
        return artifact
    except (ValueError, RecursionError):
        raise Problem("The saved training file is invalid.", "changed") from None


@call
def goal_training_result(id, project=None):
    return _saved(id, project)


@call
def goal_training_model(id, project=None):
    return _saved(id, project, model=True)


def _cases(rows):
    return [experiment.Case(row["id"], row["input"], row["expected"], row.get("required", False))
            for row in rows]


class _Run:
    """Keep only the baseline, current best model and one challenger alive."""

    def __init__(self, task, job, trainer, check):
        self.task, self.job, self.trainer, self.check = task, job, trainer, check
        self.configs = dict(job.configs)
        self.trials = []
        self.research = None
        self.winner = self.pending = None

    def fit(self, name, *, reason=None):
        self.check()
        config = self.configs[name]
        if name == "baseline":
            self.task.tell("Training the baseline", done=0)
        else:
            self.trials.append(dict(name=name, config=config, generated=reason is not None, reason=reason or "Initial candidate"))
            stage = "a generated candidate" if reason else "an initial candidate"
            self.task.tell(f"Training {stage} · trial {len(self.trials)}", done=len(self.trials)-1)
        if not self.job.trainer and "research" in config:
            from yoomi import research_text
            model = research_text.train(self.job.training, config["research"])
        else:
            model = self.trainer.train(self.job.training, config)
        self.check()
        if name != "baseline":
            self.pending = model

        def predict(value):
            self.check()
            prediction = model(value)
            self.check()
            if not self.job.trainer and not self.job.reducers:
                prediction = {"response": prediction["response"]}
            if not _valid_reading(prediction, self.job.reducers):
                raise Problem("Return a response and one finite number for each declared metric.")
            return prediction

        return predict

    def observe(self, trial):
        self.check()
        discarded = self.pending
        if trial["accepted"]:
            discarded, self.winner = self.winner, self.pending
        self.pending = None
        if self.job.trainer and discarded is not None:
            self.trainer.release(discarded)
        self.task.tell("Stopped after pilot" if trial.get("screened") else "Scored development cases",
                       done=len(self.trials))

    def _research_trial(self):
        from yoomi import research_text

        available = research_text.available()
        if "ridge" not in available and not any("NumPy" in w for w in self.research["warnings"]):
            self.research["warnings"].append("Ridge training is unavailable without NumPy.")
        for idea in self.research["proposals"]:
            method = idea["method"]
            if "trial" in idea or method not in available:
                continue
            name = f"research-{method}"
            while name in self.configs:
                name += "-2"
            self.configs[name] = {"research": method}
            idea["trial"] = name
            return name, partial(self.fit, name, reason=idea["hypothesis"])
        return None

    def propose(self, feedback):
        self.check()
        if self.research is not None:
            return self._research_trial()
        self.task.tell("Generating a candidate from development results")
        row = self.trainer.propose({**feedback, "configs": dict(self.configs)})
        self.check()
        if self.job.research and (row is None or "repairOf" not in row):
            plan = auto_research.plan(feedback, exhausted=row is None, library=self.job.library)
            self.check()
            if plan["diagnosis"]["status"] == "research":
                self.research = plan
                return self._research_trial()
        if row is None:
            return None
        name, config = _candidate(row, self.configs, generated=True, builtin=not self.job.trainer)
        self.configs[name] = config

        def build():
            return self.fit(name, reason=row["reason"])

        if "repairOf" in row:
            return experiment.Repair(name, build, row["repairOf"])
        return name, build

    def validation(self):
        self.check()
        self.task.tell("Checking the selected model on separate validation cases")
        return _cases(self.job.validation)

    def run(self):
        job = self.job
        # Include the baseline fit in measured work. Each fitted model is reused
        # unchanged on the subsequent checks.
        fitted = None

        def baseline(value):
            nonlocal fitted
            if fitted is None:
                fitted = self.fit("baseline")
            return fitted(value)

        study = Study(area="training", library=job.library, controls=(
            ({"response": "match"}, "match", True),
            ({"response": "other"}, "match", False),
        )) if job.staged else None
        report = experiment.run(
            baseline, {name: lambda n=name: self.fit(n) for name in job.methods},
            development=_cases(job.dev), validation=self.validation if job.validation else None,
            check=lambda prediction, expected: _canonical(prediction["response"]) == _canonical(expected),
            metrics=lambda predictions: _metrics(job.reducers, predictions),
            propose=self.propose if job.dynamic else None, on_trial=self.observe,
            budget=job.budget, goal=job.goal, history=job.history, expected_plan=job.plan, study=study,
        )
        meta = dict(
            trainer=job.trainer["path"] if job.trainer else _BUILTIN,
            dynamic=job.dynamic, trainingCases=len(job.training), hasModel=False,
            baseline=self.configs["baseline"], trials=self.trials, timeout=job.timeout, audit=job.audit,
        )
        # The saved diagnosis describes the trigger, before the first research
        # trial. Never launch a lookup after the budget or validation closes.
        research = self.research or auto_research.plan(report, enabled=False)
        research["enabled"] = job.research
        if not self.research and job.research and research["diagnosis"]["status"] == "research":
            research["warnings"].append("No trials remained for research. Allow more trials in the next run.")
        report.update(training=meta, example=job.example, research=research)
        if not job.example:
            project_reports.imported_study(report)
        # A failed export must never turn a completed check into a retried run.
        model = None
        export_warning = "The check finished, but model export did not complete. Keep this report."
        if report["decision"] == "review" and (not job.trainer or job.trainer["canExport"]):
            self.task.tell("Saving the validated model")
            try:
                self.check()
                model = self.trainer.export_model(self.winner)
                meta["hasModel"] = model is not None
            except (Problem, OSError, tasks.Cancelled):
                meta["exportWarning"] = export_warning
        if job.save:
            self.task.check()
            record = project_reports.record(
                job.project, "training", report, task_id=self.task.id, budget=job.budget,
                source_digest=job.source_digest,
                model_digest=digest(model) if meta["hasModel"] else None,
                trainer_digest=digest(job.trainer["source"]) if job.trainer else None,
                splits=dict(training=job.training, development=job.dev, validation=job.validation),
            )
            if record is not None:
                report["record"] = record
        # A project check can revoke export when the validation cases were reused.
        if meta["hasModel"]:
            try:
                write_json(self.task.folder / "model.json", model)
            except (Problem, OSError):
                meta.update(hasModel=False, exportWarning=export_warning)
        write_json(self.task.folder / "report.json", report)
        return dict(selected=report["selected"], decision=report["decision"], hasModel=meta["hasModel"])


def work(task, args, stamp):
    """Detached worker. Recheck the reviewed inputs before launching any interpreter."""
    job = _verified(args, stamp)
    deadline = time.monotonic() + job.timeout

    def check():
        task.check()
        if time.monotonic() >= deadline:
            raise Problem("Training exceeded its time limit.", "too_long")

    check()
    session = trainer_bridge.Trainer(
        args["project"], job.trainer["path"], job.trainer["stamp"], check=check, timeout=job.timeout,
    ) if job.trainer else nullcontext(text_trainer)
    with session as trainer:
        return _Run(task, job, trainer, check).run()
