"""Local experiment history for generated short-label classifiers.

Exact matches suppress repeated trials. Similar experiments only affect scheduling.
"""

import json
import math
import platform
import sys
from collections import defaultdict
from contextlib import contextmanager
from statistics import fmean

from bluefold import traces
from bluefold.engine import Problem
from bluefold.engine.files import digest, home, locked, read_json, write_json

from .research_program import _check

REVISION = "classifier-research-v1"
TABLE = "classifier_experience"


def method(ops):
    """The order in which papers were found is not part of a program."""
    _check(ops)
    return " + ".join(sorted(ops))


def context(rows, protocol, goal, max_ms, *, validation=None, seed=()):
    """Pin input order, references, responses, folds, implementation and limits."""
    runtime = (sys.platform, platform.machine(), platform.python_version())
    observed = [(r["id"], r["prompt"], r["expected"], r["response"]) for r in rows]
    exact = digest(
        [
            REVISION,
            runtime,
            protocol,
            observed,
            seed,
            validation,
            float(goal),
            float(max_ms),
        ]
    )
    # Coarse workload classes, without any per-project identifiers.
    size = len(rows)
    labels = len({r["expected"] for r in rows})
    length = fmean(len(r["prompt"]) for r in rows)
    profile = digest(
        [REVISION, runtime, size.bit_length(), labels.bit_length(), int(length // 50)]
    )
    return dict(exact=exact, profile=profile, goal=goal, maxMs=max_ms, total=size)


@contextmanager
def session(project):
    """Serialize research attempts on one project without locking trace readers."""
    path = traces.folder(project) / "classifier-research.lock"
    if path.is_symlink():
        raise Problem("Use a local research lock.")
    with locked(path, wait=0) as lock:
        if lock is None:
            raise Problem("Research is already running in this project.")
        yield


def _paths():
    path = home() / "classifier-methods.json"
    lock = path.with_suffix(".lock")
    if path.is_symlink() or lock.is_symlink():
        raise Problem("Use a local classifier history file.")
    return path, lock


def _load(path):
    try:
        records = read_json(path, [])
        if not isinstance(records, list):
            raise ValueError
        for row in records:
            if set(row) != {
                "profile",
                "method",
                "cv",
                "meanMs",
                "p95Ms",
                "lossRate",
            } or not isinstance(row["profile"], str):
                raise ValueError
            if row["method"] != method(row["method"].split(" + ")):
                raise ValueError
            if any(
                type(row[k]) not in (int, float)
                or not math.isfinite(row[k])
                or row[k] < 0
                for k in ("cv", "meanMs", "p95Ms", "lossRate")
            ):
                raise ValueError
            if row["cv"] > 1 or row["lossRate"] > 1:
                raise ValueError
        return records
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise Problem("Cannot read the shared classifier history.") from exc


def _pool(new=()):
    path, lock = _paths()
    with locked(lock):
        rows = _load(path)
        if new:
            # Equal score cards are idempotent. No source IDs or raw data leave the project.
            for item in new:
                row = {
                    k: item[k]
                    for k in ("profile", "method", "cv", "meanMs", "p95Ms", "lossRate")
                }
                if row not in rows:
                    rows.append(row)
            write_json(path, rows[-512:])
        return rows


def recall(project, ctx, programs, budget, *, shared=False):
    """Return a bounded schedule and an explanation. Never import weights or verdicts."""
    if type(shared) is not bool or type(budget) is not int or not 1 <= budget <= 32:
        raise Problem("Choose a budget of 1–32 and an explicit sharing setting.")
    index = {method(ops): name for name, ops in programs.items()}
    if len(index) != len(programs):
        raise Problem("Use distinct methods.")
    attempted = {}
    prior = defaultdict(list)
    with traces.store(project) as db:
        if (
            db is not None
            and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)
            ).fetchone()
        ):
            for exact, op, score, mean, p95, lost, fixed, validation in db.execute(
                """SELECT context,method,cv,mean_ms,p95_ms,loss_rate,fixed,validation
                   FROM classifier_experience WHERE profile=? ORDER BY rowid DESC""",
                (ctx["profile"],),
            ):
                if op not in index:
                    continue
                if exact == ctx["exact"]:
                    total = ctx["total"]
                    attempted[op] = dict(
                        name=index[op],
                        correct=round(score * total),
                        total=total,
                        fixed=fixed,
                        lost=round(lost * total),
                        meanMs=mean,
                        p95Ms=p95,
                        validation=json.loads(validation),
                    )
                elif len(prior[op]) < 12:
                    prior[op].append((score, mean, p95, lost))
    for op in attempted:
        prior.pop(op, None)
    # Local observations take precedence over shared hints for that method.
    if shared:
        local = set(prior)
        for row in reversed(_pool()):
            op = row["method"]
            if (
                row["profile"] == ctx["profile"]
                and op in index
                and op not in local
                and op not in attempted
                and len(prior[op]) < 12
            ):
                prior[op].append(
                    (row["cv"], row["meanMs"], row["p95Ms"], row["lossRate"])
                )

    def rank(op):
        examples = prior.get(op)
        if not examples:
            return (1, 0, 0)
        cv, mean, p95, lost = map(fmean, zip(*examples, strict=True))
        tier = 0 if not lost and max(mean, p95) <= ctx["maxMs"] else 2
        return tier, -cv, p95

    pending = sorted((k for k in index if k not in attempted), key=rank)
    # Interleave a previously untested method when a small budget would crowd it out.
    if (
        budget > 1
        and len(pending) > budget
        and all(k in prior for k in pending[:budget])
    ):
        unseen = next((k for k in pending[budget:] if k not in prior), None)
        if unseen:
            pending.remove(unseen)
            pending.insert(budget - 1, unseen)
    selected = [index[k] for k in pending[:budget]]
    reason = (
        "No untried methods remain for these inputs and limits."
        if not pending
        else (
            "Earlier cross-validation, regressions and latency informed the order. All selected methods must be tested again."
            if prior
            else "Using the current evidence order for untried methods."
        )
    )
    return dict(
        saved=0,
        skipped=[index[k] for k in index if k in attempted],
        previous=[attempted[k] for k in index if k in attempted],
        prior=sum(map(len, prior.values())),
        remaining=len(pending) - len(selected),
        scope="shared" if shared else "project",
        recommended=selected,
        reason=reason,
    )


def remember(
    project,
    ctx,
    programs,
    cv,
    history,
    chosen,
    validation,
    *,
    shared=False,
    expected=None,
):
    """Append measured results once. Held-out scores are recorded only on the tested method."""
    if type(shared) is not bool:
        raise Problem("Choose whether to share method scores.")
    scores = {t["name"]: t["correct"] for t in cv["rounds"]}
    total = ctx["total"]
    if sum(cv["sizes"]) != total:
        raise Problem("Cross-validation did not cover the development cases.")
    entries = []
    for trial in history:
        name = trial["name"]
        timing = trial.get("timing", trial)
        lost = trial["lost"] if type(trial["lost"]) is int else len(trial["lost"])
        fixed = trial.get("fixed", 0)
        if type(fixed) is not int:
            fixed = len(fixed)
        score = scores[name]
        if (
            not 0 <= lost <= total
            or not 0 <= fixed <= total - lost
            or not 0 <= score <= total
            or any(
                not math.isfinite(timing[k]) or timing[k] < 0
                for k in ("meanMs", "p95Ms")
            )
        ):
            raise Problem("Invalid classifier trial summary.")
        result = None
        if name == chosen and validation:
            result = dict(
                total=validation["total"],
                before=validation["before"],
                after=validation.get("after", validation.get("correct")),
                fixed=len(validation["fixed"]),
                regressed=len(validation["regressed"]),
            )
        entries.append(
            dict(
                profile=ctx["profile"],
                method=method(programs[name]),
                cv=score / total,
                meanMs=timing["meanMs"],
                p95Ms=timing["p95Ms"],
                lossRate=lost / total,
                fixed=fixed,
                validation=result,
            )
        )
    with traces.store(project, writing=True) as db:
        if expected:
            for version, stamp in expected.items():
                if traces.suite_stamp(traces.regression(db, version)) != stamp:
                    raise Problem("Inputs changed during training. Run again.")
        db.execute("""CREATE TABLE IF NOT EXISTS classifier_experience (
          context TEXT, profile TEXT, method TEXT, cv REAL, mean_ms REAL, p95_ms REAL,
          loss_rate REAL, fixed INTEGER, total INTEGER, goal REAL, limit_ms REAL, validation TEXT,
          PRIMARY KEY(context,method))""")
        added = []
        for row in entries:
            cursor = db.execute(
                """INSERT OR IGNORE INTO classifier_experience VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    ctx["exact"],
                    ctx["profile"],
                    row["method"],
                    row["cv"],
                    row["meanMs"],
                    row["p95Ms"],
                    row["lossRate"],
                    row["fixed"],
                    total,
                    ctx["goal"],
                    ctx["maxMs"],
                    json.dumps(row["validation"]),
                ),
            )
            if cursor.rowcount:
                added.append(row)
        if shared and added:
            _pool(added)
    return len(added)
