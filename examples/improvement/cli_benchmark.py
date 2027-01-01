"""Diagnose a plateau on a new balanced CLI benchmark with two frozen routes."""

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from time import perf_counter

from bluefold.cli import parser
from yoomi import (
    benchmark,
    evaluation_audit,
    routing,
    routing_joint,
    routing_verification,
    semantic_training,
)

from . import (
    cli_joint,
    cli_reranker,
    cli_research,
    cli_semantic,
    cli_tasks,
    cli_workflows,
)
from .assistant import training_cases
from .cli_discovery import _read, _save

_DATA = Path(__file__).with_name("cli-benchmark")


def _check(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"The frozen file {path.name} changed.")


def _balance(rows, labels, quotas):
    target = Counter({(k, kind): n for k in labels for kind, n in quotas.items()})
    if Counter((r["expected"], r["kind"]) for r in rows) != target:
        raise ValueError(
            "Require the planned count for every command and request kind."
        )
    if len({(r["expected"], r["group"]) for r in rows}) != len(rows):
        raise ValueError("Each command needs distinct source groups.")


def _catalog():
    return set(
        next(
            action.choices
            for action in parser()._actions
            if isinstance(action, argparse._SubParsersAction)
        )
    )


def _load(root):
    protocol = _read(_DATA / "protocol.json")
    for name, digest in protocol["files"].items():
        _check((root if "/" in name else _DATA) / name, digest)
    data = training_cases(include_validation=False)
    train = data["training"]
    labels = {r["expected"] for r in train}
    history = _read(root / "p31/measurements.json")
    dev = _read(_DATA / "development.json")
    gaps = _read(_DATA / "unsupported.json")
    _balance(dev, labels, {"direct": 2, "contrast": 2})
    if labels & {r["expected"] for r in gaps} or _catalog() != labels | {
        r["expected"] for r in gaps
    }:
        raise ValueError("Reconcile the current CLI commands with the benchmark.")
    prior = (
        train
        + _read(root / "p31/screened.json")["examples"]
        + sum(history.values(), [])
        + cli_tasks.requests()
        + _read(root / "strategy-review/probe32.json")
    )
    splits = dict(prior=prior, development=dev, unsupported=gaps)
    splits["workflows"] = cli_workflows.requests()
    return data, protocol, history, splits


def _models(data, root, encoder, reranker, protocol):
    import mlx.core as mx

    mx.set_cache_limit(128 * 1024**2)
    folder = root / "p31"
    gate = _read(folder / "gate.json")
    for name, digest in protocol["reranker"].items():
        _check(reranker / name, digest)
    _check(folder / "head.json", gate["head"])
    _check(folder / "specialist.safetensors", gate["checkpoint"])
    enc = cli_semantic.Encoder(encoder)
    model, labels = cli_semantic._load(enc, folder)
    if set(labels) != {r["expected"] for r in data["training"]}:
        raise ValueError("Incompatible specialist vocabulary.")
    base, _ = cli_research._ordinary(data)
    scorer = cli_reranker.scorer(reranker, cache_prefix=True)
    quick, slow = cli_joint.predictors(data["training"], base, scorer)
    policy = gate["fallback"]
    reference = routing.bind(policy, quick, slow)

    def predict(text):
        return cli_semantic._top(
            semantic_training.scores(enc, model, [text])[0], labels
        )

    candidate = cli_semantic.cascade(predict, reference, gate["threshold"])
    seed = data["training"][0]["input"]
    predict(seed)
    slow(seed, quick(seed))
    return (reference, candidate, quick, slow, policy), scorer


def _verify(dev, reference, candidate):
    for row in dev:
        text = row["input"]
        old, new = reference(text), candidate(text)
        if (
            old["response"] != row["baseline"]
            or old["cost"] != row["baselinePairs"]
            or new["cost"] != row["pairs"]
            or any(new[k] != row[k] for k in ("response", "direct", "specialist"))
        ):
            raise ValueError(
                "The live routes did not reproduce the archived decisions."
            )


def _probes(text, top, quick, slow, policy):
    q = routing_joint.select(quick(text), policy["variant"])
    choices, cached = q.context
    if choices[0] != q.response:
        raise ValueError("Expected the fast answer first.")
    wide = list(dict.fromkeys([*choices, *top]))

    def force(options):
        result = slow(text, replace(q, context=(options, cached), cost=len(options)))
        state = routing_verification.decision(
            q.response, result.response, result.advantage, policy["route"]["threshold"]
        )
        return dict(
            choices=options,
            raw=result.response,
            verification=state,
            response=result.response if state == "accepted" else q.response,
        )

    compact = force(choices)
    return dict(
        fast=q.response,
        compact=compact,
        wide=compact if wide == list(choices) else force(wide),
    )


def _measure(rows, reference, candidate, quick, slow, policy):
    results = []
    for i, row in enumerate(rows):
        text = row["input"]
        outputs = {}
        methods = [("baseline", reference), ("candidate", candidate)]
        for name, fn in methods[::-1] if i % 2 else methods:
            answer, ms = cli_semantic._time(fn, text)
            outputs[name] = dict(answer, ms=ms)
        old, new = outputs["baseline"], outputs["candidate"]
        if not new["direct"] and any(
            old[k] != new[k] for k in ("response", "cost", "called")
        ):
            raise ValueError("The fallback changed between routes.")
        probes = _probes(text, new["top"], quick, slow, policy)
        if old["called"] and old["response"] != probes["compact"]["response"]:
            raise ValueError("The compact control changed the original ranking.")
        results.append(dict(id=row["id"], **outputs, **probes))
    return results


def _archive(rows, seen):
    cases = [
        dict(r, coverage="covered" if r["expected"] in seen else "missing")
        for r in rows
    ]
    return benchmark.paired(
        cases,
        {r["id"]: r["baseline"] for r in rows},
        {r["id"]: r["response"] for r in rows},
        by=["coverage"],
    )


def _timing(outputs):
    times = sorted(row["ms"] for row in outputs)
    return dict(
        meanMs=fmean(times),
        p95Ms=times[math.ceil(len(times) * 0.95) - 1],
        calls=sum(row["called"] for row in outputs),
        pairs=sum(row["cost"] for row in outputs),
    )


def _diagnose(rows, outputs):
    # Attribute each remaining error once, in the order of the least change
    # needed to make a correct answer available to a selector.
    errors = Counter()
    for row in rows:
        p, y = outputs[row["id"]], row["expected"]
        if p["candidate"]["response"] == y:
            continue
        if p["baseline"]["response"] == y:
            errors["wrongOverride"] += 1
        elif p["candidate"]["specialist"] == y:
            errors["unusedSpecialist"] += 1
        elif p["compact"]["response"] == y:
            errors["forceCompact"] += 1
        elif p["wide"]["response"] == y:
            errors["forceWide"] += 1
        elif y in p["wide"]["choices"]:
            errors["rankingOrVerification"] += 1
        else:
            errors["absentEvenAfterExpansion"] += 1
    opportunities = {
        "selectBetweenExistingAnswers": errors["wrongOverride"]
        + errors["unusedSpecialist"],
        "selectivelyRerank": errors["forceCompact"] + errors["forceWide"],
        "testRankingEvidence": errors["rankingOrVerification"],
        "testRetrieval": errors["absentEvenAfterExpansion"],
    }
    return dict(
        errors=dict(errors),
        opportunities=opportunities,
        nextPilot=max(opportunities, key=opportunities.get) if errors else None,
    )


def _score(cases, results, seen):
    rows = [
        dict(r, coverage="covered" if r["expected"] in seen else "missing")
        for r in cases
    ]
    out = {r["id"]: r for r in results}
    if len(out) != len(results):
        raise ValueError("Repeated prediction ID.")
    arms = {
        k: {i: r[k]["response"] for i, r in out.items()}
        for k in ("baseline", "candidate", "compact", "wide")
    }
    arms["specialist"] = {i: r["candidate"]["specialist"] for i, r in out.items()}
    arms["fast"] = {i: r["fast"] for i, r in out.items()}

    def compare(a, b, *by):
        return benchmark.paired(rows, arms[a], arms[b], by=by)

    primary = compare("baseline", "candidate", "coverage", "kind", "expected")
    options = {}
    for name in ("compact", "wide"):
        options[name] = dict(
            calls=len(rows),
            pairs=sum(len(p[name]["choices"]) for p in results),
            recall=sum(r["expected"] in out[r["id"]][name]["choices"] for r in rows),
            rawCorrect=sum(r["expected"] == out[r["id"]][name]["raw"] for r in rows),
            vsP31=compare("candidate", name),
        )
    return dict(
        primary=primary,
        timing={k: _timing([p[k] for p in results]) for k in ("baseline", "candidate")},
        alternatives=compare("baseline", "specialist"),
        fastVsP28=compare("fast", "baseline"),
        forceVsP28=compare("baseline", "compact"),
        expansionVsCompact=compare("compact", "wide"),
        probes=options,
        **_diagnose(rows, out),
    )


def _workflows(reference, candidate):
    control = {r["input"]: r["expected"] for r in cli_workflows._tasks()}
    checked = cli_workflows.run(control.__getitem__)
    if checked["passed"] != checked["total"]:
        raise ValueError("Known-correct commands failed the workflow controls.")
    results = dict(control=checked)
    routes = {
        r["input"]: dict(id=r["id"])
        for r in cli_tasks.requests() + cli_workflows.requests()
    }
    for name, fn in (("baseline", reference), ("candidate", candidate)):

        def select(text, fn=fn, name=name):
            answer = fn(text)
            if name == "baseline":
                routes[text]["baseline"] = answer["response"]
            else:
                routes[text]["specialist"] = answer["specialist"]
            return answer["response"]

        results[name] = dict(
            original=cli_tasks.run(select), added=cli_workflows.run(select)
        )
    return results, list(routes.values())


def _pilot(cases, results, scorer, policy):
    from . import cli_discovery

    plan = _read(_DATA / "pilot.json")
    _check(_DATA.parents[1] / "inference/docs-assistant/commands.txt", plan["catalog"])
    docs = cli_discovery._catalog()
    predictions = {r["id"]: r for r in results}
    calls = []
    floor = policy["route"]["threshold"]
    for row in cases:
        key = row["id"]
        prediction = predictions[key]
        old = prediction["baseline"]["response"]
        other = prediction["candidate"]["specialist"]
        if old != other:
            start = perf_counter()
            proposal, margin = cli_research._winner(
                row["input"], [old, other], docs, scorer
            )
            state = routing_verification.decision(old, proposal, margin, floor)
            calls.append(
                dict(
                    id=key,
                    proposal=proposal,
                    advantage=margin,
                    verification=state,
                    ms=1000 * (perf_counter() - start),
                )
            )
    return calls


def _review(cases, results, calls, floor):
    before = {r["id"]: r["baseline"]["response"] for r in results}
    other = {r["id"]: r["candidate"]["specialist"] for r in results}
    needed = {k for k in before if before[k] != other[k]}
    if len(calls) != len(needed) or {r["id"] for r in calls} != needed:
        raise ValueError("Review every disagreement exactly once.")
    after = before.copy()
    for row in calls:
        key, proposal = row["id"], row["proposal"]
        routing_verification.validate(row["advantage"])
        state = routing_verification.decision(
            before[key], proposal, row["advantage"], floor
        )
        if proposal not in (before[key], other[key]) or state != row["verification"]:
            raise ValueError("Inconsistent disagreement review.")
        if state == "accepted":
            after[key] = proposal
    comparison = benchmark.paired(cases, before, after)
    return dict(
        comparison=comparison,
        extraCalls=len(calls),
        extraPairs=2 * len(calls),
        decision="stop"
        if comparison["lost"] or not comparison["fixed"]
        else "needsHistoricalCheck",
    )


_RESERVE = "c0a3e7234aa9a6f4b1ecfcbcc4879dc59e74bd62add077bc193756fa90c06128"


def _audit(data, splits, reserve):
    """Curator-only. Never return a reserved row or pass it to a predictor."""
    training = data["training"]
    labels = {r["expected"] for r in training}
    missing = labels - {r["expected"] for r in data["development"]}
    if {r["expected"] for r in cli_workflows._tasks()} != missing:
        raise ValueError("Check workflow coverage for every formerly omitted command.")
    if reserve is not None:
        _check(reserve, _RESERVE)
        rows = _read(reserve)
        _balance(rows, labels, {"direct": 1, "contrast": 1, "contextual": 1})
        splits = dict(splits, reserve=rows)
    return dict(
        separation=benchmark.separation(splits),
        old=evaluation_audit.audit(training, data["development"]),
        balanced=evaluation_audit.audit(training, splits["development"]),
        formerlyMissing=sorted(missing),
        unsupported=sorted(_catalog() - labels),
        reserveDigest=_RESERVE if reserve is not None else None,
    )


def _task_score(workflows, name):
    field = "cases" if name == "original" else "rows"

    def passing(report):
        rows = report[field]
        ids = {r["id"] for r in rows}
        passed = {r["id"] for r in rows if r["passed"] is True}
        if (
            len(ids) != len(rows)
            or len(ids) != report["total"]
            or len(passed) != report["passed"]
        ):
            raise ValueError("Inconsistent workflow evidence.")
        return ids, passed

    ids, a = passing(workflows["baseline"][name])
    matched, b = passing(workflows["candidate"][name])
    if name == "added":
        control, required = passing(workflows["control"])
        if ids != control or control != required:
            raise ValueError("Incomplete workflow controls.")
    if not ids or ids != matched:
        raise ValueError("Require paired workflow results.")
    return dict(
        total=len(ids),
        before=len(a),
        after=len(b),
        fixed=sorted(b - a),
        lost=sorted(a - b),
    )


def run(root, *, reserve=None, encoder=None, reranker=None, output=None, replay=None):
    data, protocol, history, splits = _load(root)
    audit = _audit(data, splits, reserve)
    seen = {r["expected"] for r in data["development"]}
    cases = splits["development"]
    if replay is None:
        output.mkdir(parents=True, exist_ok=False)
        start = perf_counter()
        models, scorer = _models(data, root, encoder, reranker, protocol)
        _verify(history["development"][:12], *models[:2])
        predictions = dict(
            development=_measure(cases, *models),
            unsupported=_measure(splits["unsupported"], *models),
            elapsedSeconds=perf_counter() - start,
        )
        _save(output / "predictions.json", predictions)
        workflows, routes = _workflows(*models[:2])
        dev_routes = [
            dict(
                id=r["id"],
                baseline=r["baseline"]["response"],
                specialist=r["candidate"]["specialist"],
            )
            for r in predictions["development"]
        ]
        _save(output / "routes.json", dev_routes + routes)
        _save(output / "workflows.json", workflows)
    else:
        predictions = _read(replay / "predictions.json")
        workflows = _read(replay / "workflows.json")

    dev = predictions["development"]
    score = _score(cases, dev, seen)
    pilot = None
    if score["nextPilot"] == "selectBetweenExistingAnswers":
        policy = _read(root / "p31/gate.json")["fallback"]
        if replay is None:
            calls = _pilot(cases, dev, scorer, policy)
            _save(output / "pilot.json", calls)
        else:
            calls = _read(replay / "pilot.json")
        pilot = _review(cases, dev, calls, policy["route"]["threshold"])

    archived = {k: _archive(rows, seen) for k, rows in history.items()}
    gaps = predictions["unsupported"]
    if len(gaps) != len(splits["unsupported"]):
        raise ValueError("Missing unsupported command probes.")
    report = dict(
        audit=audit,
        archived=archived,
        development=score,
        unsupported=benchmark.paired(
            splits["unsupported"],
            *[
                {r["id"]: r[k]["response"] for r in gaps}
                for k in ("baseline", "candidate")
            ],
        ),
        workflows={
            name: _task_score(workflows, name) for name in ("original", "added")
        },
        pilot=pilot,
        historicalVeto=bool(archived["regression"]["lost"]),
        acceptance="unscored",
        decision="diagnosticOnly",
    )
    if replay is None:
        _save(output / "summary.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("dist"))
    p.add_argument(
        "--reserve", type=Path, help="Optional private file for overlap checks only."
    )
    p.add_argument("--encoder", type=Path)
    p.add_argument("--reranker", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output and (not args.encoder or not args.reranker):
        p.error("Supply both local model directories for a live run.")
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
