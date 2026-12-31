"""Choose the best CLI candidate on development data and freeze the trained head."""

import argparse
import hashlib
import json
from pathlib import Path

import auto_repair
import command_head as head
import continue_repair
import numpy as np
import repair_checks
from command_head import DATA

from yoomi import api


def evaluate(rows, predictions, calls):
    before = [r["expected"] == r["after"] for r in rows]
    after = [r["expected"] == p.strip() for r, p in zip(rows, predictions, strict=True)]
    fixed = [
        r["id"] for r, b, a in zip(rows, before, after, strict=True) if not b and a
    ]
    regressed = [
        r["id"] for r, b, a in zip(rows, before, after, strict=True) if b and not a
    ]
    return dict(
        correct=sum(after), fixes=len(fixed), regressions=len(regressed), calls=calls
    )


def rank(trial):
    clean = trial["fixes"] > 0 and not trial["regressions"]
    return (
        not clean,
        -trial["correct"],
        trial["regressions"],
        trial["calls"],
        trial["name"],
    )


def name(spec):
    return "-".join(
        [
            "+".join(spec["models"]),
            spec["style"],
            spec["pooling"],
            str(spec["penalty"]),
            str(spec["cutoff"]),
        ]
    )


def search(folder):
    train, rows = head.datasets()
    trials, winners = [], {}
    for spec, indices in head.grid(folder, train, rows):
        picks = [head.LABELS[i] if i >= 0 else None for i in indices]
        predictions = [p or r["after"] for p, r in zip(picks, rows, strict=True)]
        calls = len(spec["models"]) * len(rows) + sum(
            p is None and r["afterCall"] for p, r in zip(picks, rows, strict=True)
        )
        trial = dict(name=name(spec), **evaluate(rows, predictions, calls))
        trials.append(trial)
        key = "+".join(spec["models"])
        if key not in winners or rank(trial) < rank(winners[key]):
            winners[key] = dict(**trial, spec=spec, picks=picks, answers=predictions)
    trials.sort(key=rank)
    for key, winner in winners.items():
        print(key, {k: winner[k] for k in trials[0]})
    continue_repair.write(folder / "grid.json", trials)
    continue_repair.write(folder / "finalists.json", list(winners.values()))
    return list(winners.values())


def alternatives(rows):
    prompt = json.loads((DATA / "prompt.json").read_text())
    if len(prompt) != len(rows):
        raise ValueError("Wrong number of prompt answers")
    for mode in ("reuse", "full"):
        answers = [
            r.get("full_answer", r["answer"]) if mode == "full" else r["answer"]
            for r in prompt
        ]
        yield dict(
            name="action-" + mode,
            answers=answers,
            mismatches=sum(r["mismatch"] for r in prompt),
            capped=sum(r["capped"] for r in prompt),
            **evaluate(rows, answers, len(rows)),
        )
    adapters = json.loads((DATA / "adapters.json").read_text())
    for run in adapters["runs"]:
        if [c["id"] for c in run["cases"]] != [r["id"] for r in rows]:
            raise ValueError("Adapter order mismatch")
        answers = [c["response"] for c in run["cases"]]
        yield dict(
            name=f"lora-{run['steps']}",
            answers=answers,
            capped=sum(c["capped"] for c in run["cases"]),
            **evaluate(rows, answers, len(rows)),
        )


def baseline(project, version, rows):
    api.import_agent_run(
        project,
        version,
        [
            dict(
                id=r["id"],
                prompt=r["prompt"],
                expected=r["expected"],
                response=r["after"],
            )
            for r in rows
        ],
    )
    return api.regression_memory(project, version, [])


def compare(project, base, version, rows, answers):
    memory = api.regression_memory(project, base, [])
    result = api.score_traces(
        project,
        base,
        version,
        memory["stamp"],
        [dict(id=r["id"], response=p) for r, p in zip(rows, answers, strict=True)],
    )
    if result["missing"]:
        raise ValueError("Incomplete coverage")
    return repair_checks.compare(project, base, version)


def routed(rows, picks, models):
    answers, calls = [], len(models) * len(rows)
    for r, p in zip(rows, picks, strict=True):
        answers.append(p or r["after"])
        calls += p is None and r["afterCall"]
    return answers, calls


def verify_route(rows):
    idx = auto_repair.index(continue_repair.frozen()["aliases"])
    for r in rows:
        direct = auto_repair.route(r["prompt"], idx)
        if (direct is None) != r["afterCall"] or (direct or r["model"]) != r["after"]:
            raise ValueError("Incumbent route changed")


def choose(project, rows, heads):
    verify_route(rows)
    base = "incumbent-216"
    memory = baseline(project, base, rows)
    if memory["unresolved"] != [r["id"] for r in rows[:26]]:
        raise ValueError("Development queue mismatch")
    reports, eligible = [], []
    for trial in [*heads, *alternatives(rows)]:
        if trial.get("capped"):
            reports.append(dict(name=trial["name"], capped=trial["capped"]))
            continue
        report = compare(project, base, trial["name"], rows, trial["answers"])
        if (report["after"], len(report["fixed"]), len(report["regressed"])) != (
            trial["correct"],
            trial["fixes"],
            trial["regressions"],
        ):
            raise ValueError("Local and Yoomi comparisons disagree")
        if "spec" in trial:
            answers, calls = routed(rows, trial["picks"], trial["spec"]["models"])
            if answers != trial["answers"] or calls != trial["calls"]:
                raise ValueError("Route replay mismatch")
        summary = {k: v for k, v in trial.items() if k not in ("picks", "answers")}
        print(
            summary["name"],
            summary["correct"],
            summary["fixes"],
            summary["regressions"],
            flush=True,
        )
        reports.append(summary)
        if not trial.get("mismatches"):
            eligible.append(trial)
    winner = min(eligible, key=rank)
    return winner, reports


def fit_final(project, folder, model_dir):
    train, rows = head.datasets()
    heads = search(folder)
    winner, reports = choose(project, rows, heads)
    if "spec" not in winner:
        raise RuntimeError("No head selected. Leave the incumbent in place.")
    spec = winner["spec"]
    params = head.fit(folder, spec, train, rows)
    np.savez(project / "command-head.npz", **params)
    picks = head.infer(spec, params, [r["prompt"] for r in rows], model_dir)
    answers, calls = routed(rows, picks, spec["models"])
    report = compare(project, "incumbent-216", "refit-216", rows, answers)
    print("Refit", report, calls, flush=True)
    result = dict(
        selected=winner["name"],
        spec=spec,
        grid_size=len(json.loads((folder / "grid.json").read_text())),
        trials=reports,
        refit=dict(picks=picks, calls=calls, report=report),
    )
    result["weights_sha256"] = hashlib.sha256(
        (project / "command-head.npz").read_bytes()
    ).hexdigest()
    continue_repair.write(DATA / "selection.json", result)
    (DATA / "folds.json").write_text(
        json.dumps([{"spec": h["spec"], "picks": h["picks"]} for h in heads]) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="features from command_head.py")
    parser.add_argument("project", type=Path, help="new Yoomi project")
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    args.project.mkdir(parents=True)
    fit_final(args.project, args.folder, args.model_dir)
