"""Compare optimizers on identical frozen features and a stateful agent.

The separate search and assess commands enforce a policy freeze before scoring.
Run the tool from the project root. See README.md for the inputs and protocol.
"""

import argparse
import hashlib
import json
import random
import statistics
from dataclasses import asdict
from pathlib import Path

from yoomi import policy_search as ps

from . import bank_transfer, gepa_trial, paired_trials, policy_text, refund_env
from .assistant import training_cases
from .cli_discovery import _catalog, _read, _save

HERE = Path(__file__).parent
METHODS = ("random", "greedy", "gepa", "tpe", "feedback", "gepa_feedback", "yoomi")
TASKS = ("cli", "bank", "refund")
SEEDS = tuple(range(3700, 3720))
TRIALS = 16
WALL = 5
CPU = 5


def _plan():
    return dict(
        methods=list(METHODS),
        seeds=list(SEEDS),
        trials=TRIALS,
        seconds=WALL,
        cpuSeconds=CPU,
        tasks=list(TASKS),
        gepa=gepa_trial.VERSION,
        primary="Banking77 paired test accuracy averaged over the fixed seeds. Compare Yoomi with each control.",
        secondary="Frozen CLI policies transferred to Banking77. CLI reuse is retrospective. Refund scenarios test final state.",
        deployment="No automatic promotion. Require zero critical failures and no lost historical passes.",
        objective="Minimize critical failures, then maximize passes, then minimize tool calls. Earliest tie wins.",
    )


def _tpe(space, seed, budget):
    import optuna

    state = None
    pending = None

    def propose(history):
        nonlocal state, pending
        dist = {
            k: optuna.distributions.CategoricalDistribution(v) for k, v in space.items()
        }
        if state is None:
            sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=5)
            state = optuna.create_study(direction="maximize", sampler=sampler)
        last = history[-1]
        score = (
            last["passed"]
            - (budget.cases + 1) * last["critical"]
            - last["cost"] / (1 + budget.cases * budget.max_cost_per_case)
        )
        if pending is None:
            state.add_trial(
                optuna.trial.create_trial(
                    params=last["policy"], distributions=dist, value=score
                )
            )
        else:
            state.tell(pending, score)
        for _ in range(100):
            pending = state.ask(fixed_distributions=dist)
            if not any(h["policy"] == pending.params for h in history):
                return pending.params
            state.tell(pending, state=optuna.trial.TrialState.FAIL)
        raise RuntimeError("Too many duplicate TPE proposals.")

    return propose


def _task(name, args, *, final):
    if name == "refund":

        def evaluate(policy):
            return refund_env.evaluate(policy, "holdout" if final else "development")

        return refund_env.SPACE, refund_env.BASELINE, evaluate, {}
    if name == "bank":
        data = bank_transfer.load(args.bank, include_test=final)
        rows = data["test" if final else "development"]
        descriptions = {}
    elif name == "cli":
        data = training_cases(include_validation=False)
        rows = (
            _read(HERE / "cli-transfer-check.json")
            if final
            else _read(HERE / "cli-benchmark/development.json")
        )
        descriptions = _catalog()
    else:
        raise ValueError("Unknown task.")
    predict, alternatives, info = policy_text.build(
        data["training"],
        [r["input"] for r in rows],
        descriptions,
        args.encoder,
        args.cache,
    )
    info["training"] = len(data["training"])
    info["dataset"] = hashlib.sha256(
        json.dumps([data["training"], rows], sort_keys=True).encode()
    ).hexdigest()
    return (
        policy_text.SPACE,
        policy_text.BASELINE,
        policy_text.grader(rows, predict, alternatives),
        info,
    )


def _race(name, args):
    space, base, grade, metadata = _task(name, args, final=False)
    n = len(grade(base))
    budget = ps.Budget(
        TRIALS, n, refund_env.MAX_CALLS if name == "refund" else 1, WALL, CPU
    )
    trials = {method: [] for method in METHODS}
    for seed in SEEDS:
        order = list(METHODS)
        random.Random(seed).shuffle(order)
        for method in order:
            result = ps.search(
                space,
                base,
                grade,
                budget=budget,
                seed=seed,
                method="external" if method == "tpe" else method,
                selector=gepa_trial.choose,
                proposer=_tpe(space, seed, budget) if method == "tpe" else None,
            )
            result["method"] = method
            trials[method].append(result)
    return dict(budget=asdict(budget), metadata=metadata, trials=trials)


def _sources():
    files = [
        Path(m.__file__)
        for m in (ps, policy_text, gepa_trial, refund_env, bank_transfer, paired_trials)
    ]
    files.extend(
        [
            Path(__file__),
            HERE / "cli-benchmark/development.json",
            HERE / "cli-transfer-check.json",
            HERE / "assistant.py",
            HERE / "semantic_encoder.py",
            HERE / "cli_discovery.py",
            HERE.parent / "inference/docs-assistant/commands.txt",
            HERE.parent / "inference/docs-assistant/model-study/practice.json",
        ]
    )
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def _freeze(races):
    return dict(
        plan=_plan(),
        source=_sources(),
        logs={
            k: hashlib.sha256(
                json.dumps(task, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            for k, task in races.items()
        },
        winners={
            k: {
                method: [r["policy"] for r in runs]
                for method, runs in task["trials"].items()
            }
            for k, task in races.items()
        },
    )


def search(args):
    import optuna

    gepa_trial.require()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.folder.mkdir(parents=True, exist_ok=False)
    _save(
        args.folder / "plan.json",
        dict(_plan(), source=_sources(), optuna=optuna.__version__),
    )
    races = {}
    for name in TASKS:
        races[name] = _race(name, args)
        _save(args.folder / f"{name}.json", races[name])
        print(name, "search completed", flush=True)
    _save(args.folder / "frozen.json", _freeze(races))
    print("Frozen SHA-256", _digest(args.folder / "frozen.json"))


def _digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _score(grade, policy, expected_ids):
    rows = grade(dict(policy))
    if [r["id"] for r in rows] != expected_ids:
        raise ValueError("The external evaluator changed the case order.")
    return dict(
        passed=[r["passed"] for r in rows],
        critical=sum(r["critical"] for r in rows),
        cost=sum(r["cost"] for r in rows),
    )


def _comparison(outputs):
    reference = outputs["yoomi"]
    return {
        method: paired_trials.compare(
            [r["passed"] for r in rows], [r["passed"] for r in reference]
        )
        for method, rows in outputs.items()
        if method != "yoomi"
    }


def _assess_task(name, args, races, freeze):
    _, base, grade, metadata = _task(name, args, final=True)
    ids = [r["id"] for r in grade(base)]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Require unique target cases.")
    policies = dict(freeze["winners"][name], baseline=[base for _ in SEEDS])
    if name == "bank":
        policies.update({"cli_" + m: p for m, p in freeze["winners"]["cli"].items()})
    outputs = {m: [_score(grade, p, ids) for p in policies[m]] for m in policies}
    stats = {}
    mean = statistics.fmean
    for method, runs in outputs.items():
        lost = [
            sum(a and not b for a, b in zip(ref["passed"], r["passed"], strict=True))
            for ref, r in zip(outputs["baseline"], runs, strict=True)
        ]
        results = dict(
            lostVsBaseline=mean(lost),
            fixedVsBaseline=mean(
                sum(r["passed"]) - sum(outputs["baseline"][0]["passed"]) + n
                for n, r in zip(lost, runs, strict=True)
            ),
            passes=mean(sum(r["passed"]) for r in runs),
            critical=mean(r["critical"] for r in runs),
            unsafeRuns=sum(bool(r["critical"]) for r in runs),
            cost=mean(r["cost"] for r in runs),
        )
        if method in METHODS:
            logs = races[name]["trials"][method]
            picked = [t["trials"][t["selected"]] for t in logs]
            results.update(
                protectedGains=sum(
                    t["lost"] == 0
                    and not t["critical"]
                    and not r["critical"]
                    and lost_count == 0
                    and sum(r["passed"]) > sum(outputs["baseline"][0]["passed"])
                    for t, r, lost_count in zip(picked, runs, lost, strict=True)
                ),
                devPasses=mean(t["passed"] for t in picked),
                devLost=mean(t["lost"] for t in picked),
                devCritical=mean(t["critical"] for t in picked),
                devCost=mean(t["cost"] for t in logs),
                meanMs=1000 * mean(t["seconds"] for t in logs),
                meanCpuMs=1000 * mean(t["cpuSeconds"] for t in logs),
            )
        stats[method] = results
    return dict(
        total=len(ids),
        metadata=metadata,
        methods=stats,
        vsYoomi=_comparison(outputs),
        outcomes=outputs,
    )


def assess(args):
    folder = args.folder
    lock = folder / "frozen.json"
    races = {k: _read(folder / f"{k}.json") for k in TASKS}
    freeze = _read(lock)
    if (
        _digest(lock) != args.digest
        or _freeze(races) != freeze
        or _read(folder / "plan.json")["source"] != freeze["source"]
    ):
        raise ValueError(
            "The frozen methods, protocol or source changed before assessment."
        )
    # Refuse accidental re-use. This is a local process guard, not a secret store.
    with (folder / "assessment.lock").open("x") as f:
        f.write(args.digest + "\n")
    report = {}
    for name in TASKS:
        result = _assess_task(name, args, races, freeze)
        _save(folder / f"{name}-outcomes.json", result.pop("outcomes"))
        report[name] = result
        _save(folder / "assessment.json", report)
        print(
            name,
            result["total"],
            {m: r["passes"] for m, r in result["methods"].items()},
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["search", "assess"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--digest")
    args = parser.parse_args()
    if args.mode == "search":
        search(args)
    else:
        assess(args)


if __name__ == "__main__":
    main()
