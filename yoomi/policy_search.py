"""Budgeted search over replaceable, trusted components of a decision policy.

A proposer sees development feedback only. The host builds an implementation
from a closed vocabulary and owns the grader. Nothing in this module runs
model-generated code, sees acceptance cases, or deploys the winner.
"""

import math
import random
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from time import perf_counter, process_time

from bluefold.engine import Problem


@dataclass(frozen=True)
class Budget:
    trials: int
    cases: int
    max_cost_per_case: int
    seconds: float
    cpu_seconds: float

    def __post_init__(self):
        if not all(
            type(x) is int and x > 0
            for x in (self.trials, self.cases, self.max_cost_per_case)
        ):
            raise Problem("Use positive integer trial, case and cost limits.")
        for x in (self.seconds, self.cpu_seconds):
            if type(x) not in (int, float) or not 0 < x < math.inf:
                raise Problem("Use positive finite time limits.")


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def validate(space, policy):
    if (
        not isinstance(space, dict)
        or not space
        or not isinstance(policy, dict)
        or space.keys() != policy.keys()
    ):
        raise Problem("Specify exactly one choice per component.")
    for name, options in space.items():
        if (
            not _text(name)
            or name == "passed"
            or not isinstance(options, (tuple, list))
            or not options
            or not all(map(_text, options))
            or len(set(options)) != len(options)
            or policy[name] not in options
        ):
            raise Problem("Choose a valid, distinct text option for each component.")


@dataclass(frozen=True)
class _Trial:
    policy: dict
    passed: frozenset
    critical: int
    cost: int
    failures: Counter
    scores: list

    def rank(self):
        # Critical failures dominate any gain, then ties favor cheaper policies.
        return -self.critical, len(self.passed), -self.cost


def _grade(space, policy, rows, ids, budget):
    seen, passed, stages, scores = set(), set(), Counter(), []
    critical = cost = 0
    for r in rows:
        if (
            not isinstance(r, dict)
            or not _text(r.get("id"))
            or r["id"] in seen
            or len(seen) >= budget.cases
        ):
            raise Problem("Return one result for each distinct case ID.")
        if (
            type(r.get("passed")) is not bool
            or type(r.get("critical")) is not bool
            or (r["critical"] and r["passed"])
        ):
            raise Problem("Supply boolean verdicts and fail every critical violation.")
        if (
            type(r.get("cost")) is not int
            or not 0 <= r["cost"] <= budget.max_cost_per_case
        ):
            raise Problem("Enforce the per-case resource limit in the evaluator.")
        i = len(seen)
        if ids is not None and ids[i] != r["id"]:
            raise Problem("Keep development cases and order stable.")
        seen.add(r["id"])
        if r["passed"]:
            passed.add(i)
        else:
            if not _text(r.get("stage")) or r["stage"] not in space:
                raise Problem("Attribute each failure to a component.")
            stages[r["stage"]] += budget.cases + 1 if r["critical"] else 1
        critical += r["critical"]
        cost += r["cost"]
        scores.append(-1.0 if r["critical"] else float(r["passed"]))
    if len(seen) != budget.cases:
        raise Problem("Missing development cases.")
    return _Trial(policy, frozenset(passed), critical, cost, stages, scores)


def _key(policy):
    return tuple(sorted(policy.items()))


def _sample(space, seen, rng):
    for _ in range(40):
        proposal = {name: rng.choice(choices) for name, choices in space.items()}
        if _key(proposal) not in seen:
            return proposal
    # A bounded fallback when sampling a nearly exhausted, small space.
    for i in range(len(seen) + 1):
        proposal = {}
        for name, choices in space.items():
            i, j = divmod(i, len(choices))
            proposal[name] = choices[j]
        if _key(proposal) not in seen:
            return proposal
    raise Problem("Exhausted the policy space.")


def _propose(space, trials, seen, rng, method, selector):
    if method == "random":
        return _sample(space, seen, rng), [], "sample"
    best = max(range(len(trials)), key=lambda i: trials[i].rank())
    other = None
    if method in ("gepa", "gepa_feedback"):
        parent = selector(
            [(dict(t.policy), list(t.scores)) for t in trials], rng.getrandbits(32)
        )
        if type(parent) is not int or not 0 <= parent < len(trials):
            raise Problem("Invalid parent index.")
    else:
        parent = best
    if method == "yoomi" and len(trials) > 1:
        # Retain even a lower total score if it covers a blind spot.
        champions = trials[best]
        gains = [
            len(t.passed - champions.passed) if t.critical <= champions.critical else 0
            for t in trials
        ]
        if max(gains):
            other = rng.choices(range(len(trials)), weights=gains)[0]
            if rng.random() < 0.5:
                child = {
                    k: rng.choice((champions.policy[k], trials[other].policy[k]))
                    for k in space
                }
                if _key(child) not in seen:
                    return child, [best, other], "combine"
            elif rng.random() < 0.5:
                parent = other
    source = trials[parent]
    modules = [k for k, v in space.items() if len(v) > 1]
    rng.shuffle(modules)
    if method in ("yoomi", "feedback", "gepa_feedback"):
        modules.sort(key=lambda k: source.failures[k], reverse=True)
    for name in modules:
        choices = list(space[name])
        rng.shuffle(choices)
        for value in choices:
            child = {**source.policy, name: value}
            if _key(child) not in seen:
                return child, [parent], name
    return _sample(space, seen, rng), [], "restart"


def search(
    space,
    baseline,
    evaluate,
    *,
    budget,
    seed,
    method="yoomi",
    selector=None,
    proposer=None,
):
    """Return the development winner and search ledger under identical limits.

    The first trial is always the baseline. Each subsequent evaluation uses
    every development case. Trusted callbacks must enforce their own timeouts.
    A late evaluation invalidates this entire run, including earlier winners.
    """
    space, baseline = deepcopy(space), deepcopy(baseline)
    validate(space, baseline)
    if type(seed) is not int or not isinstance(budget, Budget):
        raise Problem("Supply a seed and a search budget.")
    if budget.trials > math.prod(len(v) for v in space.values()):
        raise Problem("Trial budget exceeds the number of distinct policies.")
    if method not in (
        "random",
        "greedy",
        "feedback",
        "gepa",
        "gepa_feedback",
        "yoomi",
        "external",
    ):
        raise Problem("Unknown search method.")
    if method in ("gepa", "gepa_feedback") and not callable(selector):
        raise Problem("Provide the GEPA parent selector.")
    if method == "external" and not callable(proposer):
        raise Problem("Provide the external proposal callback.")
    rng = random.Random(seed)
    trials, ledger, seen, ids = [], [], set(), None
    begin, cpu = perf_counter(), process_time()

    def elapsed():
        wall, used = perf_counter() - begin, process_time() - cpu
        if wall > budget.seconds or used > budget.cpu_seconds:
            raise TimeoutError("Search exceeded its budget. Discard this comparison.")
        return wall, used

    for step in range(budget.trials):
        if step and method == "external":
            policy = deepcopy(proposer(deepcopy(ledger)))
            validate(space, policy)
            if _key(policy) in seen:
                raise Problem("An external proposal repeated an evaluated policy.")
            parents, change = [], "external"
        elif step:
            policy, parents, change = _propose(
                space, trials, seen, rng, method, selector
            )
        else:
            policy, parents, change = baseline, [], "baseline"
        elapsed()
        output = evaluate(dict(policy))
        try:
            iterator = iter(output)
        except TypeError:
            raise Problem("Return an iterable of case results.") from None
        rows = list(islice(iterator, budget.cases + 1))
        trial = _grade(space, policy, rows, ids, budget)
        if ids is None:
            ids = [r["id"] for r in rows]
        trials.append(trial)
        seen.add(_key(policy))
        ledger.append(
            dict(
                policy=policy,
                parents=parents,
                change=change,
                passed=len(trial.passed),
                critical=trial.critical,
                cost=trial.cost,
                lost=len(trials[0].passed - trial.passed),
                fixed=len(trial.passed - trials[0].passed),
                priority=dict(trial.failures),
            )
        )
        elapsed()
    winner = max(range(len(trials)), key=lambda i: trials[i].rank())
    seconds, cpu_seconds = elapsed()
    return dict(
        method=method,
        seed=seed,
        selected=winner,
        policy=dict(trials[winner].policy),
        developmentOnly=True,
        evaluations=len(trials) * len(ids),
        cost=sum(t.cost for t in trials),
        seconds=seconds,
        cpuSeconds=cpu_seconds,
        trials=ledger,
    )
