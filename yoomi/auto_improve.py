"""Run a trusted, deterministic, text-only agent in the calling Python process."""

import math
from statistics import fmean
from time import perf_counter_ns

from bluefold import regression_gate, traces
from bluefold.auto_improve import LABEL, key
from bluefold.auto_improve import compiler as compile_policy
from bluefold.engine import Problem
from yoomi import api


def _measure(predict, policy, rows, rounds):
    replies = {}
    elapsed = {"before": [], "after": []}
    # Prime both paths. No expected answer, ID or history enters predict().
    for i in range(-1, rounds):
        for j, row in enumerate(rows):
            q = row["prompt"]
            for arm in reversed(elapsed) if (i + j) % 2 else elapsed:
                start = perf_counter_ns()
                raw = predict(q)
                answer = policy(q, raw) if arm == "after" else raw
                ms = (perf_counter_ns() - start) / 1e6
                if (
                    not isinstance(raw, str)
                    or not LABEL.fullmatch(raw.strip())
                    or len(raw) > 16000
                ):
                    raise Problem(
                        "The agent must return one complete text response per request."
                    )
                if i < 0:
                    replies[arm, j] = answer
                elif answer != replies[arm, j]:
                    raise Problem(
                        "A response changed across repeats. Check repeatability first."
                    )
                if raw != replies.setdefault(("raw", j), raw) or raw.strip() != row.get(
                    "response", raw.strip()
                ):
                    raise Problem(
                        "Baseline changed. Record the current agent before optimizing."
                    )
                if i >= 0:
                    elapsed[arm].append(ms)
    timing = {}
    for arm, times in elapsed.items():
        timing[arm] = dict(
            meanMs=round(fmean(times), 4),
            p95Ms=round(sorted(times)[math.ceil(len(times) * 0.95) - 1], 4),
            totalsMs=[
                round(sum(times[j : j + len(rows)]), 3)
                for j in range(0, len(times), len(rows))
            ],
        )
    return {arm: [replies[arm, j] for j in range(len(rows))] for arm in elapsed}, timing


def _compare(project, prefix, rows, answers, goal):
    for arm in ("before", "after"):
        api.import_agent_run(
            project,
            prefix + "-" + arm,
            [
                dict(id=r["id"], prompt=r["prompt"], expected=r["expected"], response=a)
                for r, a in zip(rows, answers[arm], strict=True)
            ],
        )
    card = api.agent_scorecard(
        project, prefix + "-before", prefix + "-after", for_regression=True
    )
    gate = regression_gate.evaluate(card, min_pass_rate=goal if goal < 100 else None)
    return dict(
        before=gate["before"]["pass"],
        after=gate["after"]["pass"],
        total=len(rows),
        status=gate["status"],
        fixed=[r["name"] for r in card["rows"] if r["change"] == "fixed"],
        regressed=[r["name"] for r in card["rows"] if r["change"] == "regressed"],
        remaining=[r["name"] for r in card["rows"] if r["after"]["checked"] == "fail"],
    )


def run(
    project,
    baseline,
    predict,
    validation,
    *,
    goal=100,
    trials=8,
    rounds=5,
    prefix="auto",
    max_slowdown_pct=5,
):
    """Optimize a recorded version and verify a frozen policy on disjoint inputs.

    Calls predict(prompt) twice per pass plus warmup. Use only for a local,
    repeatable agent without external effects. All four output versions are new.
    """
    if (
        type(rounds) is not int
        or not 1 <= rounds <= 10
        or type(max_slowdown_pct) not in (float, int)
        or not 0 <= max_slowdown_pct <= 100
    ):
        raise Problem(
            "Choose 1–10 timing passes and a 0–100 percent slowdown allowance."
        )
    prefix = traces.field(prefix, 24, "a short experiment name")
    plan = api.auto_improve_agent(project, baseline, goal, trials)
    if plan["decision"] != "validate":
        return plan
    process = compile_policy(plan["policy"])
    with traces.store(project) as db:
        cases = traces.regression(db, baseline)
        if traces.suite_stamp(cases) != plan["stamp"]:
            raise Problem("Baseline changed during selection.")
        for split in ("dev", "fresh"):
            for arm in ("before", "after"):
                if next(
                    traces.records(
                        db, version=f"{prefix}-{split}-{arm}", summaries=True
                    ),
                    None,
                ):
                    raise Problem("Choose a new experiment name.")
    dev = [
        dict(id=name, prompt=r["prompt"], expected=r["expected"], response=r["actual"])
        for name, r in cases.items()
    ]
    ids = set(cases)
    seen = {key(r["prompt"]) for r in dev}
    if not isinstance(validation, list) or not 1 <= len(validation) <= 5000:
        raise Problem("Provide 1–5,000 new validation cases.")
    fresh = []
    for r in validation:
        if not isinstance(r, dict) or set(r) != {"id", "prompt", "expected"}:
            raise Problem("Provide only id, prompt and expected for validation.")
        item = {
            k: traces.field(r.get(k), limit, k, multiline=k != "id")
            for k, limit in (("id", 80), ("prompt", 16000), ("expected", 16000))
        }
        if not LABEL.fullmatch(item["expected"]):
            raise Problem("Use a single short label for each expected answer.")
        normalized = key(item["prompt"])
        if not normalized or normalized in seen or item["id"] in ids:
            raise Problem("Use distinct IDs and prompts across both sets.")
        seen.add(normalized)
        ids.add(item["id"])
        fresh.append(item)
    live = {}
    for split, rows, n in (("dev", dev, 1), ("fresh", fresh, rounds)):
        answers, timing = _measure(predict, process, rows, n)
        if api.regression_suite(project, baseline)["stamp"] != plan["stamp"]:
            raise Problem("Baseline changed during live evaluation.")
        comparison = _compare(project, prefix + "-" + split, rows, answers, goal)
        live[split] = dict(**comparison, timing=timing, rounds=n)
    times = live["fresh"]["timing"]
    speed = all(
        times["after"][k] <= times["before"][k] * (1 + max_slowdown_pct / 100)
        for k in ("meanMs", "p95Ms")
    )
    passed = speed and all(t["status"] == "passed" for t in live.values())
    return dict(
        **{k: v for k, v in plan.items() if k != "decision"},
        live=live,
        speedMet=speed,
        maxSlowdownPct=max_slowdown_pct,
        decision="review" if passed else "blocked",
    )
