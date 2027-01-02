"""Choose a shortlist generator and dispatch rule under a per-split tail limit."""

import math
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

from bluefold.engine import Problem

from . import routing, routing_gain, routing_recall
from . import routing_verification as verification
from .improvement import _finite

SCHEMA = "yoomi-rerank-joint-v1"
_FIXED = "fixed"
_OUTCOMES = {
    "elapsedms",
    "p95ms",
    "variants",
    "live",
    "response",
    "called",
    "verification",
    "correct",
    "passed",
    "outcome",
    "label",
    "expanded",
    "candidates",
}


def _precall(names):
    if isinstance(names, (list, dict)) and any(
        isinstance(k, str) and k.casefold() in _OUTCOMES for k in names
    ):
        raise Problem(
            "Use only pre-call signals. Keep timings and outcomes outside signals."
        )


def _name(value):
    return isinstance(value, str) and re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_-]{0,39}", value
    )


def _limit(value):
    if not _finite(value) or value <= 0:
        raise Problem("Set a positive finite P95 limit in milliseconds.")


def _ms(value):
    if not _finite(value) or value < 0:
        raise Problem("Record finite nonnegative latencies in milliseconds.")
    return value


def validate(row, names):
    _precall(list(row["signals"]))
    options = row.get("variants")
    if (
        not isinstance(options, dict)
        or not 1 <= len(options) <= 4
        or _FIXED in options
        or not all(map(_name, options))
        or names is not None
        and set(names) != options.keys()
    ):
        raise Problem(
            "Supply the same 1–4 named variants on every case. The original is called fixed."
        )
    if "cost" not in row:
        raise Problem("Record the original shortlist cost.")
    _ms(row.get("fastMs"))
    _ms(row.get("elapsedMs"))
    fields = {"reranked", "cost", "candidates", "elapsedMs"}
    for item in options.values():
        if not isinstance(item, dict) or not fields <= item.keys() <= fields | {
            "advantage"
        }:
            raise Problem(
                "Record candidates, cost, reranked answer and elapsedMs for every variant."
            )
        routing._check_candidates(dict(item, fast=row["fast"]))
        routing._cost(item["cost"])
        verification.validate(item.get("advantage"))
        _ms(item["elapsedMs"])
    return tuple(sorted(options))


def unpack(policy):
    if not isinstance(policy, dict) or policy.get("schema") != SCHEMA:
        return policy, None
    if policy.keys() != {"schema", "variant", "route", "maxP95Ms"} or not _name(
        policy["variant"]
    ):
        raise Problem("Choose an exported joint routing policy.")
    _limit(policy["maxP95Ms"])
    route, _ = verification.unpack(policy["route"])
    if not routing._uses_gain(route):
        raise Problem("Joint routing requires a gain policy.")
    _precall(route.get("signals"))
    return policy["route"], policy["variant"]


def select(quick, variant):
    if variant is None or variant == _FIXED:
        return quick
    if not isinstance(quick.variants, Mapping) or not isinstance(
        option := quick.variants.get(variant), routing.Expansion
    ):
        raise Problem("Supply the selected candidate variant and its total cost.")
    return replace(quick, context=option.context, cost=routing._cost(option.cost))


def _rows(rows, name):
    if name == _FIXED:
        return rows
    # A missing score belongs to this alternative, never inherit another score.
    return [
        {
            **r,
            "original": r["candidates"],
            "fixedCost": r["cost"],
            "advantage": None,
            **r["variants"][name],
        }
        for r in rows
    ]


def _p95(times):
    return sorted(times)[len(times) - 1 - len(times) // 20]


def _evaluate(rows, route, floor, verify, reliable):
    stage = routing._stage(
        rows, route, verify=verify, threshold=floor, reliability=reliable
    )
    score = routing._gain_scorer(route) if route else None
    times, recovered, lost = [], [], []
    fixed_costs = []
    fixed_hits = 0
    for row in rows:
        call = (
            score and score(row["signals"], row["cost"], row.get("confidence"))["call"]
        )
        times.append(row["elapsedMs"] if call else row["fastMs"])
        if call:
            fixed_costs.append(row.get("fixedCost", row["cost"]))
        hit = row["expected"] in row["candidates"]
        old = row["expected"] in row.get("original", row["candidates"])
        fixed_hits += old
        if old != hit:
            (recovered if hit else lost).append(row["id"])
    tail = _p95(times)
    stage["joint"] = dict(
        p95Ms=tail,
        replayP95Ms=tail,
        measured=False,
        fixedCost=math.fsum(fixed_costs),
        fixedHits=fixed_hits,
        hits=fixed_hits + len(recovered) - len(lost),
        recovered=recovered,
        lost=lost,
    )
    return stage


def _measure(stage, rows, policy, observations):
    """Match every measured output, price and dispatch to this frozen policy."""
    if not isinstance(observations, dict) or observations.keys() != {
        r["id"] for r in rows
    }:
        raise Problem("Supply one live measurement per case.")
    route, floor = verification.unpack(policy["route"])
    score = routing._gain_scorer(route)
    times = []
    for r in rows:
        live = observations[r["id"]]
        call = score(r["signals"], r["cost"], r.get("confidence"))["call"]
        accept = (
            floor is None
            or verification.decision(
                r["fast"], r["reranked"], r.get("advantage"), floor
            )
            == "accepted"
        )
        if (
            not isinstance(live, dict)
            or live.keys() != {"variant", "response", "called", "cost", "elapsedMs"}
            or live["variant"] != policy["variant"]
            or live["called"] is not call
            or live["response"] != (r["reranked"] if call and accept else r["fast"])
            or routing._cost(live["cost"]) != (r["cost"] if call else 0)
        ):
            raise Problem("Live measurements do not match the selected route.")
        times.append(_ms(live["elapsedMs"]))
    stage["joint"].update(measured=True, p95Ms=_p95(times))


def run(
    development,
    evidence,
    regression,
    validation,
    on_selected,
    measure,
    limit,
    cap,
    extra_cap,
    loss,
    price,
    verify,
    reliable,
):
    _limit(limit)
    if measure is not None and not callable(measure):
        raise Problem("Supply a live measurement callback.")
    splits = routing._Splits(reliable, False, joint=True)

    # Callbacks may update their own recordings (e.g. append live results).
    # Keep the checked labels, inputs, signals and prices stable for replay.
    def read(records):
        return deepcopy(splits.read(records))

    dev = read(development)
    rates = read(evidence)
    if any("live" in r for r in rates):
        raise Problem("Live measurements belong only on scored splits.")
    known = read(regression()) if regression is not None else ()
    names = (_FIXED, *splits.variants)
    trials = []
    best = winner = None
    patterns = 0

    def fit(rows, controls, checks, floor, *, reference=False):
        def outcomes(records):
            return list(verification.checked(records, floor)) if verify else records

        combined = [*rows, *checks]
        original = routing._cost_sum([r.get("fixedCost", r["cost"]) for r in combined])
        selected = routing._cost_sum([r["cost"] for r in combined])

        def within_cost(mask):
            fixed = original(mask)
            return not routing_recall.exceeds(selected(mask) - fixed, fixed, extra_cap)

        return routing_gain.fit(
            outcomes(rows),
            splits.names,
            cap,
            loss,
            price,
            outcomes(controls),
            outcomes(checks),
            routing._cost_sum([r["cost"] for r in rows]),
            reliability=reliable,
            refine=True,
            max_p95_ms=None if reference else limit,
            within_cost=None if reference else within_cost,
        )

    for name in names:
        rows, controls, checks = (_rows(source, name) for source in (dev, rates, known))
        # Prefer the strongest supported floor. A veto may only move to
        # another predefined fraction of the development floor.
        top = verification.learn(rows) if verify else None
        floors = (
            [None]
            if not verify
            else [top * f for f in (1, 0.9, 0.75, 0.5) if top and top * f > 0]
        )
        eligible = False
        stage = None
        for floor in floors:
            route, frontier, count = fit(rows, controls, checks, floor)
            patterns += count
            if not route:
                continue
            stage = _evaluate(rows, route, floor, verify, reliable)
            if routing._reasons(stage, cap):
                continue
            eligible = True
            rank = (
                -stage["gain"]["observedNet"],
                -stage["correct"],
                stage["joint"]["p95Ms"],
                stage["cost"],
                stage["calls"],
            )
            if best is None or rank < best:
                best = rank
                winner = name, route, floor, stage, frontier
            break
        if stage is None:
            # Display the unconstrained development reference for rejected
            # generators. It can never enter selection or open validation.
            route = (
                fit(rows, controls, (), top, reference=True)[0]
                if top or not verify
                else None
            )
            stage = _evaluate(rows, route, top, verify, reliable)
        trials.append(
            dict(
                name=name,
                eligible=eligible,
                p95Ms=stage["joint"]["p95Ms"],
                **{k: stage[k] for k in ("correct", "cost", "calls")},
            )
        )

    report = dict(
        maxCallPct=cap,
        patterns=patterns,
        validation=None,
        regression=None,
        policy=None,
        decision="keep_baseline",
        reasons=[],
        rules=[],
        frontier=[],
        joint=dict(
            selected=None, maxP95Ms=limit, maxExtraCostPct=extra_cap, trials=trials
        ),
    )
    if winner is None:
        report["development"] = _evaluate(dev, None, None, verify, reliable)
        report["reasons"].append(
            "No route preserved the required answers within the call and P95 limits"
        )
        return report

    name, route, floor, stage, frontier = winner
    inner = (
        dict(schema=verification.SCHEMA, route=route, threshold=floor)
        if verify
        else route
    )
    policy = dict(schema=SCHEMA, route=inner, variant=name, maxP95Ms=limit)
    report["joint"]["selected"] = name
    report.update(
        development=stage,
        frontier=frontier,
        rules=routing._explain(route),
        gain=dict(
            lossWeight=loss,
            costWeight=price,
            threshold=route["threshold"],
            evidenceCases=len(rates),
            source="evidence",
        ),
    )
    if reliable:
        report["reliability"] = routing_gain.reliability_summary(route)
    if verify:
        report["verification"] = dict(threshold=floor)

    recorded = any("live" in r for r in dev)

    def check(split, records):
        rows = _rows(records, name)
        stage = report[split] = _evaluate(rows, route, floor, verify, reliable)
        if any(("live" in r) != recorded for r in rows) or (
            recorded and measure is not None
        ):
            raise Problem(
                "Supply live measurements across every scored split or use replay only."
            )
        if measure is not None:
            _measure(stage, rows, policy, measure(split, deepcopy(policy)))
        elif recorded:
            _measure(stage, rows, policy, {r["id"]: r.get("live") for r in rows})
        report["reasons"].extend(
            routing._reasons(stage, cap, gain=split != "regression")
        )
        if max(stage["joint"]["p95Ms"], stage["joint"]["replayP95Ms"]) > limit:
            report["reasons"].append(f"P95 limit exceeded on {split}")
        fixed = stage["joint"]["fixedCost"]
        if routing_recall.exceeds(stage["cost"] - fixed, fixed, extra_cap):
            report["reasons"].append(f"Extra candidate cost limit exceeded on {split}")

    check("development", dev)
    if known:
        check("regression", known)
    if report["reasons"]:
        return dict(report, decision="blocked")
    if on_selected is not None:
        on_selected(deepcopy(policy))
    if validation is None:
        return dict(report, decision="needs_validation")
    check("validation", read(validation()))
    if report["reasons"]:
        return dict(report, decision="blocked")
    return dict(report, policy=policy, decision="review")
