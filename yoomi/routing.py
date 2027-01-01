"""Learn a small reranking gate from paired development predictions.

Only signals available before the expensive call enter the deployed gate. Labels,
IDs, reference answers and expensive predictions stay on the evaluation side.
"""

import json
import math
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from itertools import combinations
from threading import Lock

from bluefold.engine import Problem

from . import routing_gain, routing_joint, routing_recall
from . import routing_verification as verification
from .improvement import _finite
from .routing_recall import Expansion as Expansion
from .routing_verification import Reranked as Reranked

_SCHEMA = "yoomi-rerank-gate-v1"
_FIELDS = {"id", "input", "fast", "reranked", "expected", "signals"}
_RESERVED = _FIELDS | {"cost", "required", "validation", "advantage"}


def _text(s):
    return isinstance(s, str) and s.strip() and len(s) <= 4096


def _names(signals):
    if (
        not isinstance(signals, Mapping)
        or not 1 <= len(signals) <= 12
        or not all(
            isinstance(k, str)
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", k)
            and k.casefold() not in _RESERVED
            and _finite(v)
            for k, v in signals.items()
        )
    ):
        raise Problem(
            "Use 1–12 named, finite numeric signals available before reranking."
        )
    return tuple(sorted(signals))


def _cost(value):
    if not _finite(value) or not 0 <= value <= 1e12:
        raise Problem("Use a finite rerank cost from 0 to 1 trillion.")
    return value


def _check_candidates(row):
    labels = row.get("candidates")
    if (
        not isinstance(labels, list)
        or not 1 <= len(labels) <= 256
        or not all(_text(label) for label in labels)
        or len(set(labels)) != len(labels)
        or row["fast"] not in labels
        or row["reranked"] not in labels
    ):
        raise Problem(
            "Provide 1–256 distinct candidate labels including both predictions "
            "on every case in the split."
        )


def _check_expansion(row):
    wide = row.get("expanded")
    if (
        not isinstance(wide, dict)
        or not {"cost", "candidates", "reranked"}
        <= wide.keys()
        <= {"cost", "candidates", "reranked", "advantage"}
        or not _text(wide["reranked"])
        or "cost" not in row
        or _cost(wide["cost"]) < row["cost"]
    ):
        raise Problem(
            "Supply expanded candidates, reranked label and total cost on every case."
        )
    _check_candidates(dict(wide, fast=row["fast"]))
    verification.validate(wide.get("advantage"))
    if not set(row["candidates"]) < set(wide["candidates"]):
        raise Problem(
            "The expanded shortlist must keep all candidates and add at least one."
        )


class _Splits:
    def __init__(self, reliability, recall, *, joint=False):
        self.reliability = reliability
        self.recall = recall
        self.joint = joint
        self.variants = None
        self.names = None
        self.ids, self.inputs = set(), set()

    def read(self, rows):
        if (
            not isinstance(rows, (tuple, list))
            or not rows
            or len(self.ids) + len(rows) > 5000
        ):
            raise Problem(
                "Provide nonempty routing splits with at most 5,000 cases in total."
            )
        diagnose = (
            self.recall
            or self.joint
            or any(isinstance(r, dict) and "candidates" in r for r in rows)
        )
        allowed = _FIELDS | {
            "cost",
            "required",
            "advantage",
            "confidence",
            "candidates",
        }
        if self.recall:
            allowed.add("expanded")
        if self.joint:
            allowed.update(("variants", "fastMs", "elapsedMs", "live"))
        for row in rows:
            if (
                not isinstance(row, dict)
                or not _FIELDS <= row.keys() <= allowed
                or not all(
                    _text(row[k]) for k in ("id", "fast", "reranked", "expected")
                )
                or row["id"].strip() != row["id"]
                or row["input"] is None
                or type(row.get("required", False)) is not bool
            ):
                raise Problem(
                    "Provide an ID, input, expected label, fast and reranked labels, and signals per case."
                )
            names = _names(row["signals"])
            _cost(row.get("cost", 1))
            verification.validate(row.get("advantage"))
            if self.reliability or self.recall or "confidence" in row:
                routing_gain.validate_confidence(row.get("confidence"))
            if diagnose:
                _check_candidates(row)
            if self.recall:
                _check_expansion(row)
            if self.joint:
                self.variants = routing_joint.validate(row, self.variants)
            if self.names is not None and names != self.names:
                raise Problem("Use the same signal names on every case and split.")
            self.names = names
            try:
                key = json.dumps(row["input"], sort_keys=True, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as exc:
                raise Problem("Use JSON-compatible inputs.") from exc
            if key in self.inputs or row["id"] in self.ids:
                raise Problem(
                    "Keep IDs and inputs distinct within and across routing splits."
                )
            self.inputs.add(key)
            self.ids.add(row["id"])
        return rows


@dataclass(frozen=True)
class Fast:
    """A prediction, cheap numeric evidence and optional context for a later call."""

    response: str
    signals: Mapping[str, int | float]
    context: object = None
    cost: int | float = 1
    confidence: int | float | None = None
    expansion: Expansion | None = None
    variants: Mapping[str, Expansion] | None = None


def _plan(score, quick, cutoff):
    cost = _cost(quick.cost)
    decision = score(quick.signals, cost, quick.confidence)
    if cutoff is not None:
        expand = routing_recall.widen(decision["call"], quick.confidence, cutoff)
        if expand:
            if (
                not isinstance(quick.expansion, Expansion)
                or _cost(quick.expansion.cost) < cost
            ):
                raise Problem("Supply the total cost of the expanded shortlist.")
            cost = quick.expansion.cost
        decision.update(expand=expand, cost=cost if decision["call"] else 0)
    return decision


def _gate(policy):
    if (
        not isinstance(policy, dict)
        or policy.keys() != {"schema", "signals", "match", "tests"}
        or policy["schema"] != _SCHEMA
        or policy["match"] not in ("all", "any")
        or not isinstance(policy["signals"], list)
        or not all(isinstance(k, str) for k in policy["signals"])
        or not isinstance(policy["tests"], list)
        or len(policy["tests"]) > 2
    ):
        raise Problem("Choose an exported Yoomi rerank policy.")
    names = _names(dict.fromkeys(policy["signals"], 0))
    if list(names) != policy["signals"]:
        raise Problem("Use the original sorted signal names.")
    tests = []
    for term in policy["tests"]:
        if (
            not isinstance(term, dict)
            or term.keys() != {"signal", "op", "threshold"}
            or term["signal"] not in names
            or any(term["signal"] == name for name, _, _ in tests)
            or term["op"] not in ("<=", ">")
            or not _finite(term["threshold"])
        ):
            raise Problem("Invalid routing threshold.")
        tests.append((term["signal"], term["op"], term["threshold"]))
    combine = all if policy["match"] == "all" else any

    def decide(signals):
        if _names(signals) != names:
            raise Problem("Prediction signals do not match the learned policy.")
        return combine(
            (signals[k] <= t if op == "<=" else signals[k] > t) for k, op, t in tests
        )

    return decide


def _gain_scorer(policy):
    if (
        not isinstance(policy, dict)
        or not isinstance(policy.get("signals"), list)
        or not all(isinstance(k, str) for k in policy["signals"])
    ):
        raise Problem("Choose an exported Yoomi gain policy.")
    names = _names(dict.fromkeys(policy["signals"], 0))
    if list(names) != policy["signals"]:
        raise Problem("Use the original sorted signal names.")
    score = routing_gain.scorer(policy, names)

    def predict(signals, cost, confidence):
        if _names(signals) != names:
            raise Problem("Prediction signals do not match the learned policy.")
        return score(signals, cost, confidence)

    return predict


def estimate(policy, quick):
    """Estimate benefit, risk and the decision without calling either model."""
    if not isinstance(quick, Fast) or not _text(quick.response):
        raise Problem("Supply a fast prediction with a text label.")
    policy, variant = routing_joint.unpack(policy)
    quick = routing_joint.select(quick, variant)
    policy, cutoff = routing_recall.unpack(policy)
    route, _ = verification.unpack(policy)
    plan = _plan(_gain_scorer(route), quick, cutoff)
    if variant is not None:
        plan.update(variant=variant, cost=quick.cost if plan["call"] else 0)
    return plan


def _uses_gain(policy):
    return isinstance(policy, dict) and policy.get("schema") in (
        routing_gain.SCHEMA,
        routing_gain.RELIABLE_SCHEMA,
    )


def bind(policy, fast, rerank, *, max_calls=None, max_cost=None):
    """Compose trusted callbacks. Optional absolute budgets last for this binding.

    Reserve each call before dispatch. A failed dispatch may have incurred cost,
    so it still consumes the reservation. Bypasses never evaluate the reranker.
    """
    policy, variant = routing_joint.unpack(policy)
    policy, cutoff = routing_recall.unpack(policy)
    policy, threshold = verification.unpack(policy)
    gain = _gain_scorer(policy) if _uses_gain(policy) else None
    decide = None if gain else _gate(policy)
    if not callable(fast) or not callable(rerank):
        raise Problem("Supply a fast predictor and a reranker.")
    if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
        raise Problem("Choose a nonnegative whole number of rerank calls.")
    if max_cost is not None and (not _finite(max_cost) or max_cost < 0):
        raise Problem("Choose a finite nonnegative cost budget.")
    remaining = Fraction(str(max_cost)) if max_cost is not None else None
    lock = Lock()

    def reserve(cost):
        nonlocal remaining, max_calls
        with lock:
            if max_calls == 0:
                return False
            if remaining is not None:
                price = Fraction(str(cost))
                if price > remaining:
                    return False
                remaining -= price
            if max_calls is not None:
                max_calls -= 1
            return True

    def predict(value):
        result = fast(value)
        if not isinstance(result, Fast) or not _text(result.response):
            raise Problem(
                "Return a Fast prediction with a text label and numeric signals."
            )
        result = routing_joint.select(result, variant)
        if gain:
            plan = _plan(gain, result, cutoff)
            call = plan["call"]
            if plan.get("expand"):
                result = replace(
                    result, context=result.expansion.context, cost=plan["cost"]
                )
        else:
            call = decide(result.signals)
        cost = _cost(result.cost)
        if call and not reserve(cost):
            return dict(response=result.response, called=False, cost=0, limited=True)
        if not call:
            return dict(response=result.response, called=False, cost=0)
        extra = {"expanded": plan["expand"]} if cutoff is not None else {}
        answer = rerank(value, result)
        proposal = answer if isinstance(answer, Reranked) else Reranked(answer)
        if not _text(proposal.response):
            raise Problem("Return a text label from the reranker.")
        verification.validate(proposal.advantage)
        if threshold is None:
            return dict(response=proposal.response, called=True, cost=cost, **extra)
        state = verification.decision(
            result.response, proposal.response, proposal.advantage, threshold
        )
        return dict(
            response=proposal.response if state == "accepted" else result.response,
            called=True,
            cost=cost,
            verification=state,
            **extra,
        )

    return predict


def _mask(flags):
    return sum(1 << i for i, flag in enumerate(flags) if flag)


def _cuts(rows, names):
    # Use observed numeric boundaries only. Bound the search even for unique
    # floating-point scores, and never split identical feature values.
    for k in names:
        values = [r["signals"][k] for r in rows]
        distinct = sorted(set(values))
        boundaries = (
            range(len(distinct) - 1)
            if len(distinct) <= 9
            else [i * len(distinct) // 9 - 1 for i in range(1, 9)]
        )
        for i in boundaries:
            a, b = distinct[i : i + 2]
            middle = a / 2 + b / 2
            threshold = middle if a <= middle < b else a
            low = _mask(v <= threshold for v in values)
            for op, mask in (("<=", low), (">", (1 << len(rows)) - 1 - low)):
                yield mask, dict(signal=k, op=op, threshold=threshold)


def _options(rows, names):
    full = (1 << len(rows)) - 1
    yield 0, "any", []
    yield full, "all", []
    cuts = list(_cuts(rows, names))
    for mask, test in cuts:
        yield mask, "all", [test]
    for (a, t), (b, u) in combinations(cuts, 2):
        if t["signal"] == u["signal"]:
            continue
        yield a & b, "all", [t, u]
        yield a | b, "any", [t, u]


def _explain(policy):
    if _uses_gain(policy):
        signals = ", ".join(test["signal"] for test in policy["tests"])
        return [
            f"Estimate fix and loss rates using {signals}."
            if signals
            else "Estimate overall fix and loss rates.",
            f"Rerank when net gain exceeds {policy['threshold']}.",
            "Otherwise keep the fast prediction.",
        ]
    terms = [
        f"{test['signal']} {test['op']} {test['threshold']}" for test in policy["tests"]
    ]
    if not terms:
        return [
            "Always rerank."
            if policy["match"] == "all"
            else "Always use the fast prediction."
        ]
    join = " and " if policy["match"] == "all" else " or "
    return [
        "Rerank when " + join.join(terms) + ".",
        "Otherwise keep the fast prediction.",
    ]


def _cost_sum(costs):
    # Convert the exact binary values to a common scale and round only once,
    # as in math.fsum. Grouping rounded prices can break a tie by one ulp.
    ratios = [c.as_integer_ratio() for c in costs]
    unit = max(d for _, d in ratios)
    values = [n * (unit // d) for n, d in ratios]
    if len(set(values)) <= 16:
        groups = {}
        for i, value in enumerate(values):
            groups[value] = groups.get(value, 0) | (1 << i)
        return lambda mask: (
            sum(v * (mask & g).bit_count() for v, g in groups.items()) / unit
        )

    # Bound work on recordings with a different price for every request.
    tables = []
    for i in range(0, len(values), 8):
        table = [0]
        for price in values[i : i + 8]:
            table.extend([item + price for item in table])
        tables.append(table)

    def total(mask):
        parts = mask.to_bytes(len(tables), "little")
        return sum(table[b] for table, b in zip(tables, parts, strict=True)) / unit

    return total


def _protections(rows, cap):
    """Use existing checks only to veto rules. Never learn cut points from them."""
    fast = _mask(r["fast"] == r["expected"] for r in rows)
    slow = _mask(r["reranked"] == r["expected"] for r in rows)
    protected = fast | _mask(r.get("required") for r in rows)
    full = (1 << len(rows)) - 1

    @cache
    def matches(name, op, threshold):
        low = _mask(r["signals"][name] <= threshold for r in rows)
        return low if op == "<=" else full ^ low

    def allows(mode, tests):
        calls = full if mode == "all" else 0
        for t in tests:
            arm = matches(t["signal"], t["op"], t["threshold"])
            calls = calls & arm if mode == "all" else calls | arm
        correct = (fast & ~calls) | (slow & calls)
        return not (protected & ~correct) and 100 * calls.bit_count() <= cap * len(rows)

    return allows


def _fit(rows, names, cap, allows=None):
    fast = _mask(r["fast"] == r["expected"] for r in rows)
    slow = _mask(r["reranked"] == r["expected"] for r in rows)
    required = _mask(r.get("required") for r in rows)
    costs = [r.get("cost", 1) for r in rows]
    total = _cost_sum(costs)
    # Score each distinct routing pattern once. The simplest matching policy
    # is encountered first. Never index a policy by case IDs or class names.
    seen = set()
    best = {}
    for mask, mode, tests in _options(rows, names):
        if mask in seen:
            continue
        calls = mask.bit_count()
        correct_mask = (fast & ~mask) | (slow & mask)
        if (fast | required) & ~correct_mask:
            seen.add(mask)
            continue
        # Equivalent decisions on development may differ on past regressions.
        if allows and not allows(mode, tests):
            continue
        seen.add(mask)
        correct = correct_mask.bit_count()
        if calls in best and best[calls][0] > correct:
            continue
        cost = total(mask)
        policy = dict(schema=_SCHEMA, signals=list(names), match=mode, tests=tests)
        if calls not in best or (-correct, cost, len(tests)) < (
            -best[calls][0],
            best[calls][1],
            len(best[calls][2]["tests"]),
        ):
            best[calls] = (correct, cost, policy)
    frontier = []
    selected = None
    key = None
    for calls, (correct, cost, policy) in sorted(best.items()):
        if not any(p["correct"] >= correct and p["cost"] <= cost for p in frontier):
            frontier.append(dict(calls=calls, correct=correct, cost=cost))
        rank = (-correct, cost, calls, len(policy["tests"]))
        if 100 * calls <= cap * len(rows) and (key is None or rank < key):
            selected, key = policy, rank
    return selected, frontier, len(seen)


def _failure(row, called):
    """Explain a final error using the paired control, after all decisions."""
    if row["expected"] not in row["candidates"]:
        return "absent"
    if row["reranked"] != row["expected"]:
        return "ranking"
    return "rejected" if called else "skipped"


def _stage(
    rows, policy, *, verify=False, threshold=None, reliability=False, cutoff=None
):
    diagnosis = (
        dict(absent=[], ranking=[], skipped=[], rejected=[])
        if "candidates" in rows[0]
        else None
    )
    if reliability:
        confidence = dict(adjusted=[], extraCalls=[], fixed=[], regressed=[])
    audit = verification.summary() if verify else None
    gain = _gain_scorer(policy) if _uses_gain(policy) else None
    gate = _gate(policy) if policy and not gain else lambda _: False
    predictions = []
    skipped = avoided = 0
    calls, fixed, regressed, missed = [], [], [], []
    before = after = full = 0
    for row in rows:
        fast = row["fast"] == row["expected"]
        slow = row["reranked"] == row["expected"]
        full += slow
        extra = False
        if gain:
            score = gain(row["signals"], row.get("cost", 1), row.get("confidence"))
            use = score["call"]
            if reliability and score["adjusted"]:
                confidence["adjusted"].append(row["id"])
                extra = use and score["baseNet"] <= policy["threshold"]
                if extra:
                    confidence["extraCalls"].append(row["id"])
            if use:
                predictions.append(score)
            else:
                skipped += slow and not fast
                avoided += fast and not slow
        else:
            use = gate(row["signals"])
        if use:
            if routing_recall.widen(use, row.get("confidence"), cutoff):
                row = routing_recall.expanded(row)
                slow = row["reranked"] == row["expected"]
            calls.append(row.get("cost", 1))
        if verify:
            passed = verification.record(audit, row, use, threshold) == row["expected"]
        else:
            passed = slow if use else fast
        if extra and passed != fast:
            confidence["fixed" if passed else "regressed"].append(row["id"])
        before += fast
        after += passed
        if passed and not fast:
            fixed.append(row["id"])
        if fast and not passed:
            regressed.append(row["id"])
        if not passed and row.get("required"):
            missed.append(row["id"])
        if not passed and diagnosis is not None:
            diagnosis[_failure(row, use)].append(row["id"])
    stage = dict(
        total=len(rows),
        fastCorrect=before,
        rerankCorrect=full,
        correct=after,
        calls=len(calls),
        cost=math.fsum(calls),
        fullCost=math.fsum(r.get("cost", 1) for r in rows),
        fixed=fixed,
        regressed=regressed,
        requiredFailed=missed,
    )
    if gain:
        stage["gain"] = dict(
            expectedFixes=math.fsum(p["fix"] for p in predictions),
            expectedLosses=math.fsum(p["loss"] for p in predictions),
            net=math.fsum(p["net"] for p in predictions),
            observedNet=len(fixed)
            - policy["lossWeight"] * len(regressed)
            - policy["costWeight"] * stage["cost"],
            skippedFixes=skipped,
            avoidedLosses=avoided,
        )
    if verify:
        stage["verification"] = audit
    if reliability:
        stage["reliability"] = confidence
    if diagnosis is not None:
        stage["diagnosis"] = diagnosis
    if cutoff is not None:
        stage["recall"] = routing_recall.summarize(
            rows, gain, threshold, cutoff, policy["lossWeight"], policy["costWeight"]
        )
    return stage


def _reasons(stage, cap, *, gain=True):
    reasons = []
    if stage["regressed"]:
        reasons.append("Lost passing cases")
    if stage["requiredFailed"]:
        reasons.append("Required cases failed")
    if 100 * stage["calls"] > cap * stage["total"]:
        reasons.append("Rerank call limit exceeded")
    if gain and stage["correct"] <= stage["fastCorrect"]:
        reasons.append("No strict accuracy gain over the fast predictor")
    elif gain and "gain" in stage and stage["gain"]["observedNet"] <= 0:
        reasons.append("No positive gain after losses and cost")
    return reasons


def run(
    development,
    *,
    max_call_pct=50,
    regression=None,
    validation=None,
    on_selected=None,
    strategy="rules",
    loss_weight=2,
    cost_weight=0,
    evidence=None,
    verify=False,
    reliability=False,
    recall=False,
    max_extra_cost_pct=25,
    max_p95_ms=None,
    measure=None,
):
    """Fit once, optionally check known regressions, then open fresh validation once.

    Loaders return paired recordings. Known checks may veto policies, but only
    development determines thresholds and ranking. on_selected receives a copy
    of the final policy before fresh validation opens.
    """
    if type(max_call_pct) is not int or not 0 <= max_call_pct <= 100:
        raise Problem("Set a whole rerank call percentage from 0 to 100.")
    if any(
        fn is not None and not callable(fn)
        for fn in (regression, validation, on_selected)
    ):
        raise Problem("Use callable loaders and a selection callback.")
    if type(verify) is not bool:
        raise Problem("Choose whether to verify reranked answers.")
    routing_gain.weights(loss_weight, cost_weight)
    if type(max_extra_cost_pct) is not int or not 0 <= max_extra_cost_pct <= 100:
        raise Problem("Set a whole extra cost percentage from 0 to 100.")
    if strategy == "joint":
        if recall is not False or type(reliability) is not bool or evidence is None:
            raise Problem("Use separate evidence and named variants for joint routing.")
        return routing_joint.run(
            development,
            evidence,
            regression,
            validation,
            on_selected,
            measure,
            max_p95_ms,
            max_call_pct,
            max_extra_cost_pct,
            loss_weight,
            cost_weight,
            verify,
            reliability,
        )
    if max_p95_ms is not None or measure is not None:
        raise Problem("Use joint routing to enforce a P95 limit.")
    if strategy not in ("rules", "gain"):
        raise Problem("Choose rules, gain or joint routing for reranking.")
    if strategy != "gain" and evidence is not None:
        raise Problem("Use separate evidence only for gain estimation.")
    if type(reliability) is not bool:
        raise Problem("Choose whether to check confidence reliability.")
    if reliability and (strategy != "gain" or evidence is None):
        raise Problem(
            "Use gain estimation with separate evidence for confidence reliability."
        )
    if type(recall) is not bool or recall and (strategy != "gain" or evidence is None):
        raise Problem("Dynamic recall requires gain estimation and separate evidence.")
    splits = _Splits(reliability, recall)
    rows = splits.read(development)
    rates = splits.read(evidence) if evidence is not None else ()

    threshold = verification.learn(rows) if verify else None

    def evaluate(records, policy, cutoff=None):
        return _stage(
            records,
            policy,
            verify=verify,
            threshold=threshold,
            reliability=reliability,
            cutoff=cutoff,
        )

    def outcomes(records):
        return list(verification.checked(records, threshold)) if verify else records

    fit_rows = outcomes(rows)
    fit_rates = outcomes(rates)

    def select(known=()):
        known = outcomes(known)
        if strategy == "gain":
            return routing_gain.fit(
                fit_rows,
                splits.names,
                max_call_pct,
                loss_weight,
                cost_weight,
                fit_rates,
                known,
                _cost_sum([r.get("cost", 1) for r in rows]),
                reliability=reliability,
                refine=recall,
            )
        allows = _protections(known, max_call_pct) if known else None
        return _fit(fit_rows, splits.names, max_call_pct, allows)

    choice, frontier, count = select()
    stage = evaluate(rows, choice)
    reasons = _reasons(stage, max_call_pct)
    if choice is None:
        reasons.insert(
            0, "No policy preserves all protected cases within the call budget"
        )
    report = dict(
        maxCallPct=max_call_pct,
        development=stage,
        frontier=frontier,
        patterns=count,
        validation=None,
        regression=None,
        rules=_explain(choice) if choice else [],
        decision="keep_baseline",
        reasons=reasons,
        policy=None,
    )
    if strategy == "gain":
        report["gain"] = dict(
            lossWeight=loss_weight,
            costWeight=cost_weight,
            threshold=choice["threshold"] if choice else None,
            evidenceCases=len(rates) or len(rows),
            source="evidence" if rates else "development",
        )
    if reliability:
        report["reliability"] = routing_gain.reliability_summary(choice)
    if verify:
        report["verification"] = dict(threshold=threshold)
        if threshold is None:
            reasons.insert(0, "No development fix has positive reranking evidence")
    if reasons:
        return report
    known = ()
    if regression is not None:
        known = splits.read(regression())
        checked = evaluate(known, choice)
        report["regression"] = checked
        reasons = _reasons(checked, max_call_pct, gain=False)
        if reasons:
            alternative, safe, _ = select(known)
            if alternative is None or _reasons(
                evaluate(rows, alternative), max_call_pct
            ):
                return dict(report, decision="blocked", reasons=reasons)
            report["vetoed"] = dict(
                rules=report["rules"],
                reasons=reasons,
                development=stage,
                regression=checked,
            )
            choice = alternative
            if reliability:
                report["vetoed"]["reliability"] = report["reliability"]
                report["reliability"] = routing_gain.reliability_summary(choice)
            if strategy == "gain":
                report["gain"]["threshold"] = choice["threshold"]
            report.update(
                development=evaluate(rows, choice),
                regression=evaluate(known, choice),
                rules=_explain(choice),
                frontier=safe,
            )
    export = (
        dict(schema=verification.SCHEMA, route=choice, threshold=threshold)
        if verify
        else choice
    )
    cutoff = None
    if recall:
        report["recall"] = routing_recall.learn(
            rows,
            rates,
            known,
            _gain_scorer(choice),
            threshold,
            loss_weight,
            cost_weight,
            max_extra_cost_pct,
        )
        cutoff = report["recall"]["cutoff"]
        if cutoff is None:
            return dict(
                report,
                reasons=[
                    "No beneficial expansion preserved protected answers within budget"
                ],
            )
        report["development"] = evaluate(rows, choice, cutoff)
        if known:
            report["regression"] = evaluate(known, choice, cutoff)
        reasons = _reasons(report["development"], max_call_pct)
        if reasons:
            return dict(report, reasons=reasons)
        export = dict(schema=routing_recall.SCHEMA, route=export, cutoff=cutoff)
    if on_selected is not None:
        on_selected(deepcopy(export))
    if validation is None:
        return dict(report, decision="needs_validation")
    report["validation"] = evaluate(splits.read(validation()), choice, cutoff)
    reasons = _reasons(report["validation"], max_call_pct)
    if recall:
        delta = report["validation"]["recall"]
        if delta["regressed"]:
            reasons.append("Lost correct fixed-shortlist answers")
        if routing_recall.exceeds(
            delta["extraCost"], delta["fixedCost"], max_extra_cost_pct
        ):
            reasons.append("Extra candidate cost limit exceeded")
        if delta["net"] <= 0:
            reasons.append("No positive gain over fixed shortlists after extra cost")
    if reasons:
        return dict(report, decision="blocked", reasons=reasons)
    return dict(report, policy=export, decision="review")
