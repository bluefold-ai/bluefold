"""Bounded, local experiments for agents that return a short text label.

No agent code runs in the desktop service. Selection replays a data-only
postprocessor on the original responses. Keep independent and live checks separate.
"""

import re
from collections import Counter, defaultdict

from yoomi.improvement import Goal, Measurement, Search

from . import agent_metrics, diagnostic_signals, traces
from .engine import Problem

WORD = re.compile(r"[^\W\d_]{3,32}", re.UNICODE)
LABEL = re.compile(r"[\w.+/-]{1,64}")
MAX_RULES = 32


def features(prompt, kind):
    words = WORD.findall(prompt.casefold())
    if kind == "pair":
        return {a + " " + b for a, b in zip(words, words[1:], strict=False)}
    if kind == "stem":
        return {w[:5] for w in words if len(w) >= 5}
    return set(words)


def compiler(policy):
    """Validate once. An empty policy preserves all answers."""
    if (
        not isinstance(policy, dict)
        or policy.get("schema") != 1
        or not isinstance(policy.get("rules"), list)
        or len(policy["rules"]) > MAX_RULES
    ):
        raise Problem("Expected a version 1 label policy.")
    by_source = defaultdict(list)
    for rule in policy["rules"]:
        if (
            not isinstance(rule, dict)
            or rule.get("kind") not in ("word", "pair", "stem")
            or not all(
                isinstance(rule.get(k), str) and LABEL.fullmatch(rule[k])
                for k in ("source", "target")
            )
        ):
            raise Problem("Invalid label rule.")
        term = rule.get("term")
        if (
            not isinstance(term, str)
            or len(term) > 65
            or term not in features(term, rule["kind"])
        ):
            raise Problem("Invalid label evidence.")
        by_source[rule["source"]].append((rule["kind"], term, rule["target"]))

    def predict(prompt, response):
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise Problem("Expected text input and response.")
        matches = set()
        cache = {}
        for kind, term, target in by_source.get(response.strip(), ()):
            if kind not in cache:
                cache[kind] = features(prompt, kind)
            if term in cache[kind]:
                matches.add(target)
        return next(iter(matches)) if len(matches) == 1 else response

    return predict


def key(prompt):
    return "".join(c for c in prompt.casefold() if c.isalnum())


def diagnose(rows):
    """Classify observations first. Insufficient evidence is not a verified cause."""
    groups = {}
    support = Counter(
        t["expected"]
        for t in rows.values()
        if agent_metrics.checked_outcome(t) == "pass"
    )
    for name, t in rows.items():
        if agent_metrics.checked_outcome(t) == "pass":
            continue
        finding = diagnostic_signals.classify(t)
        source, target = t["actual"], t["expected"]
        code = finding["code"]
        if (
            t.get("answerOnly")
            and code == "answer_mismatch"
            and LABEL.fullmatch(source or "")
            and LABEL.fullmatch(target or "")
        ):
            code = "label_confusion" if support[target] >= 2 else "sparse_label"
        pair = (
            (source, target)
            if code in ("label_confusion", "sparse_label")
            else (None, None)
        )
        group = groups.setdefault(
            (code, *pair),
            dict(
                code=code,
                source=pair[0],
                target=pair[1],
                cases=[],
                title=finding["title"],
                nextCheck=finding["nextCheck"],
                signals=finding["signals"],
            ),
        )
        if code in ("label_confusion", "sparse_label"):
            group.update(
                title="Conflicting labels"
                if code == "label_confusion"
                else "Too few passing examples",
                support=support[target],
                controls=support[source],
                nextCheck="Test features shared by correct answers against passing controls."
                if code == "label_confusion"
                else "Collect more distinct passing examples for the expected label.",
            )
        group["cases"].append(name)
    return sorted(groups.values(), key=lambda g: -len(g["cases"]))


def guard(db, rows):
    if not rows:
        raise Problem("Choose a version with labelled regression cases.")
    if len(rows) > 5000 or sum(len(t["prompt"]) for t in rows.values()) > 2_000_000:
        raise Problem("Use at most 5,000 requests and 2 million input characters.")
    if any(t.get("workflowId") for t in rows.values()):
        raise Problem("Use workflow checks for recorded tool executions.")
    from .regression_memory import _check_run

    _check_run(db, rows)
    for t in rows.values():
        if (
            not t.get("answerOnly")
            or t.get("verdict") is not None
            or t.get("capped")
            or t.get("checkMissing")
            or t.get("check")
            or t.get("state")
            or not LABEL.fullmatch(t["actual"] or "")
            or not LABEL.fullmatch(t["expected"] or "")
        ):
            raise Problem(
                "Use complete answer-only results with one short label per request and no external checks."
            )
    keys = {key(t["prompt"]) for t in rows.values()}
    if len(keys) != len(rows) or "" in keys:
        raise Problem(
            "Use distinct nonempty inputs. Resolve duplicate requests before improving."
        )
    return keys


def proposals(rows, groups, kind):
    counts = defaultdict(Counter)
    for t in rows.values():
        if t["actual"] == t["expected"]:
            counts[t["expected"]].update(features(t["prompt"], kind))
    for group in groups:
        if group["code"] != "label_confusion":
            continue
        source, target = group["source"], group["target"]
        cues = Counter(
            term for n in group["cases"] for term in features(rows[n]["prompt"], kind)
        )
        for term in sorted(
            cues, key=lambda w: (-cues[w], -counts[target][w], -len(w), w)
        ):
            support = counts[target][term]
            if support >= 2 and support > counts[source][term]:
                yield dict(
                    source=source, target=target, kind=kind, term=term, support=support
                )


def score(rows, policy):
    predict = compiler(policy)
    fixed, regressed, failed = [], [], []
    for name, t in rows.items():
        ok = predict(t["prompt"], t["actual"]).strip() == t["expected"]
        was = t["actual"] == t["expected"]
        if not ok:
            failed.append(name)
        if ok != was:
            (fixed if ok else regressed).append(name)
    return dict(
        total=len(rows),
        correct=len(rows) - len(failed),
        fixed=fixed,
        regressed=regressed,
        failed=failed,
    )


def optimize(
    project,
    baseline,
    *,
    goal=100,
    trials=8,
    validation=None,
    stamp=None,
    prepare_only=False,
):
    if (
        type(goal) not in (int, float)
        or not 0 < goal <= 100
        or type(trials) is not int
        or not 1 <= trials <= MAX_RULES
    ):
        raise Problem(
            "Set a target above zero through 100 percent and a budget of 1–32 trials."
        )
    with traces.store(project) as db:
        rows = traces.regression(db, baseline)
        if stamp is not None and stamp != traces.suite_stamp(rows):
            raise Problem("Baseline changed. Reopen failure analysis before improving.")
        if len(rows) > 5000:
            raise Problem("Use at most 5,000 requests.")
        groups = diagnose(rows)
        try:
            keys = guard(db, rows)
        except Problem as exc:
            if not rows:
                raise
            return dict(
                baseline=baseline,
                diagnosis=groups,
                decision="unsupported",
                reason=str(exc),
            )
        policy = dict(schema=1, rules=[])
        if prepare_only:
            return dict(
                baseline=baseline,
                stamp=traces.suite_stamp(rows),
                diagnosis=groups,
                decision="prepared",
                policy=policy,
            )

        def measurement(result):
            failed = set(result["failed"])
            return Measurement({name: name not in failed for name in rows})

        start = current = score(rows, policy)
        search = Search(measurement(start), goal=Goal(target=goal), budget=trials)
        history = []

        # Progressively try context, shared words, then morphological variants.
        for kind in ("pair", "word", "stem"):
            if search.stop:
                break
            for rule in proposals(rows, groups, kind):
                if not any(
                    rows[n]["actual"] == rule["source"]
                    and rows[n]["expected"] == rule["target"]
                    and rule["term"] in features(rows[n]["prompt"], kind)
                    for n in current["failed"]
                ):
                    continue
                candidate = dict(schema=1, rules=[*policy["rules"], rule])
                result = score(rows, candidate)
                trial = search.consider(f"{kind}-{len(history)}", measurement(result))
                history.append(
                    dict(
                        rule=rule,
                        correct=result["correct"],
                        lost=trial["lost"],
                        accepted=trial["accepted"],
                    )
                )
                if trial["accepted"]:
                    policy, current = candidate, result
                if search.stop:
                    break
        stop = search.finish()["stop"]
        if stop == "exhausted":
            stop = "no_evidence"
        # No validation input, label, or grade is available to proposal generation.
        check = None
        if validation is not None:
            holdout = traces.regression(db, validation)
            if keys & guard(db, holdout) or rows.keys() & holdout.keys():
                raise Problem(
                    "Keep validation IDs and inputs separate from development."
                )
            check = score(holdout, policy)
    decision = "keep_baseline"
    if history and current["fixed"]:
        decision = "validate" if check is None else "blocked"
        if (
            check
            and stop == "goal"
            and not check["regressed"]
            and 100 * check["correct"] / check["total"] >= goal
        ):
            decision = "live_check"
    return dict(
        baseline=baseline,
        stamp=traces.suite_stamp(rows),
        goal=goal,
        budget=trials,
        stop=stop,
        diagnosis=groups,
        before=start["correct"],
        development=current,
        policy=policy,
        history=history,
        validation=check,
        decision=decision,
    )
