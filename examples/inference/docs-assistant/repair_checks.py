"""Measure a frozen CLI route and run both Yoomi checks without replanning."""

import hashlib
import json

import followup
import routes

from bluefold import regression_gate
from yoomi import api

UNSEEN_SHA = "152e8fadcb4ea4438b58f077d18f2d0c82186039fd9a85f8203f921eb5b59835"


def compare(project, baseline, candidate):
    card = api.agent_scorecard(project, baseline, candidate, for_regression=True)
    result = regression_gate.evaluate(card)
    if (
        result["excluded"]
        or result["after"]["unverified"]
        or result["status"] == "inconclusive"
    ):
        raise ValueError("Incomplete comparison")
    changes = {
        change: [r["name"] for r in card["rows"] if r["change"] == change]
        for change in ("fixed", "regressed")
    }
    return dict(
        before=result["before"]["pass"],
        after=result["after"]["pass"],
        status=result["status"],
        **changes,
    )


def development(project, folder, runtime, search, selected):
    suite = api.regression_memory(project, "routed-96", search["accepted"])
    routed = {row["id"]: selected(row["prompt"]) for row in suite["inputs"]}
    requests = [row for row in suite["inputs"] if routed[row["id"]] is None]
    if len(requests) > 7:
        raise ValueError("Selected route exceeded its budget")
    if requests:
        data = followup.measure(folder, runtime, "repair", "explicit", requests)
        if followup.timing(data)["mismatches"]:
            raise ValueError("Inconsistent fallback output on development cases")
        for row in data["rows"]:
            if row["reuse_capped"]:
                raise ValueError("A development answer was truncated")
            routed[row["id"]] = row["reuse_answer"]
    # Require answer equality with the actual selected version, including any remaining misses.
    incumbent = (search["accepted"] or ["routed-96"])[-1]
    recorded = {
        t["name"]: api.trace(project, t["id"])["actual"]
        for t in api.traces(project)
        if t["version"] == incumbent
    }
    if recorded != routed:
        raise ValueError("Measured answers differ from the selection replay")
    api.score_traces(
        project,
        "routed-96",
        "repair-96",
        suite["stamp"],
        [dict(id=k, response=v) for k, v in routed.items()],
    )
    return dict(
        calls=len(requests),
        vs_router=compare(project, "routed-96", "repair-96"),
        vs_model=compare(project, "explicit-96", "repair-96"),
    )


def unseen(project, folder, runtime, questions, original, selected):
    raw = questions.read_text().encode()
    if hashlib.sha256(raw).hexdigest() != UNSEEN_SHA:
        raise ValueError("Unseen questions changed")
    pairs = json.loads(raw)
    inputs = [dict(id=f"BLIND-{i:02d}", prompt=q) for i, (q, _) in enumerate(pairs, 1)]
    # Everyone uses the same frozen fallback. Measure once for the always-model control.
    data = followup.measure(folder, runtime, "unseen", "explicit", inputs)
    calls, comparisons = {}, {}
    for mode in followup.MODES:
        for name, select in (
            ("model", lambda _: None),
            ("router", original),
            ("repair", selected),
        ):
            records = []
            count = 0
            for (q, expected), row in zip(pairs, data["rows"], strict=True):
                answer = select(q)
                fallback = answer is None
                if fallback:
                    count += 1
                    answer = row[mode + "_answer"]
                records.append(
                    dict(
                        id=row["id"],
                        prompt=q,
                        expected=expected,
                        response=answer,
                        capped=fallback and row[mode + "_capped"],
                    )
                )
            api.import_agent_run(project, f"blind-{name}-{mode}", records)
            calls[name] = count
        comparisons[mode] = {
            f"vs_{name}": compare(
                project, f"blind-{name}-{mode}", f"blind-repair-{mode}"
            )
            for name in ("router", "model")
        }
    mismatch = followup.timing(data)["mismatches"]
    return dict(calls=calls, cache_disagreements=mismatch, **comparisons)


def verify(project, folder, runtime, questions, search, original, selected):
    dev = development(project, folder, runtime, search, selected)
    test = unseen(project, folder, runtime, questions, original, selected)
    passed = (
        dev["vs_router"]["status"] == dev["vs_model"]["status"] == "passed"
        and not test["cache_disagreements"]
        and all(
            check["status"] == "passed"
            for m in followup.MODES
            for check in test[m].values()
        )
    )
    # Only now can the independent examples enter the next regression queue.
    memory = api.regression_memory(
        project,
        "blind-model-full",
        [
            "blind-model-reuse",
            "blind-router-full",
            "blind-router-reuse",
            "blind-repair-full",
            "blind-repair-reuse",
        ],
    )
    old = api.regression_memory(project, "routed-96", ["explicit-96", "repair-96"])
    # The previous study combined two suites, with every past miss before the controls.
    count = json.loads((routes.STUDY / "results.json").read_text())["priority_count"]
    original = api.regression_suite(project, "explicit-96")["inputs"]
    priority = {r["id"] for r in original[:count]}
    priority.update(memory["priority"] + old["priority"])
    current = set(old["unresolved"] + test["cache_disagreements"])
    for version in memory["versions"]:
        if version["version"].startswith("blind-repair-"):
            current.update(version["failed"])
    queue = sorted(
        memory["inputs"] + old["inputs"],
        key=lambda r: (r["id"] not in current, r["id"] not in priority),
    )
    (project / "next.jsonl").write_text("".join(json.dumps(r) + "\n" for r in queue))
    return dict(
        development=dev,
        unseen=test,
        next_failures=sorted(current),
        decision="review" if passed else "blocked",
    )
