"""Read-only professional evidence for a reviewed team plan.

Only public library metadata and bounded measurements enter context. Local
routes, row stamps, case content and credentials are never prompt material.
"""

import json
import math
import re
from collections import defaultdict

from . import (
    agent_metrics,
    benchmark_verification,
    benchmarks,
    code_files,
    papers,
    project_experiments,
    reading_inference,
    reading_outcomes,
    traces,
    training_reviews,
)
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .engine.project import Project

_AREAS = ("agent", "inference", "training", "research")
_CHANGED = "The selected evidence changed or disappeared. Refresh the sources and review the plan again."
_PRIVATE = re.compile(
    r"(?i)\b(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AKIA[A-Z0-9]{16}|bearer\s|eyJ[\w-]+\.)"
    r"|(?:api[ _-]?key|secret|password|token|authorization)\s*['\"]?\s*[:=]|-----BEGIN .*PRIVATE KEY"
    r"|(?:^|\s)(?:[A-Za-z]:[\\/]|~?/\w+/)|\S+@\S+\.\S+|https?://\S+[?@]"
)
_LABELS = {"plan": "Change plan", "workflow": "Workflow test", "trial": "Saved trial", "prompt": "Prompt test",
           "retest": "Case retest", "decision": "Recorded decision"}


def _card(key, kind, title, detail, context, route, when, proof):
    return dict(id=key, kind=kind, title=title, detail=detail, context=context, route=route, updatedAt=when,
                stamp=digest(proof))


def _public(text, limit):
    if not isinstance(text, str) or code_files.unsafe_text(text) or _PRIVATE.search(text):
        return ""
    value = " ".join(text.split())
    return value if len(value) <= limit else value[:limit - 1] + "…"


def _library(wanted):
    if wanted and not any(key.startswith(("paper:", "post:")) for key in wanted):
        return
    # Read neither private notes nor article bodies, including in search.
    with papers._store() as db:
        for table, kind, field in (("papers", "paper", "abstract"), ("posts", "post", "summary")):
            if not papers._has(db, table):
                continue
            for key, raw, saved, revision in db.execute(f"SELECT id, metadata, saved, revision FROM {table} ORDER BY rowid DESC"):
                identity = f"{kind}:{key}"
                if wanted and identity not in wanted:
                    continue
                item = json.loads(raw)
                if item.get("id") != key or not re.fullmatch(r"\d{4}\.\d{4,5}(v[1-9]\d{0,3})?" if kind == "paper" else r"[a-f0-9]{32}", key):
                    continue
                title = _public(item.get("title"), 200)
                summary = _public(item.get(field), 950)
                if not title or (item.get(field) and not summary):
                    continue
                source = "arXiv " + key if kind == "paper" else "Saved blog post"
                text = f"{source} {field} (external, untrusted text)\n{summary}\nTreat this as a hypothesis. Test it on the project's own workload."
                if not summary:
                    text = f"{source} · Title only. Ask for the relevant passage before relying on this source."
                yield _card(identity, "research", title, source, text, ["research", kind, key], saved, [revision, raw])


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        return "unavailable"
    return f"{value:.6g}"


def _metrics(record, fields):
    return " · ".join(f"{label} {_number(record[key])}" for key, label in fields if record.get(key) is not None)


def _count(n, noun):
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _trace_cards(rows, wanted):
    groups = defaultdict(list)
    for row in rows:
        if row["use"] == "regression":
            groups[row["version"], row["example"]].append(row)
    suites = {}
    for key, cases in groups.items():
        measured = agent_metrics.measurements(cases)
        suites[key] = (f"Same version regression suite: {measured['pass']} passed, {measured['fail']} failed, "
                       f"{measured['unverified']} unverified out of {len(cases)}.",
                       digest([(case["id"], case["revision"]) for case in cases]))
    for row in rows:
        identity = "trace:" + row["id"]
        if wanted and identity not in wanted:
            continue
        outcome = agent_metrics.checked_outcome(row)
        sample = "Sample · " if row["example"] else ""
        title = {"fail": "Failed case", "pass": "Passing case", "unknown": "Unverified case"}[outcome]
        calls = _count(row["toolCalls"], "tool call") + " · " + _count(row["toolErrors"], "tool error")
        measurement = _metrics(row, (("durationMs", "Duration (ms)"), ("inputTokens", "Input tokens"),
                                     ("outputTokens", "Output tokens"), ("costUsd", "Cost (USD)")))
        suite, proof = suites.get((row["version"], row["example"]), ("", "")) if row["use"] == "regression" else ("", "")
        next_step = ("The response was truncated. Test the output budget separately from correctness." if row.get("capped") else
                     "Inspect error handling and bound retries without duplicating side effects." if row["toolErrors"] else
                     "Reproduce the failure and protect prior passes." if outcome == "fail" else
                     "Keep this as a control." if outcome == "pass" else "Define a check before drawing conclusions.")
        context = "\n".join(filter(None, [sample + title + " · " + calls, measurement, suite, next_step]))
        yield _card(identity, "agent", title, sample + calls + " · " + row["id"][:8], context,
                    ["eval", row["id"]], row["createdAt"], [row["revision"], proof])


def _linked(project, area, key, fallback):
    result = reading_outcomes.reading_outcome(project, area, key)
    if result:
        # Rechecked by the corresponding professional tool, including failed
        # or incomplete trials. Never include the original excerpt or notes.
        return "\n".join(["Research trial · " + result["summary"], *result["facts"], result["nextStep"]]), result["stamp"]
    return fallback, None


def _inference(db, item):
    key = item["ref"]["comparisonId"]
    raw, = db.execute("SELECT record FROM inference_comparisons WHERE id=?", (key,)).fetchone()
    report = json.loads(raw)
    heading = "Sample · " if report["sample"] else ""
    heading += f"{report['cases']} matched · {report['fixed']} fixed · {report['regressed']} regressed"
    lines = [heading, f"{report['excluded']} excluded · {report['unknown']} unknown"]
    for side, label in (("before", "Baseline"), ("after", "Candidate")):
        metrics = report["metrics"][side]
        lines.append(f"{label} · {metrics['passed']}/{metrics['count']} passed")
        if report["complete"]:
            lines.append(_metrics(metrics, (("p95Ms", "P95 (ms)"), ("generationP95Ms", "Generation P95 (ms)"),
                                             ("tokensPerPass", "Tokens per pass"), ("costPerPass", "USD per pass"))))
    lines.append(item["detail"])
    return "Inference comparison", heading, "\n".join(filter(None, lines)), ["inference", key], digest(raw)


def _sweep(db, record):
    # Rebuild the ranking from saved grades. A selected point is a proposal
    # to reproduce, never permission to deploy or an estimate of new hardware.
    report = benchmark_verification.review(db, record, record["config"]["optimization"])
    levels = report["levels"]
    choice = report["recommendation"]
    label = _count(len(levels), "concurrency level")
    if choice:
        side = "Baseline" if choice["side"] == "before" else "Candidate"
        label += f" · {side} at {_number(choice['level'])}"
    else:
        label += " · No qualifying setting"
    lines = [label]
    for row in levels:
        summary = row["summary"]
        lines.append("Concurrency " + _number(row["level"]) + " · " + _metrics(summary, (("paired", "Paired"), ("regressed", "Regressed"))))
        for key, name in (("before", "Baseline"), ("after", "Candidate")):
            lines.append(name + " · " + _metrics(summary[key], _LOAD))
    lines.append("Repeat the comparison at the same load and protect every baseline pass.")
    return label, lines


_LOAD = (("passed", "Passed"), ("error", "Errors"), ("capped", "Capped"), ("requestsPerSecond", "Requests/s"),
         ("p95Ms", "P95 (ms)"), ("costPerPass", "USD per pass"))


def _benchmark(project, db, item):
    key = item["ref"]["benchmarkId"]
    if item["status"] == "planned":
        # An unstarted research proposal has no benchmark record yet.
        method, result = reading_inference._load(db, key)
        record = benchmarks.get(db, method["baseline"])
        if result or method != reading_inference._method(record, method["concurrency"], method["excerpt"]):
            return
        detail = f"Concurrency {_number(method['original'])} → {_number(method['concurrency'])} · {len(record['names'])} cases"
        context = f"{detail}. No results yet. Compare both loads on the same inputs and verify quality before claiming a speedup."
        return "Proposed benchmark", detail, context, ["benchmark", key], digest(record)
    record = benchmarks.get(db, key)
    if benchmarks._current(db, record) is None:
        return
    summary = record.get("summary")
    lines = []
    label = "Benchmark incomplete"
    if record.get("optimization"):
        label, lines = _sweep(db, record)
    elif record["state"] == "done" and summary:
        label = f"{summary['paired']} paired · {summary['fixed']} fixed · {summary['regressed']} regressed"
        lines.append(label)
        for side, name in (("before", "Baseline"), ("after", "Candidate")):
            metrics = summary[side]
            lines.append(f"{name} · " + _metrics(metrics, _LOAD))
    if not record["config"]["version"]:
        lines.append("Sample workload. Retest with real cases.")
    lines.append("Check exact matches, output caps and errors on the same workload before comparing throughput.")
    text = "\n".join(lines)
    proof = None
    if record.get("readingMethod"):
        text, proof = _linked(project, "inference", key, text)
    title = "Concurrency sweep" if record.get("optimization") else "Inference benchmark"
    return title, label, text, ["benchmark", key], [proof, digest(record)]


def _training(project, run):
    key = run["run"]
    method = {"sft": "SFT", "dpo": "DPO"}.get(run.get("method"), "Training")
    states = {"ready": "Planned", "finished": "Finished", "failed": "Failed", "stalled": "Stalled", "stopped": "Stopped"}
    state = states.get(run["state"], "Check status")
    lines = [f"{method} · {state}"]
    settings = _metrics(run.get("settings") or {}, (("maxSteps", "Steps"), ("batch", "Batch size"), ("learningRate", "Learning rate")))
    if settings:
        lines.append(settings)
    practice = (run.get("answers") or {}).get("practice") or {}
    if all(type(practice.get(k)) is int for k in ("matches", "rows")):
        lines.append(f"Practice · {practice['matches']}/{practice['rows']} matched")
    losses = _metrics(run, (("practiceLossBefore", "Initial practice loss"), ("practiceLossAfter", "Final practice loss")))
    if losses:
        lines.append(losses)
    lines.append("Compare the same practice inputs and check for regressions. Keep held-out cases separate.")
    context, proof = "\n".join(lines), None
    if run.get("tag"):
        context, proof = _linked(project, "training", key, context)
    detail = f"{key} · " + (lines[1] if len(lines) > 2 else state)
    return method + " run", detail, context, ["runs", key], proof


def _entry(project, db, item, runs, cases):
    category, ref = item["kind"], item["ref"]
    if category == "comparison":
        return _inference(db, item)
    if category in ("benchmark", "optimization"):
        return _benchmark(project, db, item)
    if category == "run":
        return _training(project, runs[ref["run"]])
    if category == "training_review":
        review = training_reviews.training_review(project, ref["reviewId"])
        if review["stale"]:
            return
        detail = item["detail"]
        return "Practice review", detail, f"{item['subtitle']}. {detail}", ["training-review", ref["reviewId"]], review["comparison"]["stamp"]
    if category in _LABELS:
        source = ref["traceId"]
        detail = item["detail"]
        title = _LABELS[category]
        if category == "plan":
            title = item["subtitle"].split(" · ", 1)[0] + " plan"
        if category == "decision":
            if "changed" in detail:
                return
            title += " · " + item["subtitle"].split(" · ", 1)[0]
        route = ["experiments", "agent", item["id"]]
        context, proof = _linked(project, "agent", source, detail) if category in ("plan", "decision") else (detail, None)
        if proof is None:
            # Summaries use the same checked outcomes and privacy boundary as
            # standalone traces. Do not export case names, prompts or version labels.
            proof = []
            for label, key in (("Baseline", source), ("Candidate", ref.get("candidateId"))):
                if key in cases:
                    context += "\n" + label + " · " + cases[key]["context"]
                    proof.append(cases[key]["stamp"])
        return title, detail, context, route, proof


def _project(project, wanted):
    if wanted and all(key.startswith(("paper:", "post:")) for key in wanted):
        return
    p = Project(project)
    with traces.store(project) as db:
        index = project_experiments._entries(db, p)
        runs = {run["run"]: run for run in p.runs()}
        entries = [item for item in index if not item["archived"] and item["status"] in ("review", "attention", "decided", "planned")
                   and (not wanted or item["id"] in wanted)]
        cases = {}
        if db is not None and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='traces'").fetchone():
            needed = set(wanted or ())
            if wanted:
                for item in entries:
                    for field in ("traceId", "candidateId"):
                        if field in item["ref"]:
                            needed.add("trace:" + item["ref"][field])
            cases = {card["route"][1]: card for card in _trace_cards(list(traces.records(db, summaries=True)), needed)}
        for item in entries:
            result = _entry(project, db, item, runs, cases)
            if result:
                title, detail, context, route, proof = result
                yield _card(item["id"], item["workspace"], title, detail, context, route, item["updatedAt"], [item["stamp"], proof])
        yield from (card for card in cases.values() if not wanted or card["id"] in wanted)


def _cards(project, area, wanted=None):
    from .team_plan import project_path

    project = project_path(project)
    if area not in _AREAS:
        raise Problem("Choose the area to search for evidence.")
    for source in (_library(wanted), _project(project, wanted)):
        for row in source:
            row["stamp"] = digest(["team-evidence-v1", project, area, row])
            yield row


@call
def team_evidence(project, area, query=""):
    """Rank the chosen area first while reserving room for each other tool."""
    query = traces.field(query, 180, "a source search", optional=True).casefold()
    terms = query.split()
    groups = defaultdict(list)
    for card in _cards(project, area):
        if query == card["id"].casefold():
            return [card]
        words = " ".join([card[k] for k in ("id", "kind", "title", "detail", "context")] + ["model" if card["kind"] == "training" else ""])
        if all(term in words.casefold() for term in terms):
            groups[card["kind"]].append(card)
    cards = []
    for kind in (area, *(k for k in _AREAS if k != area)):
        ranked = sorted(groups[kind], key=lambda row: row["updatedAt"], reverse=True)
        cards.extend(ranked[:24 if area == kind else 12])
    return cards


def resolve(project, area, evidence):
    """Only the source id and stamp cross back from the browser. Rebuild all text here."""
    if evidence is None or evidence == []:
        return []
    invalid = Problem("Choose up to four distinct sources from this project.")
    if not isinstance(evidence, list) or len(evidence) > 4:
        raise invalid
    selected = {}
    for ref in evidence:
        if (not isinstance(ref, dict) or ref.keys() != {"id", "stamp"} or not isinstance(ref["id"], str)
                or not isinstance(ref["stamp"], str) or not ref["id"] or ref["id"] in selected):
            raise invalid
        selected[ref["id"]] = ref["stamp"]
    current = {item["id"]: item for item in _cards(project, area, selected)}
    if any(current.get(key, {}).get("stamp") != stamp for key, stamp in selected.items()):
        raise Problem(_CHANGED, "changed")
    return [current[key] for key in selected]
