"""Find local reading passages for a measured project result without sending a search query."""

import re
from collections import Counter

from . import (
    benchmarks,
    diagnostic_signals,
    papers,
    reading,
    research_questions,
    research_search,
    traces,
)
from .engine import Problem
from .engine.api import call
from .engine.project import Project
from .reading_inference import reading_inference_options
from .reading_retry import reading_retry_options
from .reading_training import _baselines
from .repeats import judge

# A passage needs an actionable method in the quote itself. A title match or
# a generic term like "speed" alone would lead to a misleading experiment.
_METHODS = {
    "retry": r"\b(?:retr(?:y|ies|ying)|back[- ]?off)\b|\u91cd\u8bd5|\u9000\u907f",
    "retrieval": r"\b(?:retriev\w*|rerank\w*|rag)\b|\u68c0\u7d22|\u91cd\u6392",
    "verification": r"\b(?:fact[- ]check\w*|verif(?:y|ication|ied)|self[- ]check\w*|structured outputs?|schemas?)\b|\u6838\u5b9e|\u9a8c\u8bc1|\u7ed3\u6784\u5316\u8f93\u51fa",
    "truncation": r"\b(?:truncat\w*|output (?:token )?(?:limits?|budget)|context (?:window|compression))\b|\u622a\u65ad|\u8f93\u51fa\u4e0a\u9650|\u4e0a\u4e0b\u6587\u538b\u7f29",
    "confirmation": r"\b(?:tool results?|receipts?|confirmations?|idempoten\w*|fallbacks?|state checks?)\b|\u56de\u6267|\u5e42\u7b49|\u5de5\u5177\u7ed3\u679c|\u72b6\u6001\u68c0\u67e5",
    "inference": r"\b(?:concurren(?:t|cy|tly)|parallel requests|in[- ]flight requests)\b|\u5e76\u53d1|\u5e76\u884c\u8bf7\u6c42",
    "training": r"\b(?:(?:train(?:ing)?|fine[- ]?tuning|optimizer|gradient|update|max)[- _]steps?|"
                r"(?:train|fine[- ]?tune)\w* (?:for )?[\d,]+ steps?|early stopping)\b|\u8bad\u7ec3\u6b65\u6570|\u8bad\u7ec3.{0,8}\d+\s*\u6b65|\u66f4\u65b0\u6b65\u6570|\u65e9\u505c|\u63d0\u524d\u505c\u6b62",
}
_SIGNALS = {
    "retry": ("Tool retries", r"\b(?:timeouts?|tools?|idempoten\w*|duplicate\w*|failures?)\b|\u5de5\u5177|\u8d85\u65f6|\u5e42\u7b49|\u91cd\u590d"),
    "retrieval": ("Retrieval failure", r"\b(?:sources?|documents?|relevance|context)\b|\u4e0a\u4e0b\u6587|\u6587\u6863|\u76f8\u5173\u6027"),
    "verification": ("Answer checks", r"\b(?:claims?|accuracy|constraints?|answers?|evidence)\b|\u4e8b\u5b9e|\u7b54\u6848|\u8bc1\u636e"),
    "truncation": ("Incomplete output", r"\b(?:tokens?|limit|length)\b|\u4e0a\u9650|\u957f\u5ea6"),
    "confirmation": ("Action confirmation", r"\b(?:tool|error|action|failed)\b|\u64cd\u4f5c|\u5de5\u5177|\u5931\u8d25"),
    "speed": ("Request throughput", r"\b(?:throughput|goodput|batch\w*|requests?/s)\b|\u541e\u5410|\u6279\u91cf"),
    "delay": ("Request latency", r"\b(?:latency|p95|p99|timeouts?|queue\w*)\b|\u5ef6\u8fdf|\u8d85\u65f6|\u6392\u961f"),
    "loss": ("Validation loss", r"\b(?:loss|overfit\w*|validation|early stopping)\b|\u8fc7\u62df\u5408|\u635f\u5931|\u9a8c\u8bc1|\u65e9\u505c"),
    "steps": ("Training budget", r"\b(?:compute|efficien\w*|budget|cost\w*|fewer|reduce)\b|\u6210\u672c|\u7b97\u529b|\u6548\u7387|\u51cf\u5c11"),
}


def _issue(lane, baseline, name, signal, evidence):
    return dict(lane=lane, baseline=baseline, name=name, signal=signal, label=_SIGNALS[signal][0], evidence=evidence)


def _inference(project):
    options = reading_inference_options(project)
    with traces.store(project) as db:
        for row in options:
            record = benchmarks.get(db, row["id"])
            summary = record["summary"]
            if not summary:
                levels = record.get("optimization", {}).get("levels", [])
                summary = next((x["summary"] for x in levels if x["level"] == row["original"]), None)
            point = summary["before"] if summary else {}
            rate, latency = point.get("requestsPerSecond"), point.get("p95Ms")
            parts = [f"{row['cases']} cases", f"concurrency {row['original']}"]
            if rate is not None:
                parts.append(f"{rate:.2f} requests/s")
            if latency is not None:
                parts.append(f"p95 {latency:.0f} ms")
            signal = "delay" if row["original"] > 1 else "speed"
            if summary:
                other = summary["after"]
                if rate and other.get("requestsPerSecond") is not None and other["requestsPerSecond"] < rate:
                    signal = "speed"
                    parts.append(f"candidate {other['requestsPerSecond']:.2f} requests/s")
                if latency and other.get("p95Ms") is not None and other["p95Ms"] > latency:
                    signal = "delay"
                    parts.append(f"candidate p95 {other['p95Ms']:.0f} ms")
            yield _issue("inference", row["id"], row["model"] + " · " + row["createdAt"], signal, " · ".join(parts))


def _agent(project):
    retry = reading_retry_options(project)
    for row in retry:
        yield _issue("agent", row["id"], row["name"] + " · " + row["version"], "retry", row["evidence"])
    seen = {row["id"] for row in retry}
    with traces.store(project) as db:
        for row in traces.records(db, "regression", summaries=True):
            if row["id"] in seen or row.get("changeKind") or judge(row["outcome"], row.get("verdict")) != "fail":
                continue
            finding = diagnostic_signals.classify(traces.read(db, row["id"]))
            code = finding["code"]
            if code == "retrieval_error":
                signal = "retrieval"
            elif code == "truncated":
                signal = "truncation"
            elif code in ("answer_mismatch", "external_check"):
                signal = "verification"
            else:
                signal = "confirmation"
            evidence = finding["title"] + ". " + finding["nextCheck"]
            yield _issue("agent", row["id"], row["name"] + " · " + row["version"], signal, evidence)


def _issues(project, lane):
    if lane in (None, "agent"):
        yield from _agent(project)
    if lane in (None, "inference"):
        yield from _inference(project)
    if lane in (None, "training"):
        for row, source in _baselines(Project(project)):
            before, after = row.get("practiceLossBefore"), row.get("practiceLossAfter")
            detail = f"{source['values']['maxSteps']} training steps"
            signal = "steps"
            if before is not None and after is not None:
                detail += f" · practice loss {before:.4g} → {after:.4g}"
                if after >= before:
                    signal = "loss"
            yield _issue("training", row["run"], row["run"] + " · " + row["model"], signal, detail)


@call
def reading_issues(project, lane=None):
    """Return unplanned regression failures and eligible benchmark and training baselines."""
    if lane not in (None, "agent", "inference", "training"):
        raise Problem("Choose an agent, inference or training result.")
    return list(_issues(project, lane))


def _passages(db):
    yield from research_search._library(db, Counter())
    for excerpt, _, _ in research_search._annotations(db):
        yield dict(excerpt, context="")
    for item in reading._kept().get("papers", []):
        paper = item["paper"]
        yield from research_search._passages(paper, [("Abstract", paper["abstract"])], "abstract")
    for post in reading._posts():
        yield from research_search._passages(post, [("Summary", post["summary"])], "summary")


@call
def reading_suggestions(project, lane, baseline):
    """Rank one passage per source and recheck each match against the current local copy."""
    issue = next((item for item in reading_issues(project, lane)
                  if item["lane"] == lane and item["baseline"] == baseline), None)
    if not issue:
        raise Problem("This result is no longer eligible. Reopen Find research to choose a current result.", "changed")
    method = re.compile(_METHODS[issue["signal"] if lane == "agent" else lane], re.I)
    signal = re.compile(_SIGNALS[issue["signal"]][1], re.I)
    best = {}
    with papers._store() as db:
        for excerpt in _passages(db):
            quote = excerpt["quote"]
            found = method.search(quote)
            if not found:
                continue
            context = signal.search(quote)
            score = (bool(context), bool(method.search(excerpt["title"])), bool(signal.search(excerpt["title"])))
            key = excerpt["kind"], excerpt["sourceId"]
            if key in best and best[key][0] >= score:
                continue
            try:
                research_questions.check_passage(db, excerpt)
            except Problem:
                continue
            matched = [found.group()]
            if context and context.group() != found.group():
                matched.append(context.group())
            best[key] = score, dict(excerpt=excerpt, matched=matched)
    hits = sorted(best.values(), key=lambda pair: pair[0], reverse=True)
    return dict(issue=issue, hits=[item for _, item in hits[:5]])
