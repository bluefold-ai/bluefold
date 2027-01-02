"""Link a private reading selection to experiments in the active project."""

import re

from . import diagnostic_signals, papers, research_questions, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .repeats import judge

# The saved note can later become an instruction in a prompt trial. Use fixed
# starters, never untrusted article text, private case labels or reference answers.
_METHODS = (
    (r"\b(?:self[- ]consistency|majority vot\w*|plurality vot\w*)\b|\u81ea\u6d3d\u6027?|\u591a\u6570(?:\u7968|\u6295\u7968)", "workflow",
     "Sample three independent answers with the same model and prompt. Return the majority answer. "
     "Use the first answer if all three differ."),
    (r"\b(?:retr(?:y|ies|ying)|backoff|timeouts?|idempot\w*)\b|\u91cd\u8bd5|\u9000\u907f|\u8d85\u65f6|\u5e42\u7b49", "tools",
     "Before retrying a timed-out action, check its status using the original request ID. "
     "Retry once only if the first action is confirmed to have had no effect."),
    (r"\b(?:retriev\w*|rag|rerank\w*)\b|\u68c0\u7d22|\u91cd\u6392\u5e8f?", "context",
     "Rerank the same retrieved passages by relevance to the request before filling the existing context budget. "
     "Keep the model, prompt and source collection fixed."),
    (r"\b(?:context (?:window|compression|truncation)|truncat\w*)\b|\u4e0a\u4e0b\u6587(?:\u7a97\u53e3|\u538b\u7f29|\u622a\u65ad)", "context",
     "Preserve the task constraints and most recent tool result when trimming history to the current token budget."),
    (r"\b(?:quantiz\w*|quantis\w*|nvfp4|int[48]|fp[48])\b|\u91cf\u5316", "model",
     "Test a lower-precision copy of the same model. Keep the hardware, inputs, prompt and decoding settings fixed."),
    (r"\b(?:json|schemas?|structured outputs?)\b|\u7ed3\u6784\u5316\u8f93\u51fa", "prompt",
     "Check each required field and its type against the requested schema. Return only a valid result in that format."),
    (r"\b(?:receipts?|confirmations?|tool results?)\b|\u56de\u6267|\u51ed\u8bc1|\u5de5\u5177\u7ed3\u679c", "prompt",
     "Report completion only when a receipt or a successful tool result confirms it. "
     "If confirmation is missing, report the status as unknown."),
    (r"\b(?:verif(?:y|ies|ied|ication)|fact[- ]check\w*|self[- ]check\w*)\b|\u9a8c\u8bc1|\u6838\u5b9e|\u6838\u9a8c|\u81ea\u68c0", "prompt",
     "Before answering, verify each factual claim against the supplied evidence. "
     "If the evidence is insufficient, state what is unknown."),
)


def _proposal(quote, case):
    for pattern, kind, note in _METHODS:
        if re.search(pattern, quote, re.IGNORECASE):
            return dict(kind=kind, note=note, methodMatched=True)
    # A new method may not have a local template. Distinguish a case-based
    # starter from a match so the reader can adapt it or ask for a proposal.
    proposal = diagnostic_signals.classify(case)["proposal"]
    if proposal and proposal["kind"] != "prompt":
        return dict(kind=proposal["kind"], note=proposal["note"], methodMatched=False)
    return dict(kind="prompt", methodMatched=False,
                note="Check the requested constraints against the available facts before answering. "
                     "Ask for clarification if a required detail is missing.")


def checked_passage(excerpt):
    """Validate against the local library and retain only the selected passage."""
    with papers._store() as library:
        research_questions.check_passage(library, excerpt)
    return dict(excerpt, context="")


def same_passage(saved, excerpt):
    """Match the same occurrence, regardless of surrounding text or PDF line breaks."""
    if not isinstance(saved, dict) or not isinstance(saved.get("quote"), str):
        return False
    if any(saved.get(key) != excerpt.get(key) for key in ("kind", "sourceId", "url", "mode", "page")):
        return False
    location = "offset" if "offset" in saved and "offset" in excerpt else "section"
    return saved.get(location) == excerpt.get(location) and saved["quote"].split() == excerpt["quote"].split()


@call
def reading_method_history(project, excerpt):
    """Return local navigation targets for this passage in the current project only."""
    from . import reading_inference, reading_retry, reading_training

    selection = checked_passage(excerpt)
    rows = []
    for module, lane in (("agent", reading_retry), ("inference", reading_inference), ("training", reading_training)):
        rows.extend(dict(row, module=module) for row in lane.history(project, selection)[:8])
    return rows


def _baseline(project, db, library, id, revision, excerpt):
    case = traces.read(db, id, revision)
    if judge(case["outcome"], case.get("verdict")) != "fail":
        raise Problem("Choose a failed case in this project.")
    if case.get("changeKind"):
        raise Problem("This case already has a plan. Review it or choose a different failure.", "changed")
    research_questions.check_passage(library, excerpt)
    selection = dict(excerpt, context="")
    version = case["version"]
    suite = traces.regression(db, version, summaries=True)
    protected = [name for name, row in suite.items() if judge(row["outcome"], row.get("verdict")) == "pass"]
    stamp = digest([str(traces.folder(project).resolve()), id, revision, version, traces.suite_stamp(suite), selection])
    return case, selection, dict(stamp=stamp, version=version, count=len(suite), passes=len(protected), protected=protected)


@call
def preview_reading_experiment(project, id, revision, excerpt):
    """Check the source and show a draft against the current baseline without writing anything."""
    with papers._store() as library, traces.store(project) as db:
        case, selection, baseline = _baseline(project, db, library, id, revision, excerpt)
    threshold = None
    if case["use"] == "regression":
        count, required = baseline["count"], baseline["passes"] + 1
        # Round down, so the achievable score (e.g. 2/3) meets the displayed goal.
        threshold = (10_000 * required // count) / 100
        target = (f"Fix this case and keep every previous pass. Require at least {required} of {count} "
                  "passes on the same inputs, references and checks.")
    elif case["use"] == "train":
        target = "Keep training inputs out of regression. Reproduce this failure on a held-out case, then fix it without losing any previous passes."
    else:
        target = ("Label this case for regression first. Replay the same inputs and checks. "
                  "Fix this case without losing any previous passes.")
    return dict(**baseline, **_proposal(selection["quote"], case), metric="correctness", threshold=threshold, target=target)


@call
def save_reading_experiment(project, id, revision, excerpt, stamp, kind, note, target, metric="correctness", threshold=None):
    """Confirm this exact method and baseline, then save an editable plan without running it."""
    fields = traces.change_fields(kind, note, target, metric, threshold, require_target=True)
    with papers._store() as library, traces.store(project, writing=True) as db:
        case, selection, baseline = _baseline(project, db, library, id, revision, excerpt)
        if stamp != baseline["stamp"]:
            raise Problem("The passage or baseline changed. Preview the plan again before saving.", "changed")
        if case["use"] == "regression":
            baseline["baseline"] = traces.reading_baseline(traces.records(db, "regression", case["version"]))
        case.update(**traces.plan_metadata(case), **fields, changePaper=None,
                    changeReading=dict(**baseline, excerpt=selection))
        return traces._with_findings(traces.persist(db, case))
