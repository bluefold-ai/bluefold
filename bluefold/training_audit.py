"""Read selected splits locally. No examples, IDs, column names or file paths leave this module."""

import csv
import hashlib
import json
import os
import stat
from collections import Counter
from pathlib import Path

from . import training_distribution
from .convert import has_preferences, split_label
from .engine import Problem, data
from .engine.api import call
from .engine.evidence import ENOUGH
from .engine.files import digest
from .session_discovery import _linked

_MAX_BYTES = 500_000_000  # Same limit as a browser upload.
_MAX_RECORD = 4 * 1024 * 1024
_ERRORS = {
    "file": "Choose a readable local JSONL or CSV file that is not a link.",
    "format": "Use UTF-8 JSONL or CSV. Split a JSON array or TSV with the single-file option.",
    "header": "The CSV header repeats a column name. Give each column a unique name.",
    "size": "Keep each file within 500 MB and each record within 4 MiB.",
    "empty": "Add at least one example.",
    "limit": f"Use at most {data.LIMIT:,} rows per file.",
    "invalid": "Check the prompt, message order and non-empty text fields.",
    "response": "Provide a response or a final assistant message.",
    "preference": "Provide both chosen and rejected answers.",
    "mixed": "Training data mixes single answers and preference pairs. Separate them or choose SFT or DPO explicitly.",
    "identical": "Use different chosen and rejected answers.",
    "target": "The response used for scoring disagrees with the chosen answer.",
    "id": "An ID repeats. Identical questions without IDs also get the same ID.",
    "conflict": "Resolve conflicting answers or reversed preferences for the same question.",
    "split": "The split column disagrees with the selected file role. Keep held-out data separate.",
    "overlap": "A question appears in an earlier split. Keep it in one file only.",
}
_WARNINGS = {
    "duplicate": "Repeated questions can give some examples extra weight.",
    "unused": "Some columns will be ignored.",
    "imbalance": "One answer covers at least 80% of examples. Check whether that reflects your tasks.",
    "small": f"Use at least {ENOUGH} examples for a scored comparison.",
}


class _TooLarge(Exception):
    pass


def _records(path, content):
    """Stream even malformed JSONL. Unlike a live log, a truncated final record needs attention."""
    path = Path(path)
    if str(path).startswith(("//", "\\\\")) or path.suffix.lower() not in (".jsonl", ".ndjson", ".json", ".csv"):
        raise OSError
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or _linked(info):
        raise OSError
    if info.st_size > _MAX_BYTES:
        raise _TooLarge
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with open(path, encoding="utf-8-sig", newline="", opener=lambda name, mode: os.open(name, mode | flags)) as stream:
        opened = os.fstat(stream.fileno())
        if not os.path.samestat(info, opened):
            raise OSError
        total = size = 0

        def lines():
            nonlocal total, size
            while line := stream.readline(_MAX_RECORD + 1):
                encoded = line.encode()
                size += len(encoded)
                total += len(encoded)
                if size > _MAX_RECORD or total > _MAX_BYTES:
                    raise _TooLarge
                content.update(encoded)
                yield line

        if path.suffix.lower() == ".csv":
            reader = data.csv_reader(lines())
            if reader.fieldnames:
                size = 0
                for record in reader:
                    size = 0
                    yield record
        else:
            for line in lines():
                size = 0
                if line.strip():
                    try:
                        yield json.loads(line)
                    except (ValueError, RecursionError):
                        yield None
        if os.fstat(stream.fileno()).st_mtime_ns != opened.st_mtime_ns:
            raise OSError


def _parse(record, pair):
    if not isinstance(record, dict):
        return None, "format"
    if pair and any(not isinstance(record.get(k), str) or not record[k].strip() for k in ("chosen", "rejected")):
        return None, "preference"
    ignored = set()
    try:
        row = data.parse(record, ignored)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None, "invalid"
    if pair:
        if row.chosen.strip() == row.rejected.strip():
            return None, "identical"
        if row.response and row.response.strip() != row.chosen.strip():
            return None, "target"
    elif row.response is None:
        return None, "response"
    return row, "unused" if ignored else None


def _p95(lengths):
    return sorted(lengths)[-1 - len(lengths) // 20] if lengths else 0


def _scan(path, split, method, previous, content, profiles):
    """Keep only counts, lengths and fingerprints. Never compute a distribution of test answers."""
    detect = method is None and split != "test"
    pair = method == "dpo" and split != "test"
    findings = {}

    def add(code, number=None, count=1):
        severity = "error" if code in _ERRORS else "warning"
        if code not in findings:
            message = (_ERRORS if severity == "error" else _WARNINGS)[code]
            findings[code] = dict(code=code, severity=severity, split=split, count=0, rows=[], message=message)
        issue = findings[code]
        issue["count"] += count
        if split != "test" and number and len(issue["rows"]) < 5:
            issue["rows"].append(number)

    ids, prompts, preferences = set(), set(), set()
    targets, frequencies = {}, Counter()
    inputs, outputs = [], []
    distribution = training_distribution.Preferences()
    count = 0
    try:
        for n, record in enumerate(_records(path, content), 1):
            if n > data.LIMIT:
                add("limit")
                break
            count = n
            if isinstance(record, dict) and (label := split_label(record.get("split"))) and label != split:
                add("split", n)
                continue
            if detect:
                pair = has_preferences(record)
            row, issue = _parse(record, pair)
            if issue:
                add(issue, n)
            if row is None:
                continue
            if detect and split == "train":
                current = "dpo" if pair else "sft"
                if method is None:
                    method = current
                elif method != current:
                    add("mixed", n)
            key = row.key
            identifier = row.id or digest(row.question)[:16]  # data.read's generated ID
            if identifier in ids:
                add("id", n)
            ids.add(identifier)
            if key in previous:
                add("overlap", n)
            if key in prompts:
                add("duplicate", n)
            prompts.add(key)
            if split == "test":
                continue
            answer = row.chosen if pair else row.response
            target = digest(answer.strip())
            if pair:
                # Several rankings for a prompt are legal. Flag direct contradictions only.
                distribution.observe(answer, row.rejected, n)
                other = digest(row.rejected.strip())
                if (key, other, target) in preferences:
                    add("conflict", n)
                preferences.add((key, target, other))
            elif targets.setdefault(key, target) != target:
                add("conflict", n)
            frequencies[target] += 1
            inputs.append(sum(len(t.content) for t in row.turns))
            outputs.append(len(answer))
        if not count:
            add("empty")
    except _TooLarge:
        add("size")
    except data.DuplicateColumn:
        add("header")
    except (UnicodeError, csv.Error):
        add("format")
    except (OSError, TypeError, ValueError):
        add("file")

    previous.update(prompts)
    if split != "train" and 0 < count < ENOUGH and not any(i["severity"] == "error" for i in findings.values()):
        add("small", count=count)
    if split == "test":
        return count, None, findings.values(), method
    profiles[split] = distribution.summary(inputs, outputs)
    valid = len(outputs)
    top = max(frequencies.values(), default=0)
    if valid >= 10 and top / valid >= 0.8:
        add("imbalance", count=top)
    stats = dict(valid=valid, unique=len(prompts), duplicates=valid - len(prompts),
                 conflicts=findings.get("conflict", {}).get("count", 0),
                 promptP95=_p95(inputs), answerP95=_p95(outputs), topAnswerShare=top / valid if valid else None)
    if detect and any(issue["severity"] == "error" for issue in findings.values()):
        method = None
    return count, stats, findings.values(), method


@call
def training_data_audit(train, practice, method="sft", test=None):
    """Inspect local files before a run. The engine still validates the files when creating the job."""
    if method not in ("auto", "sft", "dpo"):
        raise Problem("Choose Auto-detect, SFT or DPO.")
    if method == "auto":
        method = None
    rows, stats, issues = {"test": 0}, {}, []
    previous, fingerprints, profiles = set(), [], {}
    for split, path in (("train", train), ("practice", practice), ("test", test)):
        if split == "test" and path is None:
            fingerprints.append(None)
            continue
        content = hashlib.sha256()
        rows[split], summary, found, method = _scan(path, split, method, previous, content, profiles)
        fingerprints.append(content.hexdigest())
        if split != "test":
            stats[split] = summary
        issues.extend(found)
    issues.sort(key=lambda issue: issue["severity"] == "warning")
    ready = method is not None and not any(i["severity"] == "error" for i in issues)
    report = dict(method=method, ready=ready, stamp=digest([method, *fingerprints]) if ready else None,
                rows=rows, stats=stats, issues=issues,
                distribution=training_distribution.compare(profiles) if ready else None)
    if ready:
        message = _review_message(report)
        report["dataReview"] = dict(message=message, stamp=digest([report["stamp"], message]))
    return report


def _review_message(report):
    profile = report["distribution"]
    facts = {key: {name: {k: v for k, v in stats.items() if k != "rows"}
                   for name, stats in profile[key].items()} for key in ("train", "practice")}
    facts.update(method=report["method"], bandUpperEdges=profile["edges"], totalVariation=profile["gaps"])
    return ("Review training and practice data distributions. Use only these aggregates. Lengths are characters, "
            "bands use inclusive upper bounds and the last band is open. For preference pairs longer means chosen "
            "is longer than rejected. Similar counts pairs with character trigram Jaccard overlap of at least 0.90 "
            "among checked pairs. Flag one measured difference and its uncertainty. Never infer label correctness "
            "from length or overlap. Propose one specific inspection, a controlled experiment and a rejection criterion. "
            "Use only observation, inspection, experiment and check. Do not issue commands.\n\n"
            + json.dumps(facts, indent=2, allow_nan=False))


@call
def review_training_data(project, train, practice, method, stamp, agent, test=None, model=None, effort=None, approved=False):
    """Review approved counts and lengths only. Never send test statistics, filenames or row numbers."""
    from . import diagnosis, traces

    if approved is not True:
        raise Problem("Review the data summary before sharing it.", "needs_permission")
    report = training_data_audit(train, practice, method, test)
    packet = report.get("dataReview")
    if not packet or packet["stamp"] != stamp:
        raise Problem("Training data changed. Check the files and review the new summary.", "not_ready")
    fields = ("observation", "inspection", "experiment", "check")
    schema = diagnosis._object(**dict.fromkeys(fields, diagnosis.TEXT))
    result = diagnosis._request(Path(project).resolve(), packet, stamp, packet["message"], agent, model, effort, schema, "analysis")
    return {k: traces.field(result[k], 900, "a short explanation", multiline=True) for k in fields}
