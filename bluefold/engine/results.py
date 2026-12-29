"""Read what other tools wrote about every question: lm-eval, Inspect, promptfoo, or a plain table.

The fields were looked up in each tool's source and checked with files the real tool wrote (tests/results):
  lm-eval 0.4.13     https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/evaluator.py (example)
                     https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/loggers/evaluation_tracker.py
  Inspect 0.3.298    https://github.com/UKGovernmentBEIS/inspect_ai/blob/0.3.298/src/inspect_ai/log/_log.py (EvalLog, EvalSample)
                     https://github.com/UKGovernmentBEIS/inspect_ai/blob/0.3.298/src/inspect_ai/scorer/_metric.py (Score, value_to_float)
  promptfoo 0.126.0  https://github.com/promptfoo/promptfoo/blob/0.126.0/src/types/index.ts (OutputFile, EvaluateResult)
"""

import csv
import json
import math
import re
import sys
import zipfile
import zlib
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from . import Problem
from .files import digest

MORE = []  # readers for other tools: (path, contents) -> File, or None if it is not theirs. bluefold/evals.py adds them
YES = {"true", "yes", "right", "correct", "pass", "passed", "1", "1.0", "c"}
NO = {"false", "no", "wrong", "incorrect", "fail", "failed", "0", "0.0", "i"}
NOTHING = {"", "null", "none", "nan", "n/a", "na", "error"}


@dataclass
class Question:
    id: str | None
    content: str | None  # a digest of what was asked
    asked: str | None = None  # a second way to recognise it
    text: str | None = None
    right: str | None = None
    group: str | None = None
    repeats: dict = field(default_factory=dict)  # repeat: (scores, answers)

    @property
    def name(self):
        return self.id if self.id is not None else (self.text or "")[:80]

    def score(self, metric):
        """The average of its repeats. None if one of them has no score."""
        values = [scores.get(metric) for scores, _ in self.repeats.values()]
        return None if None in values else math.fsum(values) / len(values)

    def answers(self, metric):
        found = [a.get(metric, a.get(None)) if isinstance(a, dict) else a for _, a in self.repeats.values()]
        return found[0] if len(found) == 1 else found


@dataclass
class Series:
    """One model's results on one task. `metrics` is {name: True, False or None}: is a higher score better?"""

    model: str | None = None
    task: str | None = None
    questions: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    about: str | None = None


@dataclass
class File:
    path: Path
    tool: str
    version: str | None = None
    series: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    ended: str | None = None  # how the evaluation ended, if not normally


def key(value):
    """The same content, whatever the spacing."""
    if value in (None, "", {}, []):
        return None
    return digest(re.sub(r"\s+", " ", value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)).strip())


def shown(value):
    return value if value is None or isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def number(value):
    if isinstance(value, bool | int | float) and math.isfinite(value):
        return float(value)
    return None


def put(file, series, id, repeat, scores, answers, **about):
    """Add one result. The same question twice is refused, unless the tool says it is a repeat."""
    name = id if id is not None else about["content"]
    q = series.questions.setdefault(name, Question(id=id, **about))
    if repeat in q.repeats:
        raise Problem(f"{file.path.name}: the question {q.name!r} is there twice, and nothing tells the two apart")
    if (q.content, q.group) != (about["content"], about.get("group")):
        raise Problem(f"{file.path.name}: two different questions have the ID {id}")
    if q.right != about.get("right"):
        raise Problem(f"{file.path.name}: the question {q.name!r} has two different right answers")
    q.repeats[repeat] = (scores, answers)


# lm-eval

OLD_FIELDS = {"doc_id", "doc", "target", "arguments", "resps", "filtered_resps", "filter", "metrics", "doc_hash", "prompt_hash", "target_hash"}


def lm_eval(path, rows):
    file = File(path, "lm-eval")
    name = re.fullmatch(r"samples_(.+?)_(\d{4}-\d\d-\d\dT.+)\.jsonl", path.name)
    task, beside = (name[1], path.with_name(f"results_{name[2]}.json")) if name else (path.stem, None)
    about = {}
    if beside and beside.is_file():
        try:
            about = json.loads(beside.read_text(encoding="utf-8"))
        except ValueError:
            file.notes.append(f"{beside.name} cannot be read")
    file.version = about.get("lm_eval_version")
    better = (about.get("higher_is_better") or {}).get(task) or {}
    source = about.get("model_name") or (path.parent.name if name else None)
    series = Series(shown(source) or path.stem, task)
    file.series.append(series)
    listed = {}
    for r in rows:
        filter_ = r.get("filter", "none")
        scores = {f"{m},{filter_}": number(r.get(m)) for m in r.get("metrics") or sorted(set(r) - OLD_FIELDS)}
        for m in scores:
            series.metrics[m] = better.get(m.split(",")[0])
        answer = r.get("filtered_resps")
        answer = shown(answer[0] if isinstance(answer, list) and len(answer) == 1 else answer)
        doc = str(r["doc_id"])
        if (doc, filter_) in listed:
            raise Problem(f"{path.name}: the question {doc!r} is there twice, and nothing tells the two apart")
        if (doc, "") in listed:  # the same question under another filter
            scores_, answers = series.questions[doc].repeats[0]
            scores_.update(scores)
            answers.update(dict.fromkeys(scores, answer))
        else:
            given = r.get("arguments") or {}
            first = next(iter(given.values()), None) if isinstance(given, dict) else given[0]
            prompt = (first.get("arg_0") if isinstance(first, dict) else first[0]) if first else None
            put(file, series, doc, 0, scores, dict.fromkeys(scores, answer), content=key(r.get("doc")) or r.get("doc_hash"), asked=key(prompt),
                text=shown(prompt), right=shown(r.get("target")))
        listed[doc, filter_] = listed[doc, ""] = True
    return file


# Inspect

LETTERS = {"C": 1.0, "P": 0.5, "I": 0.0, "N": 0.0}


def unpack(z, name):
    """One file of an .eval log. They are packed with zstd (93), which Python itself can read only from 3.14 on.

    A large one is made of several parts, and zipfile would stop after the first: inspect_ai/_util/zipfile.py
    """
    info = z.getinfo(name)
    if info.compress_type != 93:
        return z.read(name)
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        try:
            from backports import zstd
        except ImportError:
            raise Problem("The package backports.zstd is missing, which opens Inspect's .eval files. Install Loopomi again, or convert the log: inspect log convert --to json", "tool_failed") from None
    z.fp.seek(info.header_offset)
    head = z.fp.read(30)  # https://pkware.cachefly.net/webdocs/casestudies/APPNOTE.TXT 4.3.7
    z.fp.seek(info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little"))
    data = zstd.decompress(z.fp.read(info.compress_size))
    if zlib.crc32(data) != info.CRC:
        raise zipfile.BadZipFile(name)
    return data


def eval_file(path):
    with path.open("rb") as f, zipfile.ZipFile(f) as z:
        names = set(z.namelist())
        load = lambda name: json.loads(unpack(z, name))  # noqa: E731
        log = load("header.json") if "header.json" in names else load("_journal/start.json") if "_journal/start.json" in names else {}
        samples = (load(n) for n in sorted(names) if n.startswith("samples/") and n.endswith(".json"))
        return inspect(path, log, samples)


def resolved(kept, value):
    """Long texts are kept apart: "attachment://" and a name."""
    if isinstance(value, str):
        return re.sub(r"attachment://([0-9a-f]{32})", lambda m: kept.get(m[1], m[0]), value)
    if isinstance(value, list):
        return [resolved(kept, v) for v in value]
    return {k: resolved(kept, v) for k, v in value.items()} if isinstance(value, dict) else value


def inspect(path, log, samples):
    spec = log.get("eval")
    if not isinstance(spec, dict):
        raise Problem(f"{path.name} is not a log of Inspect")
    file = File(path, "Inspect", (spec.get("packages") or {}).get("inspect_ai"))
    if log.get("status") != "success":
        file.ended = log.get("status") or "no end was written"
        file.notes.append(f"{path.name}: this evaluation did not end normally ({file.ended})")
    series = Series(spec.get("model"), spec.get("task"))
    file.series.append(series)
    strange = set()
    for s in samples:
        whole = partial(resolved, s.get("attachments") or {})
        asked = whole(s["input"])
        if isinstance(asked, list):  # every message has an ID made up for this log
            asked = [{k: m.get(k) for k in ("role", "content")} for m in asked]
        right, choices = whole(s.get("target")), whole(s.get("choices"))
        if choices:  # their order can be shuffled, so the letter alone says nothing
            named = {chr(65 + n): text for n, text in enumerate(choices)}
            right = [named.get(t, t) for t in right] if isinstance(right, list) else named.get(right, right)
        right = right[0] if isinstance(right, list) and len(right) == 1 else right
        scores, answers = {}, {None: whole((s.get("output") or {}).get("completion"))}
        for scorer, score in (s.get("scores") or {}).items():
            parts = {f"{scorer}/{k}": v for k, v in score["value"].items()} if isinstance(score.get("value"), dict) else {scorer: score.get("value")}
            for metric, value in parts.items():
                known = True if isinstance(value, bool) or value in ("C", "I") else None
                series.metrics[metric] = series.metrics.get(metric) or known
                if isinstance(value, str):
                    small = value.lower()
                    value = LETTERS.get(value, 1.0 if small in ("yes", "true") else 0.0 if small in ("no", "false") else value)
                    if isinstance(value, str):
                        try:
                            value = float(value)
                        except ValueError:
                            strange.add(metric)
                scores[metric] = number(value)
                answers[metric] = whole(score.get("answer")) or answers[None]
        if s.get("error") or s.get("invalidation"):
            scores = {}
        put(file, series, str(s["id"]), s.get("epoch", 1), scores, answers, content=key([asked, sorted(map(str, choices))] if choices else asked), text=shown(asked), right=shown(right))
    if strange:
        file.notes.append(f"{path.name}: some values of {', '.join(sorted(strange))} are not numbers, so they count as no score")
    return file


# promptfoo


def promptfoo(path, given):
    file = File(path, "promptfoo", (given.get("metadata") or {}).get("promptfooVersion"))
    rows = given["results"]["results"]
    repeated = ((given.get("runtimeOptions") or {}).get("repeat") or 1) > 1
    label = lambda r: r["provider"] if isinstance(r["provider"], str) else r["provider"].get("label") or r["provider"].get("id")  # noqa: E731
    prompts = {}
    for r in rows:
        prompts.setdefault(label(r), {}).setdefault(r.get("promptIdx", shown(r.get("prompt"))), (r.get("prompt") or {}).get("label") if isinstance(r.get("prompt"), dict) else None)
    found = {}
    for r in rows:
        model, test = label(r), r.get("testCase") or {}
        mine = list(prompts[model])
        if len(mine) > 1:
            model = f"{model}, prompt {mine.index(r.get('promptIdx', shown(r.get('prompt')))) + 1}"
        series = found.setdefault(model, Series(model, given.get("config", {}).get("description")))
        series.about = prompts[label(r)][r.get("promptIdx", shown(r.get("prompt")))]
        # An error is stored as score 0, which would look like a wrong answer. ResultFailureReason: 2 is an error.
        broken = r["failureReason"] == 2 if "failureReason" in r else bool(r.get("error")) and not r.get("gradingResult")
        scores = {} if broken else {"pass": number(r.get("success")), "score": number(r.get("score")), **{k: number(v) for k, v in (r.get("namedScores") or {}).items()}}
        for metric in scores:
            series.metrics[metric] = True  # https://www.promptfoo.dev/docs/configuration/expected-outputs/ (a pass needs a score at or above the threshold)
        content = key(r.get("vars") or test.get("vars")) or key(test.get("description"))
        checks = shown([{k: v for k, v in a.items() if k in ("type", "value", "threshold", "metric", "weight", "assert")} for a in test.get("assert") or []])
        id, repeat = r.get("repeatGroupId"), r.get("repeatIndex", 0)
        if id is None:
            id = f"{content}" if repeated else str(r.get("testIdx", len(series.questions)))
            repeat = len(series.questions[id].repeats) if repeated and id in series.questions else 0
        answer = (r.get("response") or {}).get("output")
        put(file, series, id, repeat, scores, shown(answer), content=content, text=shown(r.get("vars") or test.get("description")), right=checks if checks != "[]" else None)
    file.series = list(found.values())
    return file


# A plain table

COLUMNS = dict(
    id=("id", "question_id"),
    question=("question", "prompt", "input"),
    verdict=("correct", "is_correct", "passed", "pass", "matches", "success", "right"),  # `right` last: it may be the right answer
    score=("score",),
    expected=("expected", "target", "right_answer", "reference", "right"),
    answer=("answer", "response", "output"),
    group=("group",),
    repeat=("repeat", "epoch"),
    model=("model",),
    task=("task",),
    metric=("metric",),
)


def verdict(value):
    """True, False, None for nothing, or an error."""
    text = str(value).strip().lower() if value is not None else ""
    if text in NOTHING:
        return None
    if text in YES | NO:
        return float(text in YES)
    raise ValueError(f"{value!r} is neither right nor wrong")


def score(value):
    if value is None or isinstance(value, str) and value.strip().lower() in NOTHING:
        return None
    try:
        return number(float(value))
    except ValueError:
        raise ValueError(f"the score {value!r} is not a number") from None


def table(path, rows):
    file, found = File(path, "table"), {}
    have = {str(k).strip().lower(): k for r in rows for k in r if k is not None}
    use = {what: next((have[n] for n in names if n in have), None) for what, names in COLUMNS.items()}

    def judges(name):
        """`right` can hold the verdict or the right answer."""
        try:
            return [verdict(r.get(have[name])) for r in rows] and True
        except ValueError:
            return False

    use["verdict"] = next((have[n] for n in COLUMNS["verdict"] if n in have and (n != "right" or judges(n))), None)
    use["expected"] = next((have[n] for n in COLUMNS["expected"] if n in have and have[n] != use["verdict"]), None)
    if not (use["id"] or use["question"]) or not (use["verdict"] or use["score"]):
        raise Problem(f"{path.name} needs a column id or question, and a column correct (true or false) or score. It has: {', '.join(map(str, have.values()))[:300]}")
    for n, r in enumerate(rows, 1):
        get = lambda what, r=r: r.get(use[what]) if use[what] else None  # noqa: E731
        try:
            scores = {}
            if use["verdict"]:
                scores["right"] = verdict(get("verdict"))
            if use["score"]:
                scores["score"] = score(get("score"))
        except (ValueError, TypeError) as e:
            raise Problem(f"{path.name}, row {n}: {e}") from None
        if use["metric"]:
            scores = {f"{get('metric')}{'' if len(scores) == 1 else ' ' + k}": v for k, v in scores.items()}
        id, asked = get("id"), get("question")
        if id in (None, "") and key(asked) is None:
            raise Problem(f"{path.name}, row {n}: no ID and no question")
        series = found.setdefault((get("model"), get("task")), Series(shown(get("model")), shown(get("task"))))
        for m in scores:
            series.metrics.setdefault(m, True if use["verdict"] and m == "right" else None)
        id, group = None if id in (None, "") else str(id), get("group")
        name, repeat = id if id is not None else key(asked), get("repeat") or 0
        old = series.questions.get(name)
        if use["metric"] and old and repeat in old.repeats and not set(scores) & set(old.repeats[repeat][0]):
            old.repeats[repeat][0].update(scores)  # the same question under another metric
            continue
        put(file, series, id, repeat, scores, shown(get("answer")), content=key(asked), text=shown(asked), right=shown(get("expected")), group=None if group in (None, "") else str(group))
    file.series = list(found.values())
    return file


def lines_of(path, text):
    rows = []
    for n, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise Problem(f"{path.name}, line {n} is not JSON") from None
    return rows


def read(path):
    """Everything a file holds. The tool is recognised by the contents, not by the name."""
    path = Path(path).absolute()
    if not path.is_file():
        raise Problem(f"File not found: {path}", "not_found")
    try:
        with path.open("rb") as f:
            packed = f.read(4) == b"PK\x03\x04"
        if packed:
            file = eval_file(path)
        elif path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                head = f.readline()
                f.seek(0)
                file = table(path, list(csv.DictReader(f, delimiter=max(",;\t", key=head.count))))  # some spreadsheets write ; or tabs
        else:
            text = path.read_text(encoding="utf-8-sig")
            try:
                given = json.loads(text)
                given = [given] if isinstance(given, dict) and path.suffix.lower() == ".jsonl" else given
            except ValueError:
                given = lines_of(path, text)
            file = recognise(path, given)
    except UnicodeDecodeError:
        raise Problem(f"{path.name} is not UTF-8 text. Save it as UTF-8") from None
    except Problem:
        raise
    except Exception as e:  # noqa: BLE001 - a damaged file can fail in any way, and must never look like a verdict
        raise Problem(f"{path.name} could not be read as results", detail=f"{type(e).__name__}: {e}") from None
    for s in file.series:
        empty = [m for m in s.metrics if all(scores.get(m) is None for q in s.questions.values() for scores, _ in q.repeats.values())]
        for m in empty:
            del s.metrics[m]
        if empty and (text := f"{path.name}: {', '.join(empty)} {'has' if len(empty) == 1 else 'have'} no score for each question") not in file.notes:
            file.notes.append(text)
    file.series = [s for s in file.series if s.metrics]
    if not file.series:
        raise Problem(f"{path.name} holds no score for any question" + (f", because its evaluation did not end normally ({file.ended})" if file.ended else ""))
    return file


def recognise(path, given):
    for reader in MORE:
        if file := reader(path, given):
            return file
    if isinstance(given, dict):
        inner = given.get("results")
        if isinstance(inner, dict) and isinstance(inner.get("results"), list):
            return promptfoo(path, given)
        if "eval" in given:
            if not given.get("samples") and given.get("status") == "success":
                raise Problem(f"{path.name} holds only the averages, not the questions. Use the whole log")
            return inspect(path, given, given.get("samples") or [])
        if "higher_is_better" in given or "lm_eval_version" in given:
            raise Problem(f"{path.name} holds only the averages. Run lm-eval with --log_samples and give the samples_ file")
        raise Problem(f"{path.name}: no results that Loopomi knows. It reads lm-eval, Inspect, promptfoo, and tables")
    if not isinstance(given, list) or not given or not all(isinstance(r, dict) for r in given):
        raise Problem(f"{path.name} holds no rows")
    if all("doc_id" in r and ("doc" in r or "doc_hash" in r) for r in given):
        return lm_eval(path, given)
    return table(path, given)


def kind(series, metric):
    """right_wrong if nothing but 0 and 1 was given, otherwise score."""
    values = {scores.get(metric) for q in series.questions.values() for scores, _ in q.repeats.values()} - {None}
    return "right_wrong" if values <= {0.0, 1.0} else "score"


def describe(path):
    """For the caller: what there is to choose from."""
    file = read(path)
    found = []
    for s in file.series:
        for metric, higher in s.metrics.items():
            scored = [v for q in s.questions.values() if (v := q.score(metric)) is not None]
            found.append(dict(
                model=s.model, task=s.task, metric=metric, prompt=s.about, kind=kind(s, metric), higherIsBetter=higher, questions=len(s.questions), scored=len(scored),
                average=math.fsum(scored) / len(scored) if scored else None, repeats=max(len(q.repeats) for q in s.questions.values()),
                groups=len({q.group for q in s.questions.values()} - {None}) or None, hasQuestions=all(q.content for q in s.questions.values()), hasRightAnswers=any(q.right is not None for q in s.questions.values()),
            ))
    return dict(file=str(file.path), tool=file.tool, toolVersion=file.version, results=found, notes=file.notes)


def choose(file, metric=None, task=None, model=None):
    """(series, metric). If there is more than one, the caller says which."""
    left = file.series
    for what, want in (("model", model), ("task", task)):
        have = list(dict.fromkeys(str(getattr(s, what)) for s in left))
        if want is not None:
            left = [s for s in left if str(getattr(s, what)) == str(want)]
            if not left:
                raise Problem(f"{file.path.name} has no {what} {want}. It has: {', '.join(have)}", "not_found")
        elif len(have) > 1:
            raise Problem(f"{file.path.name} holds more than one {what}. Choose one: {', '.join(have)}", "choose", detail="\n".join(have))
    s = left[0]
    have = list(s.metrics)
    if metric is None:
        if len(have) > 1 and not (file.tool == "promptfoo" and set(have) == {"pass", "score"}):
            raise Problem(f"{file.path.name} holds more than one metric. Choose one: {'; '.join(have)}", "choose", detail="\n".join(have))
        return s, have[0]
    fits = [m for m in have if m == metric] or [m for m in have if m.split(",")[0] == metric or m.split("/")[-1] == metric]
    if len(fits) != 1:
        raise Problem(f"{file.path.name} has {'no' if not fits else 'more than one'} metric {metric}. It has: {'; '.join(have)}", "choose" if fits else "not_found", detail="\n".join(have))
    return s, fits[0]
