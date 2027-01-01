"""One file of examples, in any of the common formats, made into the three files a run needs.

Training rows, practice questions and test questions are drawn at random, always the same way for the same file. A question
that comes twice is kept once, so nothing the model has trained on is asked again as a test.
"""

import csv
import json
import random
import re
import uuid
from pathlib import Path

from .engine import Problem, data
from .engine.evidence import ENOUGH
from .engine.files import lines, write
from .engine.project import Project

ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant", "model": "assistant", "chatgpt": "assistant", "system": "system"}
QUESTION = ("prompt", "instruction", "question", "query", "input", "text", "problem")
ANSWER = ("response", "completion", "output", "answer", "generation", "target", "label", "solution")
PREFERENCES = ("chosen", "rejected", "preferred_output", "non_preferred_output")
MOST = data.LIMIT
SPLIT_NAME = re.compile(r"(train|practice|validation|valid|val|dev|test)(?:-(\d{1,6})-of-(\d{1,6}))?")


def split_label(name):
    """Recognize split columns and numbered files from the same pipelines."""
    if isinstance(name, str) and (match := SPLIT_NAME.fullmatch(name.strip().lower())):
        label = match[1]
        return label if label in ("train", "test") else "practice"


def turns(value):
    """Messages as [{role, content}]: OpenAI's `role` and `content`, or ShareGPT's `from` and `value`."""
    result = []
    for m in value:
        role, said = ROLES.get(str(m.get("role", m.get("from"))).lower()), m.get("content", m.get("value"))
        if m.get("tool_calls") or role is None:
            raise ValueError("tool calls and other roles than system, user and assistant are not supported")
        if isinstance(said, list):  # OpenAI's list of parts
            if any(p.get("type") != "text" for p in said):
                raise ValueError("images and sound are not supported")
            said = "".join(p["text"] for p in said)
        result.append(dict(role=role, content=said))
    return result


def answered(messages):
    """(everything before the last answer, that answer)"""
    while messages and messages[-1]["role"] != "assistant":
        messages = messages[:-1]
    if not messages:
        raise ValueError("no answer in these messages")
    return messages[:-1], messages[-1]["content"]


def said(value):
    """An answer as text: a text, one message, or messages of which the last is the answer."""
    if isinstance(value, dict):
        value = [value]
    return answered(turns(value))[1] if isinstance(value, list) else None if value is None else str(value)


def has_preferences(record):
    """A partial pair also counts so auto-detection cannot silently discard it."""
    if not isinstance(record, dict):
        return False
    fields = record.get("fields")  # Nested Argilla export
    return any(k in record for k in PREFERENCES) or (
        isinstance(fields, dict) and any(k in fields for k in PREFERENCES)
    )


def _preference_row(chosen, rejected, prompt=None):
    """TRL pairs can repeat the whole conversation. Never combine answers to different questions."""
    pair, contexts = {}, []
    for field, value in (("chosen", chosen), ("rejected", rejected)):
        if isinstance(value, dict):
            value = [value]
        before = []
        if isinstance(value, list):
            before = turns(value)
            if not before or before[-1]["role"] != "assistant":
                raise ValueError("each preference must end with an assistant answer")
            value = before.pop()["content"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("provide both chosen and rejected answers")
        contexts.append(before)
        pair[field] = value
    context = contexts[0]
    if context != contexts[1] or (context and prompt is not None and context != prompt):
        raise ValueError("the two answers must have the same conversation and prompt")
    return dict(messages=prompt if prompt is not None else context, **pair)


def first(r, names):
    return next((k for k in names if r.get(k) not in (None, "")), None)


def argilla(r):
    """A record from Argilla, as `Record.to_dict` or its flat table writes it. Only what people answered counts, not what a model suggested.
    https://github.com/argilla-io/argilla/blob/v2.8.0/argilla/src/argilla/records/_resource.py"""
    if "fields" not in r:
        named = {k.removesuffix(".responses"): v for k, v in r.items() if k.endswith(".responses")}
        r = dict(fields={k: v for k, v in r.items() if "." not in k and k not in ("id", "status", "_server_id") and v is not None}, responses={k: [dict(value=x) for x in v or []] for k, v in named.items()}, status=r.get("status"))
    if r.get("status") == "discarded":
        raise ValueError("it was discarded in Argilla")
    fields, told = r["fields"], None
    for a in (a for answers in r["responses"].values() for a in answers):
        value = a.get("value")
        if told is None and value and (isinstance(value, str) or isinstance(value, list) and all(isinstance(x, str) for x in value)):
            told = value if isinstance(value, str) else ", ".join(value)
    if told is None or any(k in fields for k in PREFERENCES):  # the record brings its own answers, and people rated them
        try:
            return row_of(fields)[1]
        except ValueError:
            raise ValueError("nobody has answered this record in Argilla") from None
    if talk := next((v for v in fields.values() if isinstance(v, list)), None):
        return dict(messages=turns(talk), response=told)
    asked = fields.get(first(fields, QUESTION)) or next((v for v in fields.values() if isinstance(v, str) and v.strip()), None)
    if asked is None:
        raise ValueError("no text in this Argilla record")
    return dict(prompt=asked, response=told)


def row_of(r):
    """(name of the format, {"messages" or "prompt", "response" or "chosen" and "rejected"})"""
    if "preferred_output" in r or "non_preferred_output" in r:  # https://developers.openai.com/api/docs/guides/direct-preference-optimization
        return "OpenAI preferences", _preference_row(r.get("preferred_output"), r.get("non_preferred_output"), turns(r["input"]["messages"]))
    pair = (r.get("chosen"), r.get("rejected")) if "chosen" in r or "rejected" in r else None
    if isinstance(r.get("annotations"), list) and isinstance(r.get("data"), dict):  # https://labelstud.io/guide/export
        asked = next((v for v in r["data"].values() if isinstance(v, str) and v.strip()), None)
        found = [x["value"] for a in r["annotations"] if not a.get("was_cancelled") for x in a.get("result", []) if isinstance(x.get("value"), dict)]
        told = next((v[k] for v in found for k in ("choices", "text") if v.get(k)), None)
        if asked is None or not told:
            raise ValueError("no text and answer in this Label Studio task")
        return "Label Studio", dict(prompt=asked, response=told if isinstance(told, str) else ", ".join(told))
    if isinstance(r.get("fields"), dict) and isinstance(r.get("responses"), dict) or any(str(k).endswith(".responses") for k in r):
        return "Argilla", argilla(r)
    # https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/data/README.md (sharegpt, openai, alpaca)
    if talk := first(r, ("messages", "conversations", "conversation")):
        name = "ShareGPT" if any("from" in m for m in r[talk]) else "Chat messages"
        before = [dict(role="system", content=r["system"])] if r.get("system") else []
        if pair:
            asked = turns(r[talk])
            return name, _preference_row(*pair, before + (asked[:-1] if asked[-1]["role"] == "assistant" else asked))
        if r.get("response") and (asked := turns(r[talk])) and asked[-1]["role"] == "user":
            return name, dict(messages=before + asked, response=said(r["response"]))
        asked, answer = answered(turns(r[talk]))
        return name, dict(messages=before + asked, response=answer)
    ask = first(r, QUESTION)
    # TRL: the question is the start of both. A math set can repeat it in `problem`, without the system prompt
    if pair and isinstance(r.get("chosen"), list) and (not ask or ask == "problem" and len(r["chosen"]) > 1):
        return "Preferences", _preference_row(*pair)
    answer = None if pair else first(r, [k for k in ANSWER if k != ask])
    if not ask or not pair and not answer:
        raise ValueError(f"no question and answer found. Its columns are: {', '.join(map(str, r)) or 'none'}")
    asked = r[ask]
    name = "Preferences" if pair else "Alpaca" if ask == "instruction" and answer == "output" else f"{ask} and {answer}"
    if isinstance(asked, list):  # TRL's conversational prompt and completion
        messages = turns(asked)
    else:
        text = str(asked)
        if ask == "instruction" and r.get("input"):
            text += "\n\n" + str(r["input"])
        past = [dict(role=role, content=x) for old in r.get("history") or [] for role, x in zip(("user", "assistant"), old, strict=True)]
        messages = past + [dict(role="user", content=text)]
    if r.get("system"):
        messages = [dict(role="system", content=str(r["system"]))] + messages
    result = _preference_row(*pair, messages) if pair else dict(messages=messages, response=said(r[answer]))
    if len(messages) == 1 and messages[0]["role"] == "user":
        result["prompt"] = result.pop("messages")[0]["content"]
    return name, result


def records(path):
    if not path.is_file():
        raise Problem(f"File not found: {path}", "not_found")
    try:
        if path.suffix.lower() in (".csv", ".tsv"):
            with path.open(encoding="utf-8-sig", newline="") as f:
                delimiter = "\t"
                if path.suffix.lower() == ".csv":
                    header = f.readline()
                    f.seek(0)
                    delimiter = max(",;", key=header.count)
                return list(data.csv_reader(f, delimiter))
        text = path.read_text(encoding="utf-8-sig")
        if text.lstrip().startswith("["):
            return json.loads(text)
        result = []
        for n, line in enumerate(text.split("\n"), 1):
            if not line.strip():
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{e.msg}: line {n} column {e.colno}") from None
        return result
    except data.DuplicateColumn as e:
        raise e.problem(path) from None
    except (ValueError, csv.Error, OSError) as e:
        raise Problem(f"{path.name} is not JSON, JSON Lines, CSV or TSV: {e}") from None


def sizes(n):
    """(practice, test): about a seventh each, at least 30 where a quarter allows it, and never more than 500."""
    each = min(max(ENOUGH, round(0.15 * n)), n // 4, 500)
    return each, each


def split(project, file, method="sft"):
    """{files: {train, practice, test}, method, rows, format, notes, example}"""
    if method not in ("auto", "sft", "dpo"):
        raise Problem("Choose Auto-detect, SFT or DPO.")
    detected, used_chosen = None, False
    path, notes, names = Path(file).expanduser(), [], {}
    found = records(path)
    rows, seen, bad = [], set(), []
    for n, r in enumerate(found, 1):
        if isinstance(r, dict):
            # DictReader uses None for extra fields in a row.
            columns = {}
            for key, value in r.items():
                column = key.strip().lower() if isinstance(key, str) else key
                if column in columns:
                    raise Problem(f"Row {n} has duplicate columns named {column!r} after ignoring case and surrounding spaces.")
                columns[column] = value
            r = columns
        preference = method == "auto" and has_preferences(r)
        try:
            if not isinstance(r, dict):
                raise ValueError("not an object with columns")
            if split_label(r.get("split")) in ("practice", "test"):
                raise Problem(f"Row {n} is labeled as held out. Use separate files to keep it out of training.")
            name, made = row_of(r)
            if method == "dpo" and "chosen" not in made:
                raise ValueError("DPO needs a chosen and a rejected answer")
            if preference and "chosen" not in made:
                raise ValueError("incomplete preferences")
            if preference and made["chosen"].strip() == made["rejected"].strip():
                raise Problem(f"Row {n} has identical answers. Provide different answers or choose SFT explicitly.")
            if preference and r.get("response") and r["response"] != made["chosen"]:
                raise Problem(f"Row {n} has conflicting response and chosen answers. Align them or choose SFT or DPO explicitly.")
            if method == "sft" and "chosen" in made:
                made["response"] = made.pop("chosen")
                made.pop("rejected")
                used_chosen = True
            key = data.parse(made).key
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as e:
            if preference:
                raise Problem(
                    f"Row {n} has invalid preference data. Provide both chosen and rejected answers to the same prompt, "
                    "or choose SFT or DPO explicitly."
                ) from None
            bad.append((n, str(e).splitlines()[0] if not hasattr(e, "errors") else e.errors()[0]["msg"]))
            continue
        if method == "auto":
            current = "dpo" if "chosen" in made else "sft"
            if detected and current != detected:
                raise Problem(
                    f"The dataset mixes single answers and preference pairs at row {n}. "
                    "Separate the examples or choose SFT or DPO explicitly."
                )
            detected = current
        names[name] = names.get(name, 0) + 1
        if key not in seen:
            seen.add(key)
            rows.append(made)
    if len(rows) < 8:
        why = f". Row {bad[0][0]}: {bad[0][1]}" if bad else ""
        raise Problem(f"{path.name} has {len(rows)} usable examples, and at least 8 are needed{why}")
    if method == "auto":
        method = detected
    if used_chosen:
        notes.append("SFT uses the chosen answers and ignores the rejected answers")
    if bad:
        notes.append(f"{len(bad):,} of {len(found):,} rows were left out. The first is row {bad[0][0]}: {bad[0][1]}")
    if (twice := len(found) - len(bad) - len(rows)) > 0:
        notes.append(f"{twice:,} {'question comes' if twice == 1 else 'questions come'} more than once and {'was' if twice == 1 else 'were'} kept once")
    random.Random(len(rows)).shuffle(rows)
    practice, test = sizes(len(rows))
    parts = dict(test=rows[:test], practice=rows[test : test + practice], train=rows[test + practice :])
    if len(parts["train"]) > MOST:
        notes.append(f"{len(parts['train']) - MOST:,} training rows were left out, because Yoomi reads at most {MOST:,}")
        parts["train"] = parts["train"][:MOST]
    if test < ENOUGH:
        notes.append(f"With {test} test questions the last check can never be sure. It needs at least {ENOUGH}, so bring {4 * ENOUGH} examples or more")
    if method == "dpo":
        parts["test"] = [dict({k: v for k, v in r.items() if k not in ("chosen", "rejected")}, response=r["chosen"]) for r in parts["test"]]
    folder = Project(project).root / "uploads" / f"split-{uuid.uuid4().hex[:8]}"
    files = {}
    for part in ("train", "practice", "test"):
        write(folder / f"{part}.jsonl", lines(parts[part]))
        (folder / f"{part}.jsonl").chmod(0o600)
        files[part] = str(folder / f"{part}.jsonl")
    example = parts["train"][0]
    asked = example.get("prompt") or example["messages"][-1]["content"]
    return dict(files=files, method=method, rows={k: len(v) for k, v in parts.items()}, format=max(names, key=names.get), notes=notes, example=dict(question=asked[:600], right=(example.get("response") or example["chosen"])[:600]))
