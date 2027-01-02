"""Read the user's three files: training, practice and test. They are already split."""

import csv
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import Problem
from .files import digest, read_lines

LIMIT = 20_000
SPLIT_NAME = re.compile(r"(train|practice|validation|valid|val|dev|test)(?:-(\d{1,6})-of-(\d{1,6}))?")


def split_label(name):
    """Recognize split columns and numbered files from the same pipelines."""
    if isinstance(name, str) and (match := SPLIT_NAME.fullmatch(name.strip().lower())):
        label = match[1]
        return label if label in ("train", "test") else "practice"


class WrongSplit(Problem):
    """A row was assigned to a different split in the source dataset."""


def for_split(record, part):
    """Check every spelling of the split column and consume only recognized labels."""
    if not isinstance(record, dict):
        return record
    checked = set()
    for key, value in record.items():
        if isinstance(key, str) and key.strip().lower() == "split" and (label := split_label(value)):
            if label != part:
                raise WrongSplit(f"The split column marks this row as {label}, but the file is for {part}.")
            checked.add(key)
    return {k: v for k, v in record.items() if k not in checked} if checked else record


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(pattern="^(system|user|assistant)$")
    content: str = Field(pattern=r"\S")


class Row(BaseModel):
    """One question. SFT needs `response`; DPO needs `chosen` and `rejected`."""

    model_config = ConfigDict(extra="forbid")
    id: str | None = Field(default=None, min_length=1, max_length=200)
    turns: list[Turn]
    response: str | None = Field(default=None, pattern=r"\S")
    chosen: str | None = Field(default=None, pattern=r"\S")
    rejected: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def order(self):
        if not self.turns or self.turns[-1].role != "user":
            raise ValueError("the question must end with a user message")
        if any(t.role == "system" for t in self.turns[1:]):
            raise ValueError("a system message may only come first")
        if self.id and self.id != self.id.strip():
            raise ValueError("the ID starts or ends with a space")
        return self

    @property
    def question(self):
        """What the model is asked: plain text for one message, otherwise the messages."""
        if len(self.turns) == 1:
            return self.turns[0].content
        return [t.model_dump() for t in self.turns]

    @property
    def key(self):
        """Same question, ignoring case and spacing. Used to find overlap and used test questions."""
        words = [[t.role, re.sub(r"\s+", " ", t.content).strip().lower()] for t in self.turns if t.role != "system"]
        return digest(words)

    @property
    def right(self):
        return self.response or self.chosen


KNOWN = {"id", "prompt", "messages", "response", "chosen", "rejected"}


def parse(record, ignored=None):
    """One row. Columns we do not know are left out, and their names are added to `ignored`."""
    ignored = set() if ignored is None else ignored
    record = {k: v for k, v in record.items() if v not in (None, "")}
    ignored.update("(a column without a name)" if k is None else str(k) for k in set(record) - KNOWN)
    if ("prompt" in record) == ("messages" in record):
        raise ValueError("use either prompt or messages")
    row = {k: record[k] for k in ("id", "response", "chosen", "rejected") if k in record}
    if "prompt" in record:
        row["turns"] = [{"role": "user", "content": record["prompt"]}]
    else:
        turns = []
        for turn in record["messages"]:
            if turn.get("tool_calls"):
                raise ValueError("tool calls are not supported")  # leaving them out would change what is learned
            ignored.update(f"messages.{k}" for k, v in turn.items() if k not in ("role", "content") and v not in (None, "", []))
            turns.append({k: turn[k] for k in ("role", "content") if k in turn})
        if turns and turns[-1].get("role") == "assistant" and "response" not in row:
            row["response"] = turns.pop()["content"]
        row["turns"] = turns
    return Row(**row)


class DuplicateColumn(ValueError):
    """A repeated header would silently replace an earlier value in DictReader."""

    def problem(self, path):
        return Problem(f"{path.name} has a duplicate column named {self.args[0]!r}. Give each column a unique name.")


def csv_reader(lines, delimiter=","):
    reader = csv.DictReader(lines, delimiter=delimiter)
    seen = set()
    for name in reader.fieldnames or ():
        if name in seen:
            raise DuplicateColumn(name)
        seen.add(name)
    return reader


def read(path, needs=("response",), ignored=None, *, part=None):
    path = Path(path)
    ignored = set() if ignored is None else ignored
    if not path.is_file():
        raise Problem(f"File not found: {path}", "not_found")
    try:
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                records = list(csv_reader(f))
        else:
            records = read_lines(path)
    except DuplicateColumn as e:
        raise e.problem(path) from None
    except (ValueError, csv.Error) as e:
        raise Problem(f"{path.name} is not JSON Lines or CSV: {e}") from None
    if not records or len(records) > LIMIT:
        raise Problem(f"{path.name} needs between 1 and {LIMIT:,} rows; it has {len(records):,}")
    rows, ids = [], set()
    for n, record in enumerate(records, 1):
        try:
            if part is not None:
                record = for_split(record, part)
            row = parse(record, ignored)
            if missing := [k for k in needs if getattr(row, k) is None]:
                raise ValueError(f"missing {missing[0]}")
        except WrongSplit as e:
            raise Problem(f"{path.name}, row {n}: {e}") from None
        except ValidationError as e:
            first = e.errors()[0]
            raise Problem(f"{path.name}, row {n}: {'.'.join(map(str, first['loc']))} {first['msg']}") from None
        except (ValueError, TypeError, AttributeError, KeyError) as e:
            unknown = f". Columns Yoomi does not know: {', '.join(sorted(ignored))}" if ignored else ""
            raise Problem(f"{path.name}, row {n}: {e}{unknown}") from None
        row.id = row.id or digest(row.question)[:16]
        if row.id in ids:
            raise Problem(f"{path.name}, row {n}: the ID or question {row.id!r} appears twice")
        ids.add(row.id)
        rows.append(row)
    return rows


def read_set(train, practice, test, method):
    """(rows per part, ignored columns per part)"""
    pairs = ("chosen", "rejected") if method == "dpo" else ("response",)
    ignored = {"train": set(), "practice": set(), "test": set()}
    parts = {
        "train": read(train, pairs, ignored["train"], part="train"),
        "practice": read(practice, pairs, ignored["practice"], part="practice"),
    }
    if test is not None:  # it may come later
        parts["test"] = read(test, ignored=ignored["test"], part="test")
    seen = {}
    for part, rows in parts.items():
        for n, row in enumerate(rows, 1):
            where = seen.setdefault(row.key, (part, n))
            if where[0] != part:
                raise Problem(
                    f"The same question is in {where[0]} (row {where[1]}) and {part} (row {n}). "
                    "Each question may be in one file only."
                )
    return parts, {part: sorted(names) for part, names in ignored.items()}


def asked(questions):
    """Questions to ask or count, as rows. The answer may be missing."""
    if isinstance(questions, str):
        questions = [{"prompt": questions}]
    if not isinstance(questions, list) or not questions or len(questions) > LIMIT:
        raise Problem(f"Give one question, or a list of 1 to {LIMIT:,} questions")
    result = []
    for n, record in enumerate(questions, 1):
        try:
            row = parse({"prompt": record} if isinstance(record, str) else record)
        except ValidationError as e:
            raise Problem(f"Question {n}: {e.errors()[0]['msg']}") from None
        except (ValueError, TypeError, AttributeError, KeyError) as e:
            raise Problem(f"Question {n}: {e}") from None
        row.id = row.id or str(n)
        result.append(row)
    if len({r.id for r in result}) < len(result):
        raise Problem("Two questions have the same ID")
    return result


def stored(rows):
    return [r.model_dump(exclude_none=True) for r in rows]


def questions(rows):
    """IDs and questions only, in the format save_answers.py reads."""
    return [{"id": r.id, "input" if isinstance(r.question, str) else "messages": r.question} for r in rows]
