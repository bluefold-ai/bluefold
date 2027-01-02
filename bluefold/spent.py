"""What Yoomi itself asked of every agent: one line for each question, only on this computer.

A plan's own numbers count everything the user does with it. These are only the questions Yoomi sent. The text of a
question is not in here.
"""

import contextlib
import datetime
import json
from contextvars import ContextVar

from .engine.files import home, lines, locked, now

USES = ("improve", "analysis", "review", "draft", "trial", "research", "test", "code")


_TASK = ContextVar("routing_task", default=None)
_UNSET = object()


@contextlib.contextmanager
def routing_task(task):
    """Keep the question category separate from the underlying operation in Usage."""
    token = _TASK.set(task)
    try:
        yield
    finally:
        _TASK.reset(token)


def note(agent, name, model, effort, tokens_in, tokens_out, seconds, use, answered=True, *, profile=None, requested_model=_UNSET):
    """Never in the way: a full disk does not lose an answer."""
    row = dict(at=now(), agent=agent, name=name, model=model, effort=effort, use=use, inputTokens=tokens_in, outputTokens=tokens_out, seconds=seconds, answered=answered)
    if profile is not None:
        row["profile"] = profile
    if requested_model is not _UNSET and requested_model != model:
        row["requestedModel"] = requested_model
    if task := _TASK.get():
        row["routingTask"] = task
    with contextlib.suppress(OSError), locked(home() / "agent-questions.lock", 5) as mine:
        if mine:
            with (home() / "agent-questions.jsonl").open("a", encoding="utf-8") as f:
                f.write(lines([row]))


def add(total, tokens_in, tokens_out, questions=1):
    """Tokens that an agent did not count stay out of the sum, and `uncounted` says how many questions that were."""
    total["questions"] += questions
    if tokens_in is None and tokens_out is None:
        total["uncounted"] += questions
    total["inputTokens"] += tokens_in or 0
    total["outputTokens"] += tokens_out or 0
    return total


def nothing():
    return dict(questions=0, uncounted=0, inputTokens=0, outputTokens=0)


def noted(since):
    """A line that was cut off when the computer went off is left out."""
    with contextlib.suppress(FileNotFoundError), (home() / "agent-questions.jsonl").open(encoding="utf-8", errors="replace") as f:
        for line in f:
            with contextlib.suppress(ValueError, LookupError, TypeError):
                row = json.loads(line)
                if row["at"] >= since and row["agent"]:
                    yield row


def totals(days=30):
    """`{days, agents}`, the busiest first: each with its questions and tokens, together, for each model and for what they were."""
    since = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days)).isoformat(timespec="seconds")
    found = {}
    for r in noted(since):
        a = found.setdefault(r["agent"], dict(agent=r["agent"], name=r["name"], lastAt=None, **nothing(), models={}, uses={}))
        a["lastAt"], use = r["at"], r["use"] if r["use"] in USES else None
        for total in (a, a["models"].setdefault(r["model"], dict(model=r["model"], **nothing())), a["uses"].setdefault(use, dict(use=use, **nothing()))):
            add(total, r["inputTokens"], r["outputTokens"])

    def sorted_(rows):
        return sorted(rows, key=lambda x: (-x["inputTokens"] - x["outputTokens"], -x["questions"]))

    return dict(days=days, agents=[dict(a, models=sorted_(a["models"].values()), uses=sorted_(a["uses"].values())) for a in sorted_(found.values())])
