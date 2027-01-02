"""Model-visible, run-local context. Preserve exact evidence or fail before dispatch."""

import json
from copy import deepcopy

from .loop import Turn
from .tools import Registry


class ContextLimit(ValueError):
    pass


class Context:
    def __init__(self, question: str, *, facts: dict, max_bytes: int = 128 * 1024):
        if facts.keys() & {"question", "tools", "remaining", "evidence", "feedback"}:
            raise ValueError("Reserved context field")
        self._base = dict(question=question, **deepcopy(facts))
        self._evidence = {}
        self._max_bytes = max_bytes

    def observe(self, key: str, value: dict):
        if not isinstance(key, str) or not key or key in self._evidence:
            raise ValueError("Invalid or duplicate evidence key")
        self._evidence[key] = deepcopy(value)

    @property
    def evidence(self):
        return deepcopy(self._evidence)

    def prompt(self, turn: Turn, registry: Registry) -> str:
        remaining = dict(requests=turn.requests_left, tools=min(len(registry), turn.tools_left))
        payload = dict(self._base, tools=registry.descriptions() if turn.tools_left else {},
                       evidence=self._evidence, remaining=remaining)
        if turn.feedback:
            payload["feedback"] = turn.feedback
        message = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if len(message.encode("utf-8")) > self._max_bytes:
            raise ContextLimit("Context exceeds the message size limit")
        return message
