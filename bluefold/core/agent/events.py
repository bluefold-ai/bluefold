"""Ordered control events. Prompts, arguments, results and errors stay with the host."""

from dataclasses import dataclass
from typing import Literal

Kind = Literal["turn_started", "revision", "tool_started", "tool_finished", "done", "cancelled", "failed", "interrupted", "resumed"]


@dataclass(frozen=True, slots=True)
class Event:
    kind: Kind
    request: int
    tool: str | None = None

    def record(self, events: list[dict]) -> None:
        item = dict(seq=len(events) + 1, kind=self.kind, request=self.request)
        if self.tool is not None:
            item["tool"] = self.tool
        events.append(item)
