"""A specialist binds one role to its own source projection, tools and decision rules."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    role: str
    permissions: tuple[str, ...]
    snapshot: Callable
    tools: Callable
    investigate: Callable

    def available(self, snapshot):
        offered = self.tools(snapshot)
        if not offered or not offered.keys() <= set(self.permissions):
            raise ValueError("Tool outside specialist permissions")
        return offered
