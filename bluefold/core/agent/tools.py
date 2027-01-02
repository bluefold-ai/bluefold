"""One run's finite set of approved, single-use reads."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class Call(Generic[T]):
    name: str
    argument: T
    purpose: str = ""


@dataclass(frozen=True, slots=True)
class Tool(Generic[R]):
    name: str
    description: str
    read: Callable[[str | None], R]
    arguments: tuple[str | None, ...] = (None,)


class Unavailable(ValueError):
    """A call outside the host's remaining allowlist."""


class Registry(Generic[R]):
    """Expose descriptions and opaque handles only. Each pair can be consumed once."""

    def __init__(self, tools: Iterable[Tool[R]]):
        self._tools = {}
        self._remaining = {}
        for tool in tools:
            if not isinstance(tool.name, str) or not tool.name or tool.name in self._tools:
                raise ValueError("Invalid or duplicate tool")
            if not tool.arguments or any(a is not None and (not isinstance(a, str) or not a) for a in tool.arguments):
                raise ValueError("Invalid tool arguments")
            if len(set(tool.arguments)) != len(tool.arguments):
                raise ValueError("Duplicate tool argument")
            self._tools[tool.name] = tool
            self._remaining[tool.name] = list(tool.arguments)

    def __len__(self):
        return sum(map(len, self._remaining.values()))

    def descriptions(self):
        return {name: tool.description for name, tool in self._tools.items() if self._remaining[name]}

    def arguments(self, name):
        return tuple(self._remaining.get(name, ()))

    def validate(self, call: Call):
        if (not isinstance(call.name, str) or (call.argument is not None and not isinstance(call.argument, str))
                or call.argument not in self.arguments(call.name)):
            raise Unavailable("Unavailable tool or argument")

    def consume(self, call: Call) -> None:
        self.validate(call)
        self._remaining[call.name].remove(call.argument)

    def execute(self, call: Call) -> R:
        self.consume(call)
        return self._tools[call.name].read(call.argument)
