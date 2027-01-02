"""Single-action turns. Hosts control payloads, authorization, persistence and verdicts."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from .events import Event
from .tools import Call

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class Turn:
    number: int
    requests_left: int  # Includes this request.
    tools_left: int
    feedback: str | None


@dataclass(frozen=True, slots=True)
class Finish(Generic[R]):
    value: R


@dataclass(frozen=True, slots=True)
class Revise:
    feedback: str


def run(*, requests: int, tools: int, check: Callable[[], None],
        choose: Callable[[Turn], Call[T] | Finish[R] | Revise], execute: Callable[[Call[T]], None],
        emit: Callable[[Event], None] = lambda _: None) -> R:
    """Start one fresh run. Only a host-validated decision can request work.

    A revision uses another request. Each host stores its own observation for the
    next turn and reserves any billable work at the actual dispatch boundary.
    """
    if type(requests) is not int or type(tools) is not int or requests < 1 or tools < 0:
        raise ValueError("Invalid turn limits")
    feedback = None
    for number in range(1, requests + 1):
        check()
        left = requests - number + 1
        # A call needs a later turn for the model to inspect its result.
        turn = Turn(number, left, min(tools, left - 1), feedback)
        emit(Event("turn_started", number))
        action = choose(turn)
        check()
        if isinstance(action, Finish):
            return action.value
        if isinstance(action, Revise) and left > 1:
            emit(Event("revision", number))
            feedback = action.feedback
            continue
        if not isinstance(action, Call) or not turn.tools_left:
            raise ValueError("Host returned an invalid or over-budget decision")
        tools -= 1
        feedback = None
        emit(Event("tool_started", number, action.name))
        execute(action)
        emit(Event("tool_finished", number, action.name))
    raise AssertionError("The last turn must finish or reject the decision")
