"""Run a deterministic order agent against local tools with injected timeouts."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from yoomi.improvement import Goal, Measurement, optimize

DATA = Path(__file__).with_suffix("")
POLICIES = ("reads-only", "retry-writes", "verify-all", "reconcile")


@dataclass(frozen=True)
class Case:
    name: str
    quantity: int
    stock: int
    faults: tuple[str, ...] = ()


DEVELOPMENT = (
    Case("available", 2, 7),
    Case("short", 4, 3),
    Case("lookup", 1, 5, ("order",)),
    Case("lookup-short", 6, 0, ("order",)),
    Case("lookup-down", 3, 4, ("order", "order")),
    Case("reserve-timeout", 5, 5, ("reserve",)),
    Case("reserve-lost-reply", 2, 8, ("reserve-after",)),
    Case("reserve-down", 4, 9, ("reserve", "reserve")),
)


class Shop:
    """One order, one SKU. Retrying an applied write repeats the side effect."""

    def __init__(self, case):
        self.quantity = case.quantity
        self.stock = case.stock
        self.faults = list(case.faults)
        self.trace = []
        self.effects = []

    def call(self, action, value=None):
        if self.faults and self.faults[0] == action:
            self.faults.pop(0)
            self.trace.append((action, "timeout"))
            raise TimeoutError

        if action == "order":
            result = self.quantity
        elif action == "inventory":
            result = self.stock
        elif action == "receipt":
            result = any(op == value for op, _ in self.effects)
        elif action in ("reserve", "notify"):
            if action == "reserve":
                self.stock -= value
            self.effects.append((action, value))
            result = None
        else:
            raise ValueError(action)

        if self.faults and self.faults[0] == action + "-after":
            self.faults.pop(0)
            self.trace.append((action, "reply lost"))
            raise TimeoutError
        self.trace.append((action, "ok"))
        return result


def fulfill(call, policy):
    """The agent sees only tool replies, including ambiguous write timeouts."""

    if policy != "stop" and policy not in POLICIES:
        raise ValueError("Unknown timeout policy")

    def read(action, value=None):
        try:
            return call(action, value)
        except TimeoutError:
            if policy == "stop":
                raise
            return call(action, value)

    def write(action, quantity):
        try:
            call(action, quantity)
        except TimeoutError:
            if policy in ("stop", "reads-only"):
                raise
            if policy != "retry-writes" and read("receipt", action):
                return
            call(action, quantity)
        if policy == "verify-all" and not read("receipt", action):
            raise TimeoutError

    try:
        quantity = read("order")
        if read("inventory") < quantity:
            return "unavailable"
        write("reserve", quantity)
        write("notify", quantity)
        return "confirmed"
    except TimeoutError:
        return "unresolved"


def passed(case, shop, answer):
    available = case.stock >= case.quantity
    writes = (
        [("reserve", case.quantity), ("notify", case.quantity)] if available else []
    )
    completed = [
        op for op, status in shop.trace if op != "receipt" and status != "timeout"
    ]
    return (
        answer == ("confirmed" if available else "unavailable")
        and shop.stock == case.stock - (case.quantity if available else 0)
        and shop.effects == writes
        and completed == ["order", "inventory", *(op for op, _ in writes)]
    )


def measure(cases, policy):
    outcomes, calls = {}, []
    duplicates = 0
    for case in cases:
        if case.name in outcomes:
            raise ValueError("Duplicate order ID")
        shop = Shop(case)
        answer = fulfill(shop.call, policy)
        outcomes[case.name] = passed(case, shop, answer)
        calls.append(len(shop.trace))
        duplicates += len(shop.effects) - len({op for op, _ in shop.effects})
    return Measurement(
        outcomes,
        metrics=dict(calls=sum(calls), maxCalls=max(calls), duplicateWrites=duplicates),
    )


def validate(name):
    rows = json.loads((DATA / "held_out.json").read_text(encoding="utf-8"))
    held = tuple(
        Case(key, qty, stock, tuple(faults)) for key, qty, stock, faults in rows
    )
    if len(held) != 9 or any(
        type(c.quantity) is not int
        or c.quantity < 1
        or type(c.stock) is not int
        or c.stock < 0
        or set(c.faults) - {"inventory", "notify", "notify-after"}
        for c in held
    ):
        raise ValueError("Expected nine inventory and notification scenarios")
    inputs = [(c.quantity, c.stock, c.faults) for c in DEVELOPMENT + held]
    if len(set(inputs)) != len(inputs):
        raise ValueError("Duplicate order scenario")
    return measure(held, "stop"), measure(held, name)


def run():
    return optimize(
        measure(DEVELOPMENT, "stop"),
        {p: partial(measure, DEVELOPMENT, p) for p in POLICIES},
        goal=Goal(maximums={"maxCalls": 6, "duplicateWrites": 0}),
        budget=len(POLICIES),
        validate=validate,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
