"""Compare one cold and one history-guided trial on a local FIFO relay."""

import json
from dataclasses import dataclass
from pathlib import Path

from yoomi.improvement import Goal, Measurement
from yoomi.transfer import compare_one, summarize

DATA = Path(__file__).with_suffix("")
SOURCE = DATA.parent.parent / "improvement" / "workflow" / "report.json"
METHODS = ("reads-only", "retry-writes", "verify-all", "reconcile")
PROTOCOL = "receipt-retry-v1"


@dataclass(frozen=True)
class Case:
    name: str
    depth: int
    faults: tuple[str, ...] = ()
    affected: int = 1


DEVELOPMENT = (
    Case("idle", 0),
    Case("drain", 1),
    Case("backlog", 3),
    Case("slow-head", 2, ("peek",)),
    Case("deferred", 3, ("publish",)),
    Case("uncertain", 2, ("lost",)),
    Case("slow-drain", 1, ("peek", "publish")),
    Case("slow-receipt", 2, ("lost", "receipt")),
)


class Queue:
    """Acknowledgment removes a message once. Each publication is observable."""

    def __init__(self, case):
        self.pending = list(range(1, case.depth + 1))
        self.delivered = []
        self.peeks = []
        self.calls = 0
        self.affected = case.affected
        self.faults = list(case.faults)

    def _fault(self, item, event):
        if item == self.affected and self.faults[:1] == [event]:
            self.faults.pop(0)
            raise TimeoutError

    def peek(self):
        self.calls += 1
        item = self.pending[0] if self.pending else None
        self._fault(item, "peek")
        self.peeks.append(item)
        return item

    def publish(self, item):
        self.calls += 1
        self._fault(item, "publish")
        self.delivered.append(item)
        if item in self.pending:
            self.pending.remove(item)
        self._fault(item, "lost")

    def receipt(self, item):
        self.calls += 1
        self._fault(item, "receipt")
        return item in self.delivered


def relay(queue, policy):
    if policy not in ("stop", *METHODS):
        raise ValueError("Unknown relay policy")

    def read(tool, *args):
        try:
            return tool(*args)
        except TimeoutError:
            if policy == "stop":
                raise
            return tool(*args)

    try:
        for count in range(2):
            item = read(queue.peek)
            if item is None:
                return count
            try:
                queue.publish(item)
            except TimeoutError:
                if policy in ("stop", "reads-only"):
                    raise
                if policy != "retry-writes" and read(queue.receipt, item):
                    continue
                queue.publish(item)
            if policy == "verify-all" and not read(queue.receipt, item):
                raise TimeoutError
        return 2
    except TimeoutError:
        return None


def passed(case, queue, count):
    original = list(range(1, case.depth + 1))
    return (
        count == min(2, case.depth)
        and queue.peeks == (original + [None])[:2]
        and queue.delivered == original[:2]
        and queue.pending == original[2:]
    )


def measure(cases, policy):
    outcomes, calls = {}, []
    duplicates = 0
    for case in cases:
        if case.name in outcomes:
            raise ValueError("Duplicate queue ID")
        queue = Queue(case)
        count = relay(queue, policy)
        outcomes[case.name] = passed(case, queue, count)
        calls.append(queue.calls)
        duplicates += len(queue.delivered) - len(set(queue.delivered))
    return Measurement(
        outcomes,
        metrics=dict(calls=sum(calls), maxCalls=max(calls), duplicateWrites=duplicates),
    )


def held_out():
    rows = json.loads((DATA / "held_out.json").read_text(encoding="utf-8"))
    held = tuple(Case(name, size, tuple(faults), 2) for name, size, faults in rows)
    if len(held) != 9 or any(
        type(c.depth) is not int
        or c.depth < 2
        or set(c.faults) - {"peek", "publish", "lost", "receipt"}
        for c in held
    ):
        raise ValueError("Expected nine queues with a second message")
    inputs = [
        (c.depth, c.affected if c.faults else None, c.faults)
        for c in DEVELOPMENT + held
    ]
    if len(set(inputs)) != len(inputs):
        raise ValueError("Duplicate queue scenario")
    return held


def evaluate(split, names):
    if split not in ("development", "validation"):
        raise ValueError("Unknown queue split")
    cases = DEVELOPMENT if split == "development" else held_out()
    return measure(cases, "stop"), {name: measure(cases, name) for name in names}


def run():
    source = summarize(
        json.loads(SOURCE.read_text(encoding="utf-8")),
        project="orders",
        protocol=PROTOCOL,
    )
    return compare_one(
        evaluate,
        METHODS,
        goal=Goal(maximums={"maxCalls": 6, "duplicateWrites": 0}),
        project="fifo-relay",
        protocol=PROTOCOL,
        sources=[source],
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
