"""Session authority and lifetime span worker attempts."""

from dataclasses import asdict, dataclass
from math import ceil

from ..agent import Event


@dataclass(frozen=True, slots=True)
class Budget:
    requests: int
    tools: int
    seconds: int

    @classmethod
    def remaining(cls, row: dict, now: float):
        limits = row["limits"]
        return cls(max(0, limits["requests"] - row["requests"]),
                   max(0, limits["tools"] - row["toolCalls"]),
                   max(0, min(limits["seconds"], ceil(row.get("expiresAt", 0) - now))))

    def permits_resume(self, row: dict) -> bool:
        return (row["state"] == "interrupted" and bool(row.get("attempt")) and self.seconds > 0
                and self.requests > 0 and len(row["steps"]) == row["toolCalls"])

    def public(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Permission:
    """A receipt belongs to a single reviewed action and revision of the session."""

    stamp: str

    def accepts(self, stamp, approved) -> bool:
        return approved is True and isinstance(stamp, str) and stamp == self.stamp


def uncertain(row: dict) -> bool:
    """An unacknowledged provider turn may have been billed, even across failed restarts."""
    for event in reversed(row["events"]):
        if event["kind"] not in ("interrupted", "resumed"):
            return event["kind"] == "turn_started"
    return False


def resume(row: dict) -> dict:
    if row["state"] != "interrupted":
        raise ValueError("Only interrupted sessions can continue")
    events = list(row["events"])
    Event("resumed", row["requests"]).record(events)
    return dict(row, state="running", reason="Resuming investigation", events=events, attempt=row["attempt"] + 1)


def activity(row: dict, after: int) -> dict:
    events = row.get("events", [])
    if type(after) is not int or not 0 <= after <= len(events):
        raise ValueError("Invalid session cursor")
    return dict(id=row["id"], state=row["state"], cursor=len(events), events=events[after:])
