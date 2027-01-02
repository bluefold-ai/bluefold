"""Use only the approved projection of each completed read in a subsequent turn."""

from dataclasses import dataclass

from ..agent import Call, Context, Registry


@dataclass(frozen=True, slots=True)
class Observation:
    key: str
    public: dict
    summary: str
    data: dict


def restore(row: dict, context: Context, registry: Registry, decode) -> str | None:
    """Consume previously used handles without invoking their tools or the provider."""
    for step in row["steps"]:
        argument, key, public = decode(step)
        registry.consume(Call(step["tool"], argument))
        context.observe(key, public)
    corrections = row["corrections"]
    if corrections and (not row["steps"] or corrections[-1]["request"] > row["steps"][-1]["request"]):
        return corrections[-1]["reason"]
    return None


def recall(row: dict) -> dict:
    """Local review only. No history is automatically added to a new session."""
    result = row["result"] or {}
    return dict(id=row["id"], question=row["question"], state=row["state"], startedAt=row["startedAt"],
                specialist=row.get("specialist"), reason=row["reason"], nextStep=result.get("nextStep"),
                verdict=result.get("verdict"), summary=result.get("summary"), limitations=result.get("limitations", []),
                evidence=[dict(id=s["id"], tool=s["tool"], summary=s["summary"]) for s in row["steps"]],
                corrections=[item["reason"] for item in row["corrections"]])
