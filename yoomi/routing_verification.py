"""Learn how much support a replacement needs after the model was called."""

from dataclasses import dataclass

from bluefold.engine import Problem

from .improvement import _finite

SCHEMA = "yoomi-rerank-verified-v1"


@dataclass(frozen=True)
class Reranked:
    """A proposed answer and its score advantage over the fast answer."""

    response: str
    advantage: int | float | None = None


def validate(advantage):
    if advantage is not None and not _finite(advantage):
        raise Problem("Use a finite reranking advantage or omit it.")


def learn(rows):
    # Highest floor preserving every supported correction on development.
    # Missing scores and ties never justify changing a prediction.
    return min(
        (
            r["advantage"]
            for r in rows
            if r["fast"] != r["expected"] == r["reranked"]
            and (r.get("advantage") or 0) > 0
        ),
        default=None,
    )


def unpack(policy):
    if not isinstance(policy, dict) or policy.get("schema") != SCHEMA:
        return policy, None
    if (
        policy.keys() != {"schema", "route", "threshold"}
        or not _finite(policy["threshold"])
        or policy["threshold"] <= 0
        or not isinstance(policy["route"], dict)
        or policy["route"].get("schema") == SCHEMA
    ):
        raise Problem("Choose an exported Yoomi verified policy.")
    return policy["route"], policy["threshold"]


def decision(original, replacement, advantage, threshold):
    if original == replacement:
        return "unchanged"
    if advantage is None:
        return "missing"
    return (
        "accepted" if threshold is not None and advantage >= threshold else "rejected"
    )


def checked(rows, threshold):
    # Only the outcome used for fitting changes. Keep the original pre-call
    # signals and the charge for every dispatch, including rejected proposals.
    for r in rows:
        state = decision(r["fast"], r["reranked"], r.get("advantage"), threshold)
        yield r if state in ("accepted", "unchanged") else dict(r, reranked=r["fast"])


def summary():
    return dict(
        beforeCorrect=0, accepted=[], rejected=[], protected=[], missed=[], missing=[]
    )


def record(summary, row, called, threshold):
    """Audit the same calls before and after review. Return the final label."""
    fast, proposed, expected = row["fast"], row["reranked"], row["expected"]
    summary["beforeCorrect"] += (proposed if called else fast) == expected
    if not called or proposed == fast:
        return fast
    state = decision(fast, proposed, row.get("advantage"), threshold)
    key = row["id"]
    if state == "accepted":
        summary["accepted"].append(key)
        return proposed
    summary["rejected"].append(key)
    if state == "missing":
        summary["missing"].append(key)
    if fast == expected:
        summary["protected"].append(key)
    elif proposed == expected:
        summary["missed"].append(key)
    return fast
