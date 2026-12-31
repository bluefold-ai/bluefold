"""Replay a selective reranking policy on recorded predictions."""

import json

from yoomi import routing

from .engine import Problem
from .engine.api import call
from .goal_experiments import _load


@call
def route_example():
    """Synthetic support requests with a recorded score margin for each fast prediction."""

    def row(id, message, expected, fast, reranked, margin):
        return dict(id=id, input=message, expected=expected, fast=fast, reranked=reranked,
                    signals={"margin": margin}, cost=0.02, required=id in {"d4", "v1"})

    data = dict(
        example=True,
        development=[
            row("d1", "I paid for this twice", "billing", "orders", "billing", 0.2),
            row("d2", "Track my order", "orders", "orders", "billing", 0.8),
            row("d3", "My login code expired", "access", "orders", "access", 0.2),
            row("d4", "Email my receipt", "billing", "billing", "billing", 0.8),
            row("d5", "Change the delivery date", "orders", "billing", "orders", 0.2),
            row("d6", "Reset my password", "access", "access", "orders", 0.8),
            row("d7", "Why did my renewal cost more?", "billing", "billing", "billing", 0.2),
            row("d8", "Where is my parcel?", "orders", "orders", "orders", 0.8),
        ],
        validation=[
            row("v1", "My account is locked", "access", "billing", "access", 0.2),
            row("v2", "Cancel my order", "orders", "orders", "billing", 0.8),
            row("v3", "I need a copy of the invoice", "billing", "orders", "billing", 0.2),
            row("v4", "I forgot my PIN", "access", "access", "access", 0.8),
        ],
    )
    return dict(data=json.dumps(data, indent=2), maxCallPct=50)


@call
def run_routing(data, maxCallPct=50):
    """Select a policy on development cases and check it once on independent cases."""
    payload = _load(data)
    if not isinstance(payload, dict) or payload.keys() - {"development", "regression", "validation", "example"}:
        raise Problem("Use one routing object with the fields shown in the example.")
    example = payload.get("example", False)
    if type(example) is not bool:
        raise Problem("Use a boolean example flag.")
    development, validation = payload.get("development"), payload.get("validation", [])
    regression = payload.get("regression", [])
    if (not isinstance(development, list) or not development or not isinstance(validation, list)
            or not isinstance(regression, list) or len(development) + len(regression) + len(validation) > 5000):
        raise Problem("Provide development cases and optional regression and validation cases, up to 5,000 in total.")
    report = routing.run(development, regression=(lambda: regression) if regression else None,
                         validation=(lambda: validation) if validation else None, max_call_pct=maxCallPct)
    return {**report, "example": example}
