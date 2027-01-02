"""Replay a selective reranking policy on recorded predictions."""

import json

from yoomi import routing

from . import project_reports
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .goal_experiments import _load


@call
def route_example():
    """Synthetic support requests with pre-call margins and post-call score differences."""

    def row(id, message, expected, fast, reranked, margin, advantage):
        return dict(id=id, input=message, expected=expected, fast=fast, reranked=reranked,
                    signals={"margin": margin}, advantage=advantage, cost=0.02, required=id in {"d4", "v1"})

    data = dict(
        example=True,
        development=[
            row("d1", "I paid for this twice", "billing", "orders", "billing", 0.2, 1),
            row("d2", "Track my order", "orders", "orders", "billing", 0.8, 0.1),
            row("d3", "My login code expired", "access", "orders", "access", 0.2, 1),
            row("d4", "Email my receipt", "billing", "billing", "billing", 0.8, 0),
            row("d5", "Change the delivery date", "orders", "billing", "orders", 0.2, 1),
            row("d6", "Reset my password", "access", "access", "orders", 0.8, 0.1),
            row("d7", "Why did my renewal cost more?", "billing", "billing", "billing", 0.2, 0),
            row("d8", "Where is my parcel?", "orders", "orders", "orders", 0.8, 0),
        ],
        validation=[
            row("v1", "My account is locked", "access", "billing", "access", 0.2, 1),
            row("v2", "Cancel my order", "orders", "orders", "billing", 0.8, 0.1),
            row("v3", "I need a copy of the invoice", "billing", "orders", "billing", 0.2, 1),
            row("v4", "I forgot my PIN", "access", "access", "access", 0.8, 0),
        ],
    )
    return dict(data=json.dumps(data, indent=2), maxCallPct=50)


@call
def run_routing(data, maxCallPct=50, strategy="rules", lossWeight=2, costWeight=0, verify=False,
                reliability=False, recall=False, maxExtraCostPct=25, maxP95Ms=None, project=None, save=False):
    """Replay routing, candidate expansion and answer verification locally."""
    payload = _load(data)
    if not isinstance(payload, dict) or payload.keys() - {"development", "regression", "validation", "evidence", "example"}:
        raise Problem("Use one routing object with the fields shown in the example.")
    example = payload.get("example", False)
    if type(example) is not bool:
        raise Problem("Use a boolean example flag.")
    project_reports.check_save(project, save, example)
    if "evidence" in payload and strategy not in ("gain", "joint"):
        raise Problem("Use the gain strategy to supply separate evidence.")
    development = payload.get("development")
    regression = payload.get("regression", [])
    validation = payload.get("validation", [])
    evidence = payload.get("evidence", [])
    groups = (development, regression, validation, evidence)
    if not development or not all(isinstance(rows, list) for rows in groups) or sum(map(len, groups)) > 5000:
        raise Problem("Provide development cases and up to 5,000 cases in total across all arrays.")
    # Joint search consults known cases even when it cannot select a winner.
    # Other strategies can stop before opening them.
    used = dict(development=development, evidence=evidence, validation=validation)

    def known():
        used["regression"] = regression
        return regression

    report = routing.run(
        development,
        regression=known if regression else None,
        validation=(lambda: validation) if validation else None,
        max_call_pct=maxCallPct,
        strategy=strategy,
        loss_weight=lossWeight,
        cost_weight=costWeight,
        evidence=payload.get("evidence"),
        verify=verify,
        reliability=reliability,
        recall=recall,
        max_extra_cost_pct=maxExtraCostPct,
        max_p95_ms=maxP95Ms,
    )
    report["example"] = example
    if save:
        item = project_reports.record(
            project, "routing", report, budget=maxCallPct, source_digest=digest(payload),
            splits=used,
        )
        if item:
            report["record"] = item
    return report
