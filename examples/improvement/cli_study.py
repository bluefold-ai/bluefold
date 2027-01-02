"""Replay staged decisions on archived CLI Assistant predictions without inference."""

import argparse
import json
import re
from pathlib import Path

from bluefold.engine import Problem
from yoomi import evaluation_audit, experiment, study_cost
from yoomi.improvement import Goal
from yoomi.study import Study

from .assistant import training_cases

# These check exact command matching. They cannot verify the reference labels.
_CONTROLS = (("watch", "watch", True), ("run", "watch", False))


def _sections(path):
    """Decode only the requested leading arrays of the original shared archive."""
    raw = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    pos = 0
    for prefix in (r'\{\s*"development"', r',\s*"regression"'):
        start = re.compile(rf"\s*{prefix}\s*:\s*").match(raw, pos)
        if not start:
            raise Problem(
                "Use the original archive with development first, followed by regression."
            )
        rows, pos = decoder.raw_decode(raw, start.end())
        if not isinstance(rows, list) or not rows:
            raise Problem("Each replay split needs recorded requests.")
        yield rows


def _cases(rows):
    return [
        experiment.Case(
            r["id"],
            r["input"],
            r["expected"],
            r["required"] or r["fast"] == r["expected"],
        )
        for r in rows
    ]


def _forbidden():
    raise Problem("The archived validation set must remain closed.")


def _summary(report):
    # Omit split fingerprints and raw predictions. Times measure replay only.
    return dict(
        decision=report["decision"],
        selected=report["selected"],
        validation=report["validation"],
        total=report["baseline"]["total"],
        before=report["baseline"]["correct"],
        after=report["progress"]["development"]["value"],
        study=report["study"],
    )


def _route(rows):
    arms = {k: {r["id"]: r[k] for r in rows} for k in ("fast", "reranked")}
    # Always reranking already reaches the recorded ceiling on this split.
    answers = {r["input"]: r["reranked"] for r in rows}
    builds = 0

    def build():
        nonlocal builds
        builds += 1
        return {r["input"]: r["fast"] for r in rows}.__getitem__

    report = experiment.run(
        answers.__getitem__,
        {"route": build},
        goal=Goal(metric="correct"),
        development=_cases(rows),
        validation=_forbidden,
        budget=1,
        study=Study(
            area="inference", arms=arms, route_only=("route",), controls=_CONTROLS
        ),
    )
    if builds or not report["study"]["skipped"]:
        raise Problem("Expected the routing ceiling to prevent this trial.")
    return dict(_summary(report), builderCalls=builds, baseline="always rerank")


def _specialist(rows, sections):
    before = {r["input"]: r["baseline"] for r in rows}
    after = {r["input"]: r["response"] for r in rows}
    counts = {}

    def regression():
        # The winning development method is frozen before this loader runs.
        known = next(sections)
        before.update({r["input"]: r["baseline"] for r in known})
        after.update({r["input"]: r["response"] for r in known})
        cases = _cases(known)
        counts.update(
            total=len(cases),
            before=sum(before[r.input] == r.expected for r in cases),
            after=sum(after[r.input] == r.expected for r in cases),
            requiredFailed=sum(
                r.required and after[r.input] != r.expected for r in cases
            ),
        )
        return cases

    report = experiment.run(
        before.__getitem__,
        {"P31": lambda: after.__getitem__},
        goal=Goal(metric="correct"),
        development=_cases(rows),
        validation=_forbidden,
        budget=1,
        study=Study(area="training", regression=regression, controls=_CONTROLS),
    )
    if report["decision"] != "blocked" or not counts:
        raise Problem("Expected historical checks to veto the P31 candidate.")
    return dict(_summary(report), baseline="P28", regression=counts)


def replay(root: Path):
    routes = next(_sections(root / "p23/recordings.json"))
    sections = _sections(root / "p31/measurements.json")
    dev = next(sections)
    if experiment._development_key(_cases(routes)) != experiment._development_key(
        _cases(dev)
    ):
        raise Problem(
            "Use the same development inputs and grading references for both replays."
        )
    train = training_cases(include_validation=False)["training"]
    extra = json.loads((root / "p31/screened.json").read_text(encoding="utf-8"))[
        "examples"
    ]
    audit = evaluation_audit.audit(train, dev)
    generated = evaluation_audit.audit(extra, dev)
    p23 = _route(routes)
    p31 = _specialist(dev, sections)
    return dict(
        mode="Archived prediction replay. Timing and counts refer to local lookups, without model inference.",
        validation="The shared archives also contain validation arrays. Both loaders stayed closed and no validation rows were decoded.",
        audit=dict(
            audit,
            trainingRows=len(train),
            developmentRows=len(dev),
            generatedRows=len(extra),
            generatedLabelMentions=generated["trainingLabelMentions"],
        ),
        p23=p23,
        p31=p31,
        efficiency=study_cost.aggregate(r["study"]["efficiency"] for r in [p23, p31]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dist"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(replay(args.root), ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
