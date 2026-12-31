"""A replay must validate the acceptance decision as well as the saved answers."""

from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.mark.parametrize(
    "changed", ["gain", "score", "reason", "decision", "latency", "lost"]
)
def test_stale_acceptance_is_rejected(monkeypatch, changed):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import intent_loop as study

    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    report = study.p9.p6.load(study.DATA, "report.json")
    _, rows, _, _, _ = study.inputs()
    regular = study.checked(study.DATA / "fresh.json", study.FRESH)
    dev = report["live"]["dev"]
    answers = [
        r["response"] if r["id"] in dev["remaining"] else r["expected"] for r in rows
    ]
    args = (report, selection, regular, rows, answers, report["challenge"]["reasons"])
    study.verify_decision(*args)
    fresh = report["live"]["fresh"]
    if changed == "gain":
        report["vsRefit"]["cvGain"] += 1
    elif changed == "score":
        fresh["after"] += 1
    elif changed == "reason":
        report["reasons"].remove("quality_gate")
    elif changed == "decision":
        report["decision"] = "review"
    elif changed == "latency":
        fresh["timing"]["after"]["p95Ms"] = 0.026
    else:
        dev["regressed"].append("HARD-001")
    with pytest.raises(ValueError, match="scores|decision"):
        study.verify_decision(*args)
