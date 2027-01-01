"""Prove that the two research gates work without opening any held-out rows."""

import json

import pytest

from bluefold.engine import Problem
from examples.improvement import cli_study


def _archive(root, *, mismatch=False):
    splits = []
    for i in range(20):
        row = dict(
            id=str(i),
            input=f"private request {i}",
            expected="watch",
            required=False,
            fast="run",
        )
        splits.append(dict(row, reranked="watch" if i else "run"))
    dev = [dict(r, baseline=r["reranked"], response="watch") for r in splits]
    if mismatch:
        dev[0]["expected"] = "other"
    regression = [
        dict(
            id=f"known-{i}",
            input=f"past request {i}",
            expected="watch",
            fast="run",
            required=i == 0,
            baseline="run" if i else "watch",
            response="watch" if i else "run",
        )
        for i in range(3)
    ]
    for name, sections in [
        ("p23/recordings.json", dict(development=splits)),
        ("p31/measurements.json", dict(development=dev, regression=regression)),
    ]:
        path = root / name
        path.parent.mkdir()
        # Decoding the whole recording or opening the next array will fail.
        path.write_text(
            json.dumps(sections)[:-1] + ', "validation": DO_NOT_PARSE}',
            encoding="utf-8",
        )
    (root / "p31/screened.json").write_text(
        json.dumps(dict(examples=[dict(input="Watch more", expected="watch")])),
        encoding="utf-8",
    )


def test_replay_skips_exhausted_route_and_vetoes_regressions_after_full_development(
    tmp_path,
):
    _archive(tmp_path)
    report = cli_study.replay(tmp_path)
    assert "private request" not in json.dumps(report)
    assert report["audit"]["generatedLabelMentions"] == 1
    first, last = report["p23"], report["p31"]
    assert first["builderCalls"] == 0
    assert first["study"]["opportunity"]["ceiling"] == first["before"] == 19
    assert first["study"]["skipped"][0]["name"] == "route"
    assert first["validation"] is last["validation"] is None
    assert last["study"]["grader"]["status"] == "passed"
    assert last["before"] == 19 and last["after"] == 20
    assert last["study"]["trials"][0]["expanded"]
    assert last["regression"] == dict(total=3, before=1, after=2, requiredFailed=1)
    assert last["decision"] == "blocked"
    assert last["study"]["verification"]["lost"] == 1
    assert report["efficiency"]["predictions"] == 20 + 2 * 20 + 2 * 3
    assert report["efficiency"]["costPerImprovement"] is None


def test_replay_rejects_changed_questions_or_grading_references(tmp_path):
    _archive(tmp_path, mismatch=True)
    with pytest.raises(Problem, match="same development"):
        cli_study.replay(tmp_path)
