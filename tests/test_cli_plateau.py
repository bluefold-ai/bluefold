"""Replay tiny CLI archives. No real holdouts, models or network needed."""

import json
import subprocess
import sys

import pytest

from bluefold.engine import Problem
from examples.improvement.cli_plateau import diagnose


@pytest.fixture
def archive(tmp_path):
    for n in range(23, 29):
        folder = tmp_path / f"p{n}"
        folder.mkdir()
        score = dict(
            total=1,
            correct=0,
            fastCorrect=0,
            rerankCorrect=0,
            requiredFailed=[],
            fixed=[],
            regressed=[],
            calls=0,
            cost=0,
        )
        report = dict(development=score)
        row = dict(
            id="a",
            input="private development",
            expected="b",
            fast="a",
            reranked="a",
            signals=dict(gap=1),
            required=False,
            cost=1,
        )
        records = dict(development=[row])
        if n >= 26:
            row.update(confidence=0.2)
        if n >= 27:
            row.update(candidates=["a"])
        alternative = dict(candidates=["a", "b"], cost=2, reranked="a")
        if n == 27:
            row.update(expanded=alternative)
        if n == 28:
            report.update(
                joint=dict(selected="compact", maxP95Ms=120),
                regression=score,
                validation=score,
            )
            variant = dict(alternative, elapsedMs=6)
            variants = dict(compact=variant, wide=variant, hybrid=variant)
            row.update(
                fastMs=1,
                elapsedMs=4,
                variants=variants,
                live=dict(
                    variant="compact", called=False, response="a", cost=0, elapsedMs=1
                ),
            )
            records.update(
                regression=[dict(row, id="r", input="private regression")],
                validation=[
                    dict(
                        row,
                        id="v",
                        input="private check",
                        variants=dict(variants, wide=dict(variant, reranked="b")),
                    )
                ],
            )
        times = dict(development=dict(routed=dict(calls=0, pairs=0, meanMs=1, p95Ms=1)))
        (folder / "cli.json").write_text(json.dumps(dict(report=report, timing=times)))
        (folder / "recordings.json").write_text(json.dumps(records))
    return tmp_path


def test_cli_plateau_archived_ceiling_is_separate_from_development(archive):
    output = archive / "p29" / "cli.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.improvement.cli_plateau",
            "--root",
            str(archive),
            "--output",
            str(output),
        ],
        check=True,
        timeout=30,
    )
    text = output.read_text()
    result = json.loads(text)
    assert "private" not in text
    assert result == diagnose(archive)
    assert len({r["fingerprint"] for r in result["rounds"]}) == 1
    dev = result["development"]
    assert dev["action"] == "escalate" and dev["staleRounds"] == 5
    assert dev["ceiling"] == 0 and dev["persistent"] == ["a"]
    assert dev["budget"]["trialCost"] == 1
    assert result["audits"]["regression"]["ceiling"] == 0
    assert result["audits"]["validation"]["recoverable"] == ["v"]
    path = archive / "p28" / "recordings.json"
    records = json.loads(path.read_text())
    records["validation"][0]["variants"]["wide"]["reranked"] = "a"
    path.write_text(json.dumps(records))
    after = diagnose(archive)
    assert after["audits"]["validation"]["ceiling"] == 0
    assert after["development"] == dev and after["rounds"] == result["rounds"]


@pytest.mark.parametrize(
    "round_id,file,path,value",
    [
        (23, "recordings", ("development", 0, "input"), "changed"),
        (24, "recordings", ("development", 0, "expected"), "other"),
        (25, "cli", ("report", "development", "fixed"), ["unknown"]),
        (26, "cli", ("report", "development", "correct"), 1),
        (27, "cli", ("timing", "development", "routed", "calls"), 1),
        (28, "recordings", ("development", 0, "live", "response"), "b"),
        (28, "recordings", ("regression", 0, "id"), "a"),
        (28, "cli", ("report", "validation", "rerankCorrect"), 1),
    ],
)
def test_changed_benchmark_or_mismatched_reports_fail_before_export(
    archive, round_id, file, path, value
):
    target = archive / f"p{round_id}" / f"{file}.json"
    doc = json.loads(target.read_text())
    key = doc
    for field in path[:-1]:
        key = key[field]
    key[path[-1]] = value
    target.write_text(json.dumps(doc))
    with pytest.raises(Problem):
        diagnose(archive)
