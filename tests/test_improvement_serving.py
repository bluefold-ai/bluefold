import json

import pytest

from examples.improvement import serving


def test_only_winner_is_validated_once():
    calls = []

    def collect(items, names):
        calls.append(names)
        latency = {"fresh": 30, "cache-16": 10, "cache-32": 15}
        return [
            {
                **item,
                **{
                    name: dict(
                        tokens=[1, 2, 3],
                        answer=item["expected"],
                        ms=[latency[name]] * 3,
                    )
                    for name in names
                },
            }
            for item in items
        ]

    data = {"cacheBuildMs": {"cache-16": 9, "cache-32": 15}}
    report = serving.evaluate(data, collect)
    assert calls == [("fresh", "cache-16", "cache-32"), ("fresh", "cache-16")]
    assert report["selected"] == "cache-16" and report["decision"] == "review"
    assert (
        len(
            {
                row["prompt"]
                for part in ("development", "validation")
                for row in data[part]
            }
        )
        == 48
    )


@pytest.fixture
def recording():
    return json.loads((serving.HERE / "results.json").read_text(encoding="utf-8"))


def test_replay_recomputes_report():
    report = serving.replay(serving.HERE / "results.json")
    assert report["decision"] == "review" and report["selected"] == "cache-32"
    assert len(report["history"]) == 2
    held = report["validation"]
    assert held["baseline"]["correct"] == held["metrics"]["correct"] == 24
    assert held["metrics"]["sameTokens"] == 24
    assert held["metrics"]["medianTtftMs"] < held["baseline"]["medianTtftMs"]
    assert held["metrics"]["p95TtftMs"] <= held["baseline"]["p95TtftMs"]


@pytest.mark.parametrize("field", ["answer", "tokens", "ms"])
def test_validation_guards_can_block_a_faster_winner(recording, field):
    first = recording["validation"][0]["cache-32"]
    if field == "answer":
        first["answer"] = "wrong"
    elif field == "tokens":
        first["tokens"][-1] += 1
    else:
        # Four outliers out of 72 affect nearest-rank p95 but leave the median fast.
        first["ms"] = [10000] * 3
        recording["validation"][1]["cache-32"]["ms"][0] = 10000
    report = serving.evaluate(recording)
    assert report["decision"] == "blocked"
    assert report["selected"] == "cache-32"
    assert "No strict improvement" not in report["reasons"]


@pytest.mark.parametrize(
    "bad", ["prompt", "expected", "missing", "arm", "time", "build"]
)
def test_unpaired_or_incomplete_evidence_is_rejected(recording, bad):
    rows = recording["validation"]
    if bad in ("prompt", "expected"):
        rows[0][bad] = rows[1][bad]
    elif bad == "missing":
        rows.pop()
    elif bad == "arm":
        rows[0]["cache-16"] = rows[0]["fresh"]
    elif bad == "time":
        rows[0]["fresh"]["ms"][0] = float("nan")
    else:
        recording["cacheBuildMs"]["cache-16"] = 0
    with pytest.raises(ValueError):
        serving.evaluate(recording)


def test_replay_rejects_a_stale_report(recording, tmp_path):
    path = tmp_path / "rerun.json"
    recording["report"]["validation"]["metrics"]["medianTtftMs"] = 1
    path.write_text(json.dumps(recording), encoding="utf-8")
    with pytest.raises(ValueError, match="computed report"):
        serving.replay(path)
