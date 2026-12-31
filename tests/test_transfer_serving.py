import json

import pytest

from examples.transfer import serving


@pytest.fixture
def recording():
    return json.loads((serving.HERE / "results.json").read_text(encoding="utf-8"))


def test_catalog_selection_changes_the_first_booking_trial():
    report = serving.replay()
    assert report["plan"]["cold"] == ["cache-16", "cache-32"]
    assert report["plan"]["transfer"] == ["cache-32", "cache-16"]
    cold, transfer = report["cold"], report["transfer"]
    assert cold["baseline"] == transfer["baseline"]
    assert cold["validation"]["baseline"] == transfer["validation"]["baseline"]
    for arm, name in ((cold, "cache-16"), (transfer, "cache-32")):
        assert arm["budget"] == len(arm["history"]) == 1
        assert arm["selected"] == arm["validation"]["name"] == name
        assert arm["decision"] == "review"
        metrics = arm["validation"]["metrics"]
        assert metrics["total"] == metrics["correct"] == metrics["sameTokens"] == 24
        assert metrics["p95TtftMs"] <= arm["validation"]["baseline"]["p95TtftMs"]
    a, b = cold["validation"]["metrics"], transfer["validation"]["metrics"]
    assert b["medianTtftMs"] < a["medianTtftMs"]
    assert b["cacheBuildMs"] > a["cacheBuildMs"] > 0


def test_source_prompts_and_validation_are_unnecessary(monkeypatch, tmp_path):
    source = json.loads(serving.SOURCE.read_text(encoding="utf-8"))["report"]
    del source["validation"]
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"report": source}), encoding="utf-8")
    monkeypatch.setattr(serving, "SOURCE", path)
    assert serving.replay()["plan"]["transfer"][0] == "cache-32"


def test_only_development_winners_reach_one_shared_check(recording):
    calls = []
    recording["development"][0]["cache-16"]["tokens"][0] += 1

    def collect(items, names):
        split = ("development", "validation")[len(calls)]
        calls.append(names)
        return [
            {**item, **{name: row[name] for name in names}}
            for item, row in zip(items, recording[split], strict=True)
        ]

    report = serving.evaluate({"cacheBuildMs": recording["cacheBuildMs"]}, collect)
    assert calls == [("fresh", "cache-16", "cache-32"), ("fresh", "cache-32")]
    assert report["cold"]["decision"] == "keep_baseline"
    assert report["transfer"]["decision"] == "review"


def test_validation_failure_cannot_change_order_or_trigger_fallback(recording):
    # Four slow requests reach nearest-rank p95 without spoiling the median.
    rows = recording["validation"]
    rows[0]["cache-32"]["ms"] = [1000] * 3
    rows[1]["cache-32"]["ms"][0] = 1000
    report = serving.evaluate(recording)
    assert report["plan"] == recording["report"]["plan"]
    assert report["cold"] == recording["report"]["cold"]
    assert report["transfer"]["decision"] == "blocked"
    assert report["transfer"]["selected"] == "cache-32"
    assert report["transfer"]["reasons"] == ["p95TtftMs exceeded percentage allowance"]


def test_replay_rejects_stale_evidence(recording, tmp_path):
    recording["validation"][0]["cache-32"]["answer"] = "wrong"
    path = tmp_path / "rerun.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    with pytest.raises(ValueError, match="computed report"):
        serving.replay(path)
