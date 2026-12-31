import pytest

from examples.improvement import recordings


def test_more_steps_lower_loss_but_lose_seven_tickets():
    report = recordings.training()
    (trial,) = report["history"]
    before, after = report["baseline"], trial["metrics"]
    assert (before["maxSteps"], after["maxSteps"]) == (12, 24)
    assert after["loss"] < before["loss"]
    assert (before["correct"], after["correct"], after["total"]) == (62, 64, 80)
    assert len(trial["fixed"]) == 9
    assert set(trial["regressed"]) == {"25", "34", "38", "48", "51", "57", "58"}
    assert not trial["accepted"] and report["selected"] is None
    assert report["decision"] == "keep_baseline"


def test_training_rejects_inconsistent_saved_comparison(monkeypatch):
    data = recordings._load("post-training/banking77")
    data["cases"][24]["after"] = data["cases"][24]["expected"]
    monkeypatch.setattr(recordings, "_load", lambda folder: data)
    with pytest.raises(ValueError, match="outcome"):
        recordings.training()


def test_warm_cache_preserves_every_answer_and_token():
    report = recordings.inference()
    (trial,) = report["history"]
    before, after = report["baseline"], trial["metrics"]
    assert (before["medianTtftMs"], after["medianTtftMs"]) == (142.135, 13.008)
    assert (before["cacheBuildMs"], after["cacheBuildMs"]) == (0, 141.918)
    assert (
        before["correct"]
        == after["correct"]
        == after["sameTokens"]
        == after["total"]
        == 24
    )
    assert trial["accepted"] and report["selected"] == "prefix-cache"
    assert report["decision"] == "needs_validation"


@pytest.fixture
def cache(monkeypatch):
    data = recordings._load("inference/prefix-cache")
    monkeypatch.setattr(recordings, "_load", lambda folder: data)
    return data


@pytest.mark.parametrize(
    "field", ["reuse_ids", "full_answer", "reuse_answer", "reuse_ms"]
)
def test_raw_evidence_can_overrule_saved_cache_summary(cache, field):
    if field == "reuse_ms":
        for row in cache["rows"]:
            row[field] = row["full_ms"]
    else:
        cache["rows"][0][field] = [99] if field == "reuse_ids" else "incorrect"
    report = recordings.inference()
    assert not report["history"][0]["accepted"]
    assert report["decision"] == "keep_baseline"


@pytest.mark.parametrize(
    "field, bad",
    [
        ("full_ms", [1, 2]),
        ("reuse_ms", [1, 2, float("nan")]),
        ("reuse_ids", []),
        ("reuse_answer", None),
    ],
)
def test_incomplete_cache_evidence_cannot_qualify(cache, field, bad):
    cache["rows"][0][field] = bad
    with pytest.raises(ValueError):
        recordings.inference()
