import json
from collections import Counter

import pytest

from examples.transfer import training as t


def test_sampling_keeps_official_splits_disjoint_and_balanced():
    data = {
        part: [(f"{part} {label} {i}", label) for label in t.LABELS for i in range(n)]
        for part, n in (("train", 100), ("val", 20), ("test", 30))
    }
    seen = set()
    train = t.split(data, "train", seen)
    assert len(train) == 320 and train == t.split(data, "train", set())
    dev = t.split(data, "val", seen)
    assert Counter(row["response"] for row in dev) == dict.fromkeys(t.LABELS, 20)
    test = t.split(data, "test", seen.copy())
    assert len(test) == 80 and all(row["id"].startswith("test-") for row in test)
    # Shared text across labels and splits is still a duplicate.
    data["test"][:11] = [("VAL-weather.0", "calendar")] * 11
    with pytest.raises(ValueError, match="distinct"):
        t.split(data, "test", seen)


def test_unpinned_data_cannot_start_training(tmp_path):
    path = tmp_path / "data_full.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        t.run(path, tmp_path / "project")


def test_only_development_winner_is_checked_against_unchanged_reference():
    calls = []

    def evaluate(part, steps):
        calls.append((part, steps))
        return [
            dict(
                id=f"{part}-{i:02}",
                expected=label,
                label=label if i <= steps else None,
                tokens=3 if steps == 12 else 2,
                capped=part == "test" and steps == 9 and i == 1,
            )
            for i, label in enumerate(list(t.LABELS) * 20, 1)
        ]

    report = t.search(evaluate)
    assert calls == [("dev", 6), ("dev", 12), ("dev", 9), ("test", 6), ("test", 9)]
    assert report["cold"]["decision"] == "keep_baseline"
    assert report["transfer"]["decision"] == "blocked"
    assert report["transfer"]["validation"]["regressed"] == ["test-01"]


def test_three_live_fits_rescore_without_held_out_requests():
    report = t.replay()
    assert report["plan"]["cold"] == ["12", "9"]
    assert report["plan"]["transfer"] == ["9", "12"]
    assert report["plan"]["evidence"]["12"]["rejected"] == 1
    assert report["plan"]["evidence"]["9"]["projects"] == 0
    for arm, steps, hits, fixed, lost in [
        ("cold", 12, 15, 14, 28),
        ("transfer", 9, 18, 16, 27),
    ]:
        result = report[arm]
        (trial,) = result["history"]
        assert result["budget"] == 1
        assert result["baseline"]["correct"] == 29
        assert trial["metrics"]["steps"] == steps
        assert trial["metrics"]["correct"] == hits
        assert trial["metrics"]["tokens"] == result["baseline"]["tokens"] == 160
        assert (len(trial["fixed"]), len(trial["lost"])) == (fixed, lost)
        assert result["decision"] == "keep_baseline" and result["validation"] is None


@pytest.mark.parametrize("bad", ["label", "order", "prompt", "plan", "test"])
def test_replay_rejects_unexpected_data_and_tampering(tmp_path, bad):
    data = json.loads((t.HERE / "results.json").read_text())
    rows = data["evidence"]["dev-9"]
    if bad == "label":
        rows[0]["label"] = "CARD"
    elif bad == "order":
        data["report"]["plan"]["transfer"].reverse()
    elif bad == "prompt":
        rows[0]["prompt"] = "unexpected raw question"
    elif bad == "plan":
        data["planSha256"] = "0" * 64
    else:
        data["evidence"]["test-6"] = []
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        t.replay(path)
