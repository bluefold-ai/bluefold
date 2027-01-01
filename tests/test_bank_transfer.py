"""Offline Banking77 adapter checks with generated fixtures only."""

import csv
import hashlib
import json
from collections import Counter

import pytest

from examples.improvement import bank_transfer as bank


def _write(root, monkeypatch, name, cases):
    path = root / name
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "category"])
        writer.writerows(cases)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(bank.SHA256, name, digest)


def _training():
    return [
        (f"private, number {i}", "first" if i < 10 else "second") for i in range(15)
    ]


def test_stable_stratification_without_test_file(tmp_path, monkeypatch):
    rows = _training()
    _write(tmp_path, monkeypatch, "train.csv", rows)
    splits = bank.load(tmp_path)
    assert not splits["test"]
    assert bank.counts(splits)["training"]["total"] == 12
    assert Counter(r["expected"] for r in splits["development"]) == {
        "first": 2,
        "second": 1,
    }
    assert "private" not in json.dumps(bank.counts(splits))
    _write(tmp_path, monkeypatch, "train.csv", reversed(rows))
    assert bank.load(tmp_path) == splits


def test_drop_normalized_duplicates_and_all_members_of_conflicts(tmp_path, monkeypatch):
    train = _training() + [
        ("PRIVATE — NUMBER 0?", "first"),
        ("conflict", "first"),
        ("Conflict!", "second"),
        ("conflict", "first"),
    ]
    _write(tmp_path, monkeypatch, "train.csv", train)
    before = bank.load(tmp_path)
    prior = before["training"] + before["development"]
    assert len(prior) == 15
    assert {r["input"] for r in prior} == {text for text, _ in _training()}
    test = [(r["input"].upper() + "?", "second") for r in prior] + [
        ("ＣＯＮＦＬＩＣＴ", "first"),
        ("fresh one", "first"),
        ("ＦＲＥＳＨ, one", "first"),
        ("new issue", "second"),
        ("disputed", "first"),
        ("DISPUTED", "second"),
    ]
    _write(tmp_path, monkeypatch, "test.csv", test)
    after = bank.load(tmp_path, include_test=True)
    assert dict(after, test=[]) == before
    assert sorted(row["input"] for row in after["test"]) == ["fresh one", "new issue"]
    rows = prior + after["test"]
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r.keys() == {"id", "input", "expected"} for r in rows)


def test_hashes_checked_only_when_needed(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, "train.csv", _training())
    (tmp_path / "test.csv").write_bytes(b"changed")
    assert bank.load(tmp_path)["test"] == []
    with pytest.raises(ValueError, match="boolean"):
        bank.load(tmp_path, include_test="false")
    with pytest.raises(ValueError, match="test.csv"):
        bank.load(tmp_path, include_test=True)
    (tmp_path / "train.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="train.csv"):
        bank.load(tmp_path)


def test_missing_intent_after_deduplication_is_not_silently_ignored(
    tmp_path, monkeypatch
):
    _write(tmp_path, monkeypatch, "train.csv", _training())
    _write(
        tmp_path,
        monkeypatch,
        "test.csv",
        [("new issue", "first"), ("PRIVATE NUMBER 2", "second")],
    )
    with pytest.raises(ValueError, match="same Banking77 intents"):
        bank.load(tmp_path, include_test=True)
