"""Data distribution comparisons and aggregate-only agent review."""

import json

import pytest

from bluefold import api, training_distribution
from bluefold.engine import Problem

from .conftest import write


def test_sft_character_bands_and_gap(place):
    lengths = (64, 65, 256, 257, 1024, 1025, 4096, 4097)
    write(place / "train.jsonl", [dict(prompt="✓" * n, response="short") for n in lengths])
    write(place / "practice.jsonl", [dict(prompt="new", response="x" * 8000)])
    result = api.training_data_audit("train.jsonl", "practice.jsonl", method="auto")
    assert result["ready"]
    dist = result["distribution"]
    assert dist["edges"] == [64, 256, 1024, 4096]
    assert dist["train"]["prompt"] == dict(count=8, median=640.5, p95=4097, longest=4097, bands=[1, 2, 2, 2, 1])
    assert dist["gaps"] == {"prompt": .875, "answer": 1}
    assert "preference" not in dist["train"] and "rejected" not in dist["practice"]


@pytest.fixture
def files(place):
    paths = dict(train="PRIVATE_train.jsonl", practice="practice.jsonl", test="test.jsonl", method="dpo")
    write(place / paths["train"], [
        dict(prompt="PRIVATE request", chosen="THE CAT", rejected="the cat"),
        dict(prompt="second", chosen="short", rejected="the longer answer"),
        dict(prompt="third", chosen="x" * 4097, rejected="x" * 4096),
    ])
    write(place / paths["practice"], [dict(prompt="new", chosen="good", rejected="bad")])
    write(place / paths["test"], [dict(prompt="held out", response="PRIVATE answer")])
    return paths


def test_dpo_profile_ignores_test_and_bounds_overlap(files):
    report = api.training_data_audit(**files)
    assert report["ready"]
    dist = report["distribution"]
    assert dist["train"]["preference"] == dict(longer=1, shorter=1, equal=1, similar=1, checked=2, rows=[1])
    assert dist["practice"]["preference"]["similar"] == 0
    assert dist["gaps"]["rejected"] == pytest.approx(1 / 3)
    other = api.training_data_audit(**{**files, "test": None})
    assert other["distribution"] == dist
    assert other["dataReview"]["message"] == report["dataReview"]["message"]
    assert other["dataReview"]["stamp"] != report["dataReview"]["stamp"]
    assert "test" not in dist and "PRIVATE" not in json.dumps(report)


def test_limit_overlap_cost_without_truncating_lengths(files, place, monkeypatch):
    monkeypatch.setattr(training_distribution, "_MAX_CHARS", 7 * 6)
    write(place / files["train"], [dict(prompt=str(i), chosen="abc", rejected="ABC") for i in range(10)])
    dist = api.training_data_audit(**files)["distribution"]
    assert dist["train"]["preference"] == dict(longer=0, shorter=0, equal=10, similar=7, checked=7, rows=[1, 2, 3, 4, 5])
    assert dist["train"]["answer"]["count"] == 10


def test_review_consent_and_approved_aggregates_only(files, planner):
    preview = api.training_data_audit(**files)["dataReview"]
    args = dict(**files, project=".", agent="planner", stamp=preview["stamp"])
    for approved in (False, "true", 1):
        with pytest.raises(Problem, match="Review"):
            api.review_training_data(**args, approved=approved)
    assert not planner.prompts()
    response = dict(observation="Small practice sample.", inspection="Check the flagged pairs.",
                    experiment="Match answer lengths.", check="Reject new regressions.")
    planner.plan(response)
    assert api.review_training_data(**args, approved=True) == response
    prompt, = planner.prompts()
    assert preview["message"] in prompt
    assert all(key not in prompt for key in ("PRIVATE", "the cat", "held out", "practice.jsonl", '"rows"', '"test"'))
    assert json.loads(preview["message"].split("\n\n", 1)[1])["train"]["preference"]["similar"] == 1


@pytest.mark.parametrize("split", ["train", "practice", "test"])
def test_recompute_before_review_even_when_distribution_unchanged(files, place, planner, split):
    preview = api.training_data_audit(**files)["dataReview"]
    path = place / files[split]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(Problem, match="changed"):
        api.review_training_data(**files, project=".", agent="planner", stamp=preview["stamp"], approved=True)
    path.write_text("invalid")
    report = api.training_data_audit(**files)
    assert not report["ready"] and report["distribution"] is None and "dataReview" not in report
    assert not planner.prompts()
