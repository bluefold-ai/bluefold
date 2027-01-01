"""Check measured study costs with fixed clocks and no external services."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import study_cost


def run(monkeypatch, improved, wall, cpu, predictions, readings=None, unit="USD"):
    monkeypatch.setattr(study_cost, "perf_counter", iter([4, 4 + wall]).__next__)
    monkeypatch.setattr(study_cost, "process_time", iter([7, 7 + cpu]).__next__)
    options = (
        {}
        if readings is None
        else dict(cost_meter=iter(readings).__next__, cost_unit=unit)
    )
    return study_cost.Meter(**options).finish(
        improved=improved, predictions=predictions
    )


def test_all_attempts_count_toward_each_validated_improvement(monkeypatch):
    failure = run(monkeypatch, False, 18, 6, 7, [10, 12])
    assert failure["cost"] == 2
    for k in (
        "secondsPerImprovement",
        "cpuSecondsPerImprovement",
        "costPerImprovement",
    ):
        assert failure[k] is None
    assert study_cost.aggregate([failure]) == failure
    first = run(monkeypatch, True, 3, 1, 5, [12, 13])
    second = run(monkeypatch, True, 5, 3, 4, [13, 13])
    assert second["costPerImprovement"] == 0
    expected = dict(
        runs=3,
        validatedImprovements=2,
        wallSeconds=26,
        cpuSeconds=10,
        predictions=16,
        cost=3,
        costUnit="USD",
        secondsPerImprovement=13,
        cpuSecondsPerImprovement=5,
        costPerImprovement=1.5,
    )
    assert study_cost.aggregate(iter([failure, first, second])) == expected
    assert (
        study_cost.aggregate([study_cost.aggregate([failure, first]), second])
        == expected
    )


def test_no_meter_never_implies_zero_cost(monkeypatch):
    empty = study_cost.aggregate([])
    assert empty["runs"] == 0 and empty["secondsPerImprovement"] is None
    row = run(monkeypatch, True, 6, 1, 2)
    assert row["cost"] is row["costUnit"] is row["costPerImprovement"] is None
    assert study_cost.aggregate([row]) == row


@pytest.mark.parametrize(
    "readings",
    [[3], [3, 2], [3, float("nan")], [3, float("inf")], [3, True], [3, None]],
)
def test_missing_or_reset_end_reading_preserves_success(monkeypatch, readings):
    # A one-entry iterator simulates an exception on the second read.
    row = run(monkeypatch, True, 16, 4, 5, readings)
    assert row["warning"] and row["cost"] is row["costPerImprovement"] is None
    assert row["validatedImprovements"] == 1
    assert row["secondsPerImprovement"] == 16 and row["cpuSecondsPerImprovement"] == 4
    assert row["costUnit"] == "USD"
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize(
    ("readings", "unit"), [(None, None), ([1, 0], "USD"), ([0, 1], "tokens")]
)
def test_partial_costs_and_mixed_units_are_never_added(monkeypatch, readings, unit):
    first = run(monkeypatch, False, 1, 2, 3, readings, unit)
    second = run(monkeypatch, True, 2, 1, 2, [0, 2])
    result = study_cost.aggregate([first, second])
    assert result["cost"] is result["costPerImprovement"] is None
    assert result["warning"] and result["secondsPerImprovement"] == 3


@pytest.mark.parametrize(
    ("meter", "unit"),
    [
        (None, "USD"),
        (1, "USD"),
        (lambda: 1, None),
        (lambda: 1, " "),
        (lambda: False, "USD"),
        (lambda: -1, "USD"),
        (lambda: float("nan"), "USD"),
    ],
)
def test_invalid_billing_configuration_fails_before_study(meter, unit):
    with pytest.raises(Problem):
        study_cost.Meter(cost_meter=meter, cost_unit=unit)


def test_invalid_counts_and_nonfinite_totals_are_rejected():
    meter = study_cost.Meter()
    for flag, count in [(1, 3), (True, True), (False, -1)]:
        with pytest.raises(Problem):
            meter.finish(improved=flag, predictions=count)
    row = meter.finish(improved=False, predictions=0)
    for patch in [
        dict(validatedImprovements=2),
        dict(predictions=-1),
        dict(wallSeconds=float("nan")),
        dict(cost=1),
    ]:
        with pytest.raises(Problem):
            study_cost.aggregate([dict(row, **patch)])
