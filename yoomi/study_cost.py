"""Measure a complete study and charge unsuccessful runs to the same objective."""

from collections.abc import Mapping
from time import perf_counter, process_time

from bluefold.engine import Problem

from .improvement import _finite


def _unit(value):
    return isinstance(value, str) and value.isprintable() and bool(value.strip())


def _amount(value):
    return _finite(value) and value >= 0


def _read(fn):
    try:
        value = fn()
    except Exception:
        # A billing failure must not discard a completed independent check.
        return None
    return value if _amount(value) else None


def _report(runs, wins, wall, cpu, predictions, cost, unit, warning=None):
    result = dict(
        runs=runs,
        validatedImprovements=wins,
        wallSeconds=wall,
        cpuSeconds=cpu,
        predictions=predictions,
        cost=cost,
        costUnit=unit,
        secondsPerImprovement=wall / wins if wins else None,
        cpuSecondsPerImprovement=cpu / wins if wins else None,
        costPerImprovement=cost / wins if wins and cost is not None else None,
    )
    if warning:
        result["warning"] = warning
    return result


class Meter:
    """Track elapsed time, CPU in this process and an optional caller-owned counter."""

    def __init__(self, *, cost_meter=None, cost_unit=None):
        if cost_meter is not None or cost_unit is not None:
            if not callable(cost_meter) or not _unit(cost_unit):
                raise Problem("Provide both a cumulative cost reader and its unit.")
        self._meter = cost_meter
        self._unit = cost_unit
        if cost_meter is not None:
            self._start = _read(cost_meter)
            if self._start is None:
                raise Problem("Start with a finite nonnegative cost reading.")
        self._wall = perf_counter()
        self._cpu = process_time()

    def finish(self, *, improved: bool, predictions: int):
        """Count a win only after an independent check confirmed an improvement."""
        if (
            type(improved) is not bool
            or type(predictions) is not int
            or predictions < 0
        ):
            raise Problem(
                "Provide a boolean outcome and a nonnegative prediction count."
            )
        wall, cpu = perf_counter() - self._wall, process_time() - self._cpu
        cost = warning = None
        if self._meter is not None:
            end = _read(self._meter)
            if end is None or end < self._start:
                warning = "Cost unavailable. The final reading failed or the counter decreased."
            else:
                cost = end - self._start
        return _report(
            1, int(improved), wall, cpu, predictions, cost, self._unit, warning
        )


def aggregate(records):
    """Sum comparable studies, including all failed attempts in the numerator."""
    runs = wins = predictions = 0
    wall = cpu = 0.0
    cost = 0
    units = set()
    missing = False
    for row in records:
        if (
            not isinstance(row, Mapping)
            or not all(
                type(row.get(k)) is int and row[k] >= 0
                for k in ("runs", "validatedImprovements", "predictions")
            )
            or row["validatedImprovements"] > row["runs"]
        ):
            raise Problem("Check the run, improvement and prediction counts.")
        if not all(_amount(row.get(k)) for k in ("wallSeconds", "cpuSeconds")):
            raise Problem("Supply finite nonnegative study times.")
        amount, unit = row.get("cost"), row.get("costUnit")
        if (unit is not None and not _unit(unit)) or (
            amount is not None and (not _amount(amount) or unit is None)
        ):
            raise Problem("Each measured cost needs a nonnegative value and a unit.")
        runs += row["runs"]
        wins += row["validatedImprovements"]
        predictions += row["predictions"]
        wall += row["wallSeconds"]
        cpu += row["cpuSeconds"]
        units.add(unit)
        if amount is None:
            missing = True
        else:
            cost += amount
    unit = next(iter(units)) if len(units) == 1 else None
    warning = None
    if len(units) > 1 or (missing and unit is not None):
        warning = "Cost unavailable. All runs need measured costs in the same unit."
    if missing or unit is None:
        cost = None
    if (
        not _amount(wall)
        or not _amount(cpu)
        or (cost is not None and not _amount(cost))
    ):
        raise Problem("Study totals must be finite.")
    return _report(runs, wins, wall, cpu, predictions, cost, unit, warning)
