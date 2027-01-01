"""Public controls for disjoint benchmark inputs and paired changes."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import benchmark


def test_groups_may_repeat_on_one_side_only_and_near_copies_are_counts():
    data = {
        "old": [
            dict(id="a", input="Show my project run history", group="redacted"),
            dict(id="b", input="daily totals", group="redacted"),
        ],
        "new": [dict(id="c", input="show project RUN history", group="different")],
    }
    result = benchmark.separation(data)
    assert result["nearPairs"] == 1
    assert result["splits"]["old"] == {"total": 2, "groups": 1}
    assert not any(
        k in json.dumps(result) for k in ("history", "redacted", "different")
    )
    data["new"][0]["group"] = " REDACTED "
    with pytest.raises(Problem, match="group"):
        benchmark.separation(data)


@pytest.mark.parametrize(
    "bad",
    [
        dict(id="Ｂ", input="something else"),
        dict(id="c", input="  ＵＰＬＯＡＤ, this!?"),
        dict(id=" ", input="missing"),
        dict(id="empty", input=""),
        dict(id="c", input="a", group=""),
        None,
    ],
)
def test_overlap_including_compatibility_characters_and_bad_cases(bad):
    with pytest.raises(Problem):
        benchmark.separation(
            {"prior": [dict(id="b", input="Upload this")], "dev": [bad]}
        )


def test_pairing_uses_ids_reports_losses_and_weights_classes_equally():
    cases = [
        dict(id=k, expected=y, kind=z)
        for k, y, z in [("x", "A", "new"), ("y", "B", "old"), ("z", "B", "new")]
    ]
    old, new = {"z": "A", "y": "B", "x": "B"}, {"x": "A", "z": "A", "y": "C"}
    measured = benchmark.paired(iter(cases), old, new, by=["kind"])
    assert measured["fixed"] == measured["lost"] == measured["bothWrong"] == 1
    assert measured["before"] == measured["after"] == 1
    assert measured["macroBefore"] == 0.25 and measured["macroAfter"] == 0.5
    assert measured["slices"]["kind"]["new"]["fixed"] == 1
    assert measured["slices"]["kind"]["old"]["lost"] == 1


@pytest.mark.parametrize(
    "output", [{}, {"b": "yes"}, {"a": "yes", "b": "no"}, {"a": None}]
)
def test_incomplete_prediction_maps_cannot_hide_losses(output):
    row = dict(id="a", expected="yes")
    with pytest.raises(Problem):
        benchmark.paired([row], {"a": "yes"}, output)
    with pytest.raises(Problem):
        benchmark.paired([row, row], {"a": "yes"}, {"a": "yes"})
