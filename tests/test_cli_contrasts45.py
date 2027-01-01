"""Check the CLI author's intervention space separately from generic expansion."""

from collections import Counter
from itertools import product
from string import Formatter

import pytest

from examples.improvement.cli_contrasts45 import templates
from examples.improvement.cli_discovery import _catalog

FIELDS = {"action", "object", "state", "goal"}


def test_complete_single_axis_families():
    menu = set(_catalog())
    inputs = set()
    counts = Counter()
    for family in templates():
        template, axis = family["template"], family["axis"]
        fixed, choices = family["fixed"], family["choices"]
        keys = [k for _, k, _, _ in Formatter().parse(template) if k is not None]
        assert len(keys) == 4 and set(keys) == FIELDS
        assert axis in FIELDS and fixed.keys() == FIELDS - {axis}
        assert all(isinstance(options, list) and options for options in fixed.values())
        assert len(choices) == len({c["label"] for c in choices}) == 2
        assert {c["label"] for c in choices} <= menu
        for values in product(*fixed.values()):
            shared = dict(zip(fixed, values, strict=True))
            frames = [dict(shared, **{axis: c["value"]}) for c in choices]
            a, b = frames
            assert {k for k in FIELDS if a[k] != b[k]} == {axis}
            for frame in frames:
                assert all(x.strip() == x and x for x in frame.values())
                text = template.format(**frame)
                assert "  " not in text and text[-1] in ".?"
                assert text not in inputs
                inputs.add(text)
            counts[axis] += 1
    assert counts == dict(action=76, object=72, state=68, goal=68)


@pytest.mark.parametrize(
    "axis,left,right",
    [
        (
            "action",
            ("log", "read the original log"),
            ("curves", "write a new TensorBoard event file"),
        ),
        ("object", ("watch", "active training job"), ("log", "external Trackio log")),
        ("state", ("run", "nobody has started"), ("watch", "already running")),
        ("goal", ("results", "file alone"), ("compare", "against the baseline")),
    ],
)
def test_rendered_interventions_match_intended_action(axis, left, right):
    (family,) = [
        f
        for f in templates()
        if f["axis"] == axis
        and {c["label"] for c in f["choices"]} == {left[0], right[0]}
    ]
    fixed = {k: v[0] for k, v in family["fixed"].items()}
    pair = {
        c["label"]: family["template"].format(**fixed, **{axis: c["value"]})
        for c in family["choices"]
    }
    for label, clue in (left, right):
        assert clue in pair[label]
        assert sum(clue in row for row in pair.values()) == 1


def test_no_cross_call_mutation():
    previous = templates()
    previous[0]["fixed"]["goal"].clear()
    previous[-1]["choices"].clear()
    assert templates()[0]["fixed"]["goal"]
    assert templates()[-1]["choices"]
