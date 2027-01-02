"""An in-memory shopping cart with a toy contextual encoder."""

import json
import re

import pytest

from bluefold.engine import Problem
from yoomi import structured_intent as intent

_LABELS = ("increase", "decrease")


def _family():
    return dict(
        template="🛒 {state}, please {action} {object} {goal}.",
        axis="action",
        fixed=dict(
            state=["While my cart is editable", "Before checkout"],
            object=["the café beans", "a box of tea"],
            goal=["for my next delivery"],
        ),
        choices=[
            dict(value="add", label="increase"),
            dict(value="include", label="increase"),
            dict(value="remove", label="decrease"),
        ],
    )


def _span_values(row):
    return {k: row["input"][start:end] for k, (start, end) in row["spans"].items()}


def test_cross_product_changes_only_one_role_and_annotates_unicode():
    family = _family()
    pairs = intent.contrasts([family], _LABELS, limit=8)
    assert len(pairs) == 8
    assert pairs == json.loads(json.dumps(pairs))
    assert pairs == intent.contrasts([family], _LABELS)
    assert family == _family()
    for pair in pairs:
        assert pair["axis"] == "action"
        assert pair["family"] == 0
        left, right = pair["rows"]
        assert (left["expected"], right["expected"]) == _LABELS
        a, b = map(_span_values, (left, right))
        assert a.keys() == b.keys() == set(intent.ROLES)
        assert {k for k in a if a[k] != b[k]} == {"action"}
        assert a["action"] in {"add", "include"}
        assert b["action"] == "remove"
        for slot, options in family["fixed"].items():
            assert a[slot] in options
        assert family["template"].format(**b) == right["input"]
    first = pairs[0]["rows"][0]
    assert _span_values(first)["object"] == "the café beans"
    offsets = [m.span() for m in re.finditer(r"\w+", first["input"])]
    assert intent.tags(offsets, first["spans"]) == (
        ["state"] * 5 + ["other", "action"] + ["object"] * 3 + ["goal"] * 4
    )


@pytest.mark.parametrize("axis", intent.ROLES)
def test_template_field_order_and_edited_axis_are_independent(axis):
    family = dict(
        axis=axis,
        template="{goal} {{ok}} {state} {action} {object}.",
        fixed={k: [k] for k in intent.ROLES if k != axis},
        choices=[dict(label=x, value=f"term {i}") for i, x in enumerate(_LABELS)],
    )
    (pair,) = intent.contrasts([family], _LABELS)
    assert pair["axis"] == axis
    for i, row in enumerate(pair["rows"]):
        assert "{ok}" in row["input"]
        assert _span_values(row) == {
            k: f"term {i}" if k == axis else k for k in intent.ROLES
        }


@pytest.mark.parametrize(
    "template",
    [
        "{state} {action} {object}",
        "{state} {action} {object} {goal",
        "{state} {goal} {object} {object} {action}",
        "{state} {goal} {object} {action!r}",
        "{state} {goal} {object} {action:>3}",
        "{state} {goal} {object} {action.name}",
        "<| {state} {goal} {object} {action}",
    ],
)
def test_rejects_missing_duplicated_or_unsafe_placeholders(template):
    with pytest.raises(Problem):
        intent.contrasts([_family() | dict(template=template)], _LABELS)


@pytest.mark.parametrize("limit", [False, 0, -1, 1.0, 7])
def test_invalid_or_exceeded_limit_does_not_return_partial_pairs(limit):
    with pytest.raises(Problem):
        intent.contrasts([_family()], _LABELS, limit=limit)


def test_labels_fields_and_duplicates_are_checked():
    f = _family()
    with pytest.raises(Problem):
        intent.contrasts([], _LABELS)
    with pytest.raises(Problem):
        intent.contrasts([f], ["increase", "other"])
    with pytest.raises(Problem):
        intent.contrasts([f | dict(choices=f["choices"][:2])], _LABELS)
    with pytest.raises(Problem):
        intent.contrasts([f | dict(axis="goal")], _LABELS)
    with pytest.raises(Problem):
        intent.contrasts([f | dict(fixed=f["fixed"] | dict(state=[]))], _LABELS)
    with pytest.raises(Problem):
        intent.contrasts([f, f | dict(choices=f["choices"][::-1])], _LABELS)
    f["choices"][2]["value"] = " ADD   "
    with pytest.raises(Problem):
        intent.contrasts([f], _LABELS)


def test_token_boundaries_and_required_spans():
    spans = {k: [i * 4, i * 4 + 3] for i, k in enumerate(intent.ROLES)}
    valid = list(spans.values())
    assert intent.tags([(0, 1), (1, 3), (3, 4), *valid[1:]], spans) == [
        "action",
        "action",
        "other",
        "object",
        "state",
        "goal",
    ]
    for offsets in [
        [],
        valid[:-1],
        [(0, 5), *valid],
        [(1, 1), *valid],
        [(-2, 0), *valid],
    ]:
        with pytest.raises(Problem):
            intent.tags(offsets, spans)
    with pytest.raises(Problem):
        intent.tags(valid, spans | {"state": [5, 11]})
    del spans["goal"]
    with pytest.raises(Problem):
        intent.tags(valid, spans)


def _rows():
    # All requests share the same sentence vector. Only the action token
    # carries the operation direction.
    rows = []
    for label, change in zip(_LABELS, (-1, 1), strict=True):
        tokens = [[int(i == j) for i in range(5)] + [0] for j in range(5)]
        tokens[0][-1] = change
        rows.append(
            dict(
                expected=label,
                sentence=[0.0] * 6,
                tokens=tokens,
                tags=[*intent.ROLES, "other"],
            )
        )
    return rows


def _fit():
    pytest.importorskip("numpy")
    return intent.fit(_LABELS, _rows(), [(0, 1)])


def test_token_roles_disambiguate_equal_sentences_and_restore_from_json():
    model = _fit()
    predict = intent.predictor(model, _LABELS)
    restored = intent.predictor(json.loads(json.dumps(model, allow_nan=False)), _LABELS)
    for row in _rows():
        request = dict(sentence=row["sentence"], tokens=row["tokens"])
        actual = restored(request)
        assert actual == predict(request)
        assert actual["tags"] == row["tags"]
        assert actual["structured"]["label"] == row["expected"]
        assert actual["structured"]["runnerUp"] != row["expected"]
        assert actual["structured"]["margin"] > 0
        assert actual["flat"] == dict(label=_LABELS[0], runnerUp=_LABELS[1], margin=0.0)
        assert restored(dict(request, expected="ignored", tags=[])) == actual


def test_extra_examples_can_be_unannotated_and_need_not_be_paired():
    pytest.importorskip("numpy")
    rows = _rows()
    untagged = {k: v for k, v in rows[1].items() if k != "tags"}
    model = intent.fit(_LABELS, [*rows, untagged], [(0, 1)])
    assert (
        intent.predictor(model, _LABELS)(untagged)["structured"]["label"] == "decrease"
    )


@pytest.mark.parametrize("pairs", [[], [(0, 0)], [(1, 2)], [(-1, 0)], [(False, 1)]])
def test_distinct_valid_pair_indices_required(pairs):
    pytest.importorskip("numpy")
    with pytest.raises(Problem):
        intent.fit(_LABELS, _rows(), pairs)


@pytest.mark.parametrize(
    "tags",
    [
        ["unknown", "action", "object", "state", "goal"],
        ["action", "object", "state", "other", "other"],
        list(intent.ROLES),
    ],
)
def test_bad_role_annotations(tags):
    pytest.importorskip("numpy")
    rows = _rows()
    rows[1]["tags"] = tags
    with pytest.raises(Problem):
        intent.fit(_LABELS, rows, [(0, 1)])


@pytest.mark.parametrize(
    "labels",
    [
        ["increase"],
        ["increase", "decrease", "unused"],
        ["increase", "decrease", "increase"],
    ],
)
def test_full_vocabulary_required(labels):
    pytest.importorskip("numpy")
    with pytest.raises(Problem):
        intent.fit(labels, _rows(), [(0, 1)])


@pytest.mark.parametrize(
    "key,value",
    [
        ("sentence", [0]),
        ("sentence", [float("inf")] * 6),
        ("tokens", []),
        ("tokens", [[float("nan")] * 6]),
        ("tokens", [1, 2, 3]),
    ],
)
def test_invalid_prediction_features(key, value):
    predict = intent.predictor(_fit(), _LABELS)
    with pytest.raises(Problem):
        predict(_rows()[0] | {key: value})


@pytest.mark.parametrize("head", ["role", "structured", "flat"])
def test_frozen_model_rejects_changed_contract_or_corrupt_coefficients(head):
    model = _fit()
    with pytest.raises(Problem):
        intent.predictor(model, _LABELS[::-1])
    model[head]["weights"][0][0] = float("inf")
    with pytest.raises(Problem):
        intent.predictor(model, _LABELS)
    model[head]["weights"][0][0] = 0.0
    model[head]["bias"].append(0.0)
    with pytest.raises(Problem):
        intent.predictor(model, _LABELS)


@pytest.mark.parametrize("key", ["template", "fixed", "axis", "choices"])
def test_missing_template_fields(key):
    family = _family()
    del family[key]
    with pytest.raises(Problem):
        intent.contrasts([family], _LABELS)


def test_missing_choice_field():
    family = _family()
    del family["choices"][0]["label"]
    with pytest.raises(Problem):
        intent.contrasts([family], _LABELS)


def test_annotated_pairs_require_tags_and_matching_widths():
    pytest.importorskip("numpy")
    rows = _rows()
    del rows[1]["tags"]
    with pytest.raises(Problem):
        intent.fit(_LABELS, rows, [(0, 1)])
    rows = _rows()
    rows[1]["tokens"] = [v[:-1] for v in rows[1]["tokens"]]
    rows[1]["sentence"].pop()
    with pytest.raises(Problem):
        intent.fit(_LABELS, rows, [(0, 1)])


def test_live_request_cannot_change_encoder_width():
    predict = intent.predictor(_fit(), _LABELS)
    with pytest.raises(Problem):
        predict(dict(sentence=[1, 2], tokens=[[1, 2]]))


@pytest.mark.parametrize("key", ["role", "flat", "structured"])
def test_all_restored_heads_must_match_encoder_width(key):
    model = _fit()
    model[key]["weights"].pop()
    with pytest.raises(Problem):
        intent.predictor(model, _LABELS)(_rows()[0])
