"""Task-independent checks for the post-training experiment."""

from copy import deepcopy

import pytest

from yoomi import post_training as training


def _records(labels, ms=1, margin=2):
    return {
        key: dict(label=label, ms=ms, margin=margin) for key, label in labels.items()
    }


def _matrix():
    return dict(
        small=dict(
            plain=_records(dict(a="read", b="read", c="read", d="list", e="read")),
            docs=_records(dict(a="read", b="write", c="read", d="read", e="list")),
        ),
        large=dict(
            plain=_records(dict(a="read", b="read", c="save", d="list", e="read"), 3),
            docs=_records(dict(a="read", b="write", c="save", d="read", e="list"), 4),
        ),
    )


_TRUTH = dict(a="read", b="write", c="save", d="list", e="scan")
_GROUPS = dict(a="first", b="first", c="second", d="second", e="third")


def test_paired_effects_use_one_model_or_one_context_at_a_time():
    matrix = _matrix()
    matrix["large"]["docs"] = dict(reversed(matrix["large"]["docs"].items()))
    report = training.diagnose(_TRUTH, _GROUPS, matrix)
    assert report["reference"] == "small"
    assert (report["union"], report["total"]) == (4, 5)
    small, large = report["models"]["small"], report["models"]["large"]
    assert small["context"] == dict(
        correct=2, complete=1, fixed=["b"], lost=["d"], ms=5
    )
    assert small["byContext"]["plain"]["complete"] == 0
    assert large["context"] == dict(
        correct=3, complete=1, fixed=["b"], lost=["d"], ms=20
    )
    for context, ms in (("plain", 15), ("docs", 20)):
        assert large["byContext"][context] == dict(
            correct=3, complete=1, fixed=["c"], lost=[], ms=ms
        )
        assert small["byContext"][context]["fixed"] == []
        assert small["byContext"][context]["lost"] == []


@pytest.mark.parametrize(
    "issue", ["model", "context", "extra", "request", "groups", "blank"]
)
def test_diagnosis_requires_matched_cases(issue):
    matrix = _matrix()
    groups = _GROUPS.copy()
    if issue == "model":
        del matrix["small"]
    elif issue == "context":
        del matrix["large"]["plain"]
    elif issue == "extra":
        matrix["small"]["unpaired"] = matrix["large"]["plain"]
    elif issue == "request":
        del matrix["large"]["docs"]["c"]
    elif issue == "groups":
        del groups["c"]
    else:
        groups["c"] = " "
    with pytest.raises(ValueError):
        training.diagnose(_TRUTH, groups, matrix)


def _demonstrations():
    rows = [
        dict(id=k, group=_GROUPS[k], input=f"request {k}", expected=action)
        for k, action in _TRUTH.items()
    ]
    choices = dict(_TRUTH, b="read")
    receipts = {
        k: dict(
            expected=expected,
            prediction=choices[k],
            group=_GROUPS[k],
            passed=k != "b",
            receipt=None if k == "b" else {"verified": k},
        )
        for k, expected in _TRUTH.items()
    }
    return rows, choices, receipts


def test_unverified_sibling_rejects_even_a_correct_step():
    rows, choices, receipts = _demonstrations()
    # The last command matched its label but failed the host's state check.
    receipts["e"].update(passed=False, receipt=None)
    assert training.curate(rows, choices, receipts) == dict(
        groups=["second"], accepted=["c", "d"], discarded=["a", "b", "e"], classes=2
    )
    for receipt in receipts.values():
        receipt.update(passed=False, receipt=None)
    assert training.curate(rows, choices, receipts) == dict(
        groups=[], accepted=[], discarded=list(_TRUTH), classes=0
    )


@pytest.mark.parametrize(
    "issue",
    [
        "empty",
        "repeated",
        "missing",
        "extra",
        "input",
        "wrong",
        "choice",
        "label",
        "group",
        "receipt",
        "boolean",
    ],
)
def test_demonstrations_require_aligned_execution_evidence(issue):
    rows, choices, receipts = _demonstrations()
    if issue == "empty":
        rows, choices, receipts = [], {}, {}
    elif issue == "repeated":
        rows.append(rows[0])
    elif issue == "missing":
        del receipts["b"]
    elif issue == "extra":
        choices["unknown"] = "read"
    elif issue == "input":
        rows[0]["input"] = " "
    elif issue == "wrong":
        receipts["b"].update(passed=True, receipt={"verified": True})
    elif issue == "choice":
        choices["c"] = "read"
    elif issue == "label":
        receipts["b"]["expected"] = "read"
    elif issue == "group":
        receipts["b"]["group"] = "second"
    elif issue == "receipt":
        receipts["e"]["receipt"] = {}
    else:
        receipts["a"]["passed"] = 1
    with pytest.raises(ValueError):
        training.curate(rows, choices, receipts)


def _rule(**changes):
    return {"source": "read", "target": "write", "margin": 2, **changes}


def test_reviewers_charge_exactly_once_even_on_abstention():
    primary = _records(dict(a="read", b="read", c="read", d="read", e="list"), 10)
    secondary = _records(dict(a="read", b="write", c="write", d="scan"))
    secondary["b"]["margin"] = 1.99
    policy = dict(mode="selective", rules=[_rule(), _rule(target="save")])
    original = deepcopy((primary, secondary))
    result = training.apply(policy, primary, secondary)
    assert result["a"] == result["b"] == result["d"] == dict(label="read", ms=11)
    assert result["c"] == dict(label="write", ms=11)
    assert result["e"] == primary["e"]
    assert (primary, secondary) == original


@pytest.mark.parametrize(
    "mode,rules,labels",
    [
        ("baseline", [_rule()], {}),
        ("baseline", [], {"a": "read"}),
        ("unknown", [], {}),
        ("selective", [_rule()], {}),
        ("selective", [_rule()], {"a": "write", "b": "scan"}),
        ("selective", [_rule(), _rule(margin=1)], {"a": "write"}),
        ("selective", [_rule(margin=-1)], {"a": "write"}),
        ("direct", [], {"a": "read"}),
        ("direct", [_rule()], {"a": "write", "b": "scan"}),
    ],
)
def test_routing_modes_cannot_skip_or_double_count_calls(mode, rules, labels):
    with pytest.raises(ValueError):
        training.apply(
            dict(mode=mode, rules=rules),
            _records(dict(a="read", b="list")),
            _records(labels),
        )


def test_direct_mode_skips_the_primary_and_ranks_complete_workflows_first():
    groups = dict(_GROUPS, e="second")
    primary = _records(dict.fromkeys(_TRUTH, "other"), 10)
    # Repairing a,b completes a workflow. Repairing a,c,d completes none.
    candidates = dict(
        slower=_records(dict(_TRUTH, c="other", d="other", e="other"), 9),
        faster=_records(dict(_TRUTH, b="other", e="other"), 1),
    )
    result = training.search(_TRUTH, groups, primary, candidates, ratio=1)
    winner = result["winner"]
    assert winner["policy"] == dict(model="slower", mode="direct", rules=[])
    assert winner["score"]["complete"] == 1
    assert winner["score"]["ms"] == 45
    assert winner["devCalls"] == 5
    assert (
        training.apply(winner["policy"], primary, candidates["slower"])
        == candidates["slower"]
    )


def test_only_verified_history_can_veto_and_never_justify_a_new_rule():
    expected = dict(a="write", b="read", h="read")
    groups = dict(a="one", b="two")
    primary = _records(dict.fromkeys(expected, "read"), 10)
    secondary = _records(dict(a="write", b="read", h="write"))
    secondary["h"]["margin"] = 1.5
    result = training.search(expected, groups, primary, {"student": secondary})
    rejected = next(r for r in result["trials"] if r["policy"]["mode"] == "direct")
    assert rejected["score"]["lost"] == []
    assert rejected["status"] == "regression" and rejected["losses"] == 1
    winner = result["winner"]
    assert winner["policy"] == dict(model="student", mode="selective", rules=[_rule()])
    assert winner["score"] == dict(correct=2, complete=2, fixed=["a"], lost=[], ms=22)
    assert winner["devCalls"] == 2
    assert result["cap"] == 22
    # A new repair appearing exclusively outside development earns no credit.
    only_history = training.search(
        expected, {"b": "two"}, primary, {"student": _records(expected, 10)}
    )
    assert only_history["winner"]["policy"]["mode"] == "baseline"
    assert all(r["policy"]["mode"] != "selective" for r in only_history["trials"])


@pytest.mark.parametrize("limit", [1, 2])
def test_multiple_recoveries_share_one_source_and_respect_rule_limit(limit):
    expected = dict(a="write", b="save", h="history")
    groups = dict(a="one", b="two")
    primary = _records(dict(a="read", b="read", h="history"), 10)
    student = _records(dict(a="write", b="save", h="other"))
    result = training.search(expected, groups, primary, {"s": student}, limit=limit)
    winner = result["winner"]
    assert winner["policy"]["mode"] == "selective"
    assert len(winner["policy"]["rules"]) == limit
    assert winner["devCalls"] == 2
    assert winner["score"]["correct"] == limit
    assert winner["score"]["ms"] == 22


def test_ties_or_absence_of_feasible_alternatives_retain_baseline():
    primary = _records(dict(_TRUTH, a="wrong"), 10)
    for candidates in ({}, {"copy": primary}, {"too_slow": _records(_TRUTH, 12)}):
        report = training.search(_TRUTH, _GROUPS, primary, candidates)
        winner = report["winner"]
        assert winner["policy"] == dict(mode="baseline", model=None, rules=[])
        assert winner["score"] == report["reference"]
        assert training.apply(winner["policy"], primary, {}) == primary
        if "too_slow" in candidates:
            assert {t["status"] for t in report["trials"][1:]} == {"over_budget"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"groups": {}},
        {"groups": {"x": "missing"}},
        {"ratio": 0.99},
        {"ratio": True},
        {"ratio": float("inf")},
        {"margins": ()},
        {"margins": [-1]},
        {"margins": [float("nan")]},
        {"limit": 0},
        {"limit": True},
        {"candidates": {" ": _records(_TRUTH)}},
        {"candidates": {"missing": {}}},
        {"expected": {}},
    ],
)
def test_search_requires_a_well_defined_development_budget(kwargs):
    args = dict(
        expected=_TRUTH, groups=_GROUPS, primary=_records(_TRUTH), candidates={}
    )
    with pytest.raises(ValueError):
        training.search(**(args | kwargs))


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", " "),
        ("label", None),
        ("ms", None),
        ("ms", -1),
        ("ms", True),
        ("ms", float("inf")),
        ("margin", float("nan")),
        ("margin", None),
    ],
)
def test_search_rejects_invalid_or_incomplete_measurements(field, value):
    records = _records(_TRUTH)
    if value is None:
        del records["a"][field]
    else:
        records["a"][field] = value
    with pytest.raises(ValueError):
        training.search(_TRUTH, _GROUPS, _records(_TRUTH), {"candidate": records})
