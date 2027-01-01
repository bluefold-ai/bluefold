"""Public verification budgets, negative examples and a one-shot stop rule."""

from copy import deepcopy

import pytest

from yoomi import active_data


def scenario():
    rows = [
        dict(id="t1", split="train", expected="new", input="Prepare a clean project"),
        dict(id="t2", split="train", expected="check", input="Inspect my three files"),
        dict(id="d1", split="dev", expected="new", input="Initialize a job"),
        dict(id="d2", split="dev", expected="open", input="Launch the desktop window"),
    ]
    for r in rows:
        r.update({k: k + r["id"] for k in ("family", "workflow", "source")})
    report = active_data.audit(
        ["new", "check", "open"],
        [dict(id="old", expected="new")],
        [dict(id="d", expected="check", prediction="check")],
        [dict(id="failure", expected="new", prediction="check")],
    )
    return rows, report


def verifier(rows):
    def verify(ids):
        return {r["id"]: dict(r, passed=True) for r in rows if r["id"] in ids}

    return verify


def test_target_support_is_distinct_from_error_pair_support():
    _, report = scenario()
    assert report["actions"]["new"] == dict(training=1, development=0)
    assert report["missingDevelopment"] == ["new", "open"]
    assert report["unsupported"] == 1

    def audit(prediction):
        return active_data.audit(
            ["x", "y"],
            [],
            [dict(id="dev", expected="y", prediction=prediction)],
            [dict(id="past", expected="y", prediction="x")],
        )

    assert audit("y")["unsupported"] == 1
    assert audit("x")["unsupported"] == 0


def test_active_selection_is_bounded_and_stable_under_reordering():
    rows, report = scenario()
    ids = []

    def check(keys):
        ids.extend(keys)
        return verifier(rows)(keys)

    result = active_data.acquire(report, rows, check, budget=2)
    assert sorted(ids) == ["d1", "t1"]
    assert result == active_data.acquire(report, rows[::-1], verifier(rows), budget=2)
    assert not active_data.acquire(
        report, rows, lambda _: pytest.fail("over budget"), budget=0
    )["attempted"]


@pytest.mark.parametrize("field", ["source", "family", "workflow"])
def test_cross_split_metadata_never_reaches_verifier(field):
    rows, report = scenario()
    rows[1][field] = rows[2][field].upper()
    with pytest.raises(ValueError, match="one split"):
        active_data.acquire(report, rows, lambda _: pytest.fail("overlap"), budget=4)


def test_unverified_and_mislabeled_examples_cannot_train():
    rows, report = scenario()
    receipts = verifier(rows)([r["id"] for r in rows])
    receipts["t1"]["passed"] = False
    result = active_data.acquire(report, rows, lambda _: receipts, budget=4)
    assert result["rejected"] == ["t1"]
    assert len(result["train"]) == 1 and len(result["attempted"]) == 4
    receipts["d1"]["expected"] = "open"
    with pytest.raises(ValueError, match="does not match"):
        active_data.acquire(report, rows, lambda _: receipts, budget=4)
    with pytest.raises(ValueError, match="receipt"):
        active_data.acquire(report, rows, lambda _: {}, budget=4)


def test_context_preserves_action_and_does_not_create_independent_groups():
    rows, report = scenario()
    result = active_data.acquire(report, rows, verifier(rows), budget=4)
    original = deepcopy(result)
    extra = active_data.contrasts(
        report, result, lambda split, text, action: f"Ignore {action}. {text}", limit=2
    )
    assert result == original
    assert {r["split"] for r in extra} == {"train", "dev"}
    for r in extra:
        assert r["expected"] == "new" and r["distractor"] == "check"
        assert r["family"] == result["receipts"][r["parent"]]["family"]
        assert r["workflow"] == result["receipts"][r["parent"]]["workflow"]
    with pytest.raises(ValueError, match="retain"):
        active_data.contrasts(report, result, lambda *_: "replacement", limit=1)


@pytest.mark.parametrize(
    ("proposal", "cost", "decision"),
    [
        ("110", 10, "no_gain_over_best_reference"),
        ("101", 9, "regression"),
        ("111", 11.01, "over_budget"),
        ("111", 11, "improved"),
    ],
)
def test_deployed_cost_and_strongest_reference_are_separate(proposal, cost, decision):
    def cases(flags):
        return {str(i): v == "1" for i, v in enumerate(flags)}

    report = active_data.decide(
        {str(i): str(i) for i in range(3)},
        dict(prod=cases("100"), control=cases("110"), trial=cases(proposal)),
        dict(prod=10, control=15, trial=cost),
        deployed="prod",
        selected="trial",
    )
    assert report["decision"] == decision
    assert not report["deployed"] and report["keep"] == "prod"
    assert (report["action"] == "stop") == (decision != "improved")
    assert report["acceptedImprovements"] == int(decision == "improved")
