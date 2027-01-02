"""Exercise selection without external sources or accelerator dependencies."""

import json

import pytest

from yoomi import experiment, optimization


def records(labels, ms=1):
    return {str(k): dict(label=v, margin=1.0, ms=ms) for k, v in enumerate(labels)}


def run(proposals, **kw):
    return experiment.optimize(
        {"0": "a", "1": "b", "2": "c"},
        {"0": "first", "1": "second"},
        {"deployed": records("aac")},
        proposals,
        budget=3,
        **kw,
    )


def test_probe_vetoes_expensive_swaps_before_full_collection():
    def forbidden():
        pytest.fail("Paid for an infeasible model")

    result = run(
        {
            "swap": optimization.Proposal(
                "model", records("ab", 5), forbidden, fixed=True
            )
        },
        units=3,
    )
    assert result["plan"][0]["skipped"] == "failed_probe"
    assert result["reserved"] == 0
    assert result["search"]["status"] == "infeasible"


def test_research_uses_available_local_methods_prioritized_by_probe_budget():
    built = []

    def build(name):
        built.append(name)
        return records("abc")

    result = run(
        {
            "fine-tune": optimization.Proposal(
                "training", records("aa"), lambda: build("tune"), 2
            )
        },
        units=2,
        methods={
            "tfidf": optimization.Proposal(
                "representation", records("ab"), lambda: build("tfidf")
            ),
            "unavailable": optimization.Proposal(
                "model", records("ab"), lambda: build("unknown")
            ),
        },
    )
    assert result["research"]["available"] == ["tfidf"]
    assert built == ["tfidf"]
    assert result["search"]["winner"]["policy"]["model"] == "tfidf"
    assert result["reserved"] == 1
    assert result["plan"][1]["skipped"] == "budget"
    assert not result["deployed"]
    assert json.loads(json.dumps(result)) == result


def test_history_veto_applies_to_every_proposal():
    result = run(
        {
            "broken": optimization.Proposal(
                "workflow", records("ab"), lambda: records("aba"), fixed=True
            )
        },
        units=1,
        limit=0,
    )
    assert result["search"]["direct"]["broken"]["missingIds"] == ["2"]
    assert result["search"]["winner"] is None


def test_no_training_at_ceiling_or_with_an_impossible_reviewer():
    def forbidden():
        pytest.fail("Training should not start")

    for candidate, label, reason in [
        (False, "ab", "ceiling"),
        (True, "aa", "no_viable_start"),
    ]:
        result = optimization.run(
            {"0": "a", "1": "b"},
            {"0": "x", "1": "x"},
            {"prod": records(label)},
            {
                "extra": optimization.Proposal(
                    "training", records("ab"), forbidden, selective_only=candidate
                )
            },
            units=1,
            limit=0,
            budget=3,
        )
        assert result["plan"][0]["skipped"] == reason


def test_changed_measurement_is_rejected():
    with pytest.raises(ValueError, match="fixed"):
        run(
            {
                "x": optimization.Proposal(
                    "model", records("ab"), lambda: records("abc", 2), fixed=True
                )
            },
            units=1,
        )


@pytest.mark.parametrize(
    "options",
    [
        dict(units=-1),
        dict(units=True),
        dict(units=2, objective="unspecified"),
        dict(units=1, max_trials=0),
    ],
)
def test_invalid_limits_fail_before_any_build(options):
    with pytest.raises(ValueError):
        run(
            {
                "x": optimization.Proposal(
                    "training", records("ab"), lambda: pytest.fail("builder called")
                )
            },
            **options,
        )


@pytest.mark.parametrize(
    ("ok", "cost", "decision"),
    [
        ([True, True, False], 0.1, "regression"),
        ([True, True, True], 1.11, "over_budget"),
        ([True, True, True], 1.1, "improved"),
    ],
)
def test_assess_protects_all_groups_and_counts_outcomes(ok, cost, decision):
    result = optimization.assess(
        {0: "a", 1: "a", 2: "b"},
        {
            "a": {0: True, 1: False, 2: False},
            "b": {0: False, 1: False, 2: True},
            "selected": dict(enumerate(ok)),
        },
        {"a": 1, "b": 1, "selected": cost},
        baseline="a",
        selected="selected",
    )
    assert result["decision"] == decision
    assert result["scores"]["selected"]["complete"] == 1 + ok[2]
    assert not result["deployed"]
