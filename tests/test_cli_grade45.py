"""Synthetic CLI evidence only. No real acceptance tasks or model calls."""

import json

import pytest

from examples.improvement.cli_grade45 import ARMS, report


def _trial(before="1000", previous="1000", selected="1100", cost=110):
    routes, costs, evidence = {}, {}, {}
    for name, flags, ms in zip(
        ARMS, (before, previous, selected), (100, 106, cost), strict=True
    ):
        routes[name], evidence[name], costs[name] = {}, {}, dict(totalMs=ms)
        for i, flag in enumerate(flags):
            key = str(i)
            expected = ("log", "curves", "results", "compare")[i]
            choice = expected if flag == "1" else "watch"
            routes[name][key] = choice
            evidence[name][key] = dict(
                group="pair-" + str(i // 2),
                axis=("goal", "action")[i // 2],
                source="source-" + key,
                expected=expected,
                prediction=choice,
                expectedExit=i,
                exitCode=i if flag == "1" else None,
                passed=flag == "1",
                stage="passed" if flag == "1" else "routing",
            )
    return routes, costs, evidence


def test_only_both_completed_workflows_count_for_group_success():
    result = report(*_trial())
    assert result == json.loads(json.dumps(result))
    assert result["decision"] == "improved"
    assert result["disposition"] == "independent_gain"
    assert not result["deployed"]
    assert result["totals"] == dict(groups=2, workflows=4)
    assert result["scores"]["selected"] == dict(
        complete=1, answers=2, workflows=2, failedGroups=["pair-1"], cost=110
    )
    assert result["byAxis"]["goal"]["scores"]["selected"]["complete"] == 1
    assert result["byAxis"]["action"]["scores"]["selected"]["failedGroups"] == [
        "pair-1"
    ]
    assert result["changes"]["baseline"]["changed"] == ["1"]
    assert result["changes"]["previous"]["groups"] == dict(fixed=["pair-0"], lost=[])
    assert result["changes"]["baseline"]["workflows"] == dict(fixed=["1"], lost=[])


@pytest.mark.parametrize("cost,decision", [(110, "improved"), (110.001, "over_budget")])
def test_budget_is_against_original_route_only(cost, decision):
    result = report(*_trial(cost=cost))
    assert result["decision"] == decision
    assert result["maxCost"] == pytest.approx(110)


def test_more_singletons_and_cheaper_are_insufficient():
    result = report(*_trial(selected="1010", cost=50))
    assert result["changes"]["baseline"]["workflows"]["fixed"] == ["2"]
    assert result["decision"] == "no_group_gain"
    assert result["disposition"] == "keep_baseline"


@pytest.mark.parametrize("arm", ["previous", "baseline"])
def test_even_one_unpaired_loss_vetoes_complete_group_gain(arm):
    proposed = _trial(
        before="1010" if arm == "baseline" else "1000",
        previous="1010" if arm == "previous" else "1000",
    )
    result = report(*proposed)
    assert result["decision"] == "regression"
    assert result["disposition"] == "keep_baseline"
    assert result["changes"][arm]["answers"]["lost"] == ["2"]
    assert not result["changes"][arm]["groups"]["lost"]


def test_wrong_output_vetoes_even_if_command_and_exit_code_are_correct():
    routes, costs, evidence = _trial(before="1100", previous="1100", selected="1111")
    evidence["selected"]["0"].update(passed=False, stage="verification")
    result = report(routes, costs, evidence)
    assert result["scores"]["selected"]["answers"] == 4
    assert result["scores"]["selected"]["workflows"] == 3
    assert result["decision"] == "regression"
    assert result["changes"]["previous"]["groups"]["lost"] == ["pair-0"]
    assert not result["changes"]["baseline"]["answers"]["lost"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("exitCode", True),
        ("exitCode", 1.0),
        ("exitCode", 0),
        ("exitCode", None),
        ("stage", "verification"),
        ("prediction", "log"),
        ("expectedExit", True),
        ("expectedExit", 130),
        ("passed", 1),
        ("expected", "unknown"),
        ("group", "new"),
        ("source", "new"),
        ("axis", "state"),
        ("axis", "bad"),
    ],
)
def test_no_partial_credit_for_malformed_or_changed_results(field, value):
    routes, costs, evidence = _trial()
    evidence["selected"]["1"][field] = value
    with pytest.raises(ValueError):
        report(routes, costs, evidence)


@pytest.mark.parametrize(
    "column,bad",
    [
        ("expected", "log"),
        ("group", "orphan"),
        ("axis", "object"),
        ("source", "  "),
    ],
)
def test_pair_definition_is_valid_even_if_all_arms_agree(column, bad):
    routes, costs, evidence = _trial()
    for name in ARMS:
        evidence[name]["1"][column] = bad
    if column == "expected":
        routes["selected"]["1"] = bad
        evidence["selected"]["1"]["prediction"] = bad
    with pytest.raises(ValueError):
        report(routes, costs, evidence)


@pytest.mark.parametrize("bad", [True, None, -1, float("inf"), float("nan"), "110"])
def test_bad_measurements(bad):
    with pytest.raises(ValueError):
        report(*_trial(cost=bad))


@pytest.mark.parametrize("table", [0, 1, 2])
def test_missing_arm(table):
    trial = _trial()
    del trial[table]["previous"]
    with pytest.raises(ValueError):
        report(*trial)


@pytest.mark.parametrize("table", [0, 2])
def test_missing_case(table):
    trial = _trial()
    del trial[table]["previous"]["2"]
    with pytest.raises(ValueError):
        report(*trial)


def test_unknown_prediction_fails_even_if_record_matches():
    routes, costs, evidence = _trial()
    routes["selected"]["2"] = "bogus"
    evidence["selected"]["2"]["prediction"] = "bogus"
    with pytest.raises(ValueError):
        report(routes, costs, evidence)


def test_routing_miss_cannot_execute():
    routes, costs, evidence = _trial()
    evidence["selected"]["2"]["exitCode"] = 2
    with pytest.raises(ValueError):
        report(routes, costs, evidence)
