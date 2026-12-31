"""The routing RPC replays local predictions and keeps validation out of selection."""

import json

import pytest

from bluefold import api, server
from yoomi import routing


def _sample():
    return json.loads(api.route_example()["data"])


def _sample_with_evidence():
    data = _sample()
    data["evidence"] = [
        dict(row, id="e-" + row["id"], input="Alternative " + row["input"])
        for row in data["development"]
    ]
    return data


def _sample_with_confidence():
    data = _sample_with_evidence()
    for split in ("development", "evidence", "validation"):
        for row in data[split]:
            row["confidence"] = row["signals"]["margin"]
    return data


def test_routing_example_runs_locally_with_half_the_calls(place):
    assert {"route_example", "run_routing"} <= server.CALLS
    before = set(place.rglob("*"))
    request = api.route_example()
    report = api.run_routing(**request)
    assert report == api.run_routing(request["data"])
    assert report["example"] and report["decision"] == "review"
    assert report["maxCallPct"] == request["maxCallPct"] == 50
    assert report["policy"]["tests"] == [{"signal": "margin", "op": "<=", "threshold": 0.5}]
    assert [(p["calls"], p["correct"]) for p in report["frontier"]] == [(0, 5), (4, 8)]
    for split, total, fast, rerank, fixed in [
        ("development", 8, 5, 6, ["d1", "d3", "d5"]),
        ("validation", 4, 2, 3, ["v1", "v3"]),
    ]:
        stage = report[split]
        assert stage["fastCorrect"] == fast and stage["rerankCorrect"] == rerank
        assert stage["total"] == stage["correct"] == total
        assert stage["calls"] * 2 == total
        assert stage["cost"] == pytest.approx(0.01 * total)
        assert stage["fullCost"] == pytest.approx(0.02 * total)
        assert stage["fixed"] == fixed
        assert not stage["regressed"] and not stage["requiredFailed"]
    assert "My account is locked" not in json.dumps(report)
    assert set(place.rglob("*")) == before


def test_validation_can_block_but_cannot_select_a_different_policy():
    data = _sample()
    dev = api.run_routing(json.dumps({"development": data["development"]}))
    assert dev["decision"] == "needs_validation" and dev["validation"] is None
    assert not dev["example"] and dev["policy"] is None
    data["validation"][0]["reranked"] = "orders"
    blocked = api.run_routing(json.dumps(data))
    assert blocked["decision"] == "blocked" and blocked["policy"] is None
    assert blocked["validation"]["requiredFailed"] == ["v1"]
    for field in ("rules", "development", "frontier"):
        assert blocked[field] == dev[field]


def test_combined_limit_and_lazy_validation():
    data = _sample()
    data["validation"] = [None] * (5000 - len(data["development"]))
    report = api.run_routing(json.dumps(data), maxCallPct=0)
    assert report["decision"] == "keep_baseline" and report["validation"] is None
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(data))
    data["validation"].append(None)
    with pytest.raises(api.Problem, match="5,000"):
        api.run_routing(json.dumps(data), maxCallPct=0)


@pytest.mark.parametrize("field", ["id", "input"])
def test_validation_rejects_overlap_with_development(field):
    data = _sample()
    data["validation"][0][field] = data["development"][0][field]
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(data))


@pytest.mark.parametrize("limit", [True, None, -1, 101, 12.5, "50"])
def test_invalid_call_limit(limit):
    with pytest.raises(api.Problem):
        api.run_routing(api.route_example()["data"], maxCallPct=limit)


@pytest.mark.parametrize("changes", [
    {"project": "/tmp/unexpected"}, {"example": 1}, {"development": []},
    {"development": {}}, {"validation": None}, {"validation": "held-out"},
])
def test_invalid_routing_fields(changes):
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(_sample() | changes))


@pytest.mark.parametrize("data", [{}, "[]", "{", "{}"])
def test_invalid_routing_json(data):
    with pytest.raises(api.Problem):
        api.run_routing(data)


def test_duplicate_keys_nonfinite_inputs_and_utf8_byte_limit():
    sample = _sample()
    sample["development"][0]["input"] = "Réinitialiser"
    data = json.dumps(sample, ensure_ascii=False)
    with pytest.raises(api.Problem, match="only once"):
        api.run_routing(data[:-1] + ', "example": true}')
    with pytest.raises(api.Problem, match="finite"):
        api.run_routing(data.replace('"Réinitialiser"', "1e400"))
    at_limit = data + " " * (4 * 1024**2 - len(data.encode()))
    assert api.run_routing(at_limit)["decision"] == "review"
    with pytest.raises(api.Problem, match="4 MiB"):
        api.run_routing(at_limit + " ")


def test_gain_replay_matches_live_estimates_with_the_exported_policy():
    request = api.route_example()
    report = api.run_routing(**request, strategy="gain")
    assert report["decision"] == "review"
    assert report["gain"]["lossWeight"] == 2
    assert report["gain"]["costWeight"] == 0
    threshold = report["gain"]["threshold"]
    assert threshold >= 0
    stage = report["validation"]
    assert stage["calls"] == 2 and stage["correct"] == 4
    assert stage["gain"]["avoidedLosses"] == 1
    assert stage["gain"]["skippedFixes"] == 0
    calls = []
    for row in json.loads(request["data"])["validation"]:
        quick = routing.Fast(row["fast"], row["signals"], cost=row["cost"])
        score = routing.estimate(report["policy"], quick)
        assert score["net"] == pytest.approx(score["fix"] - 2 * score["loss"])
        assert score["call"] == (score["net"] > threshold)
        if score["call"]:
            calls.append(score)
    assert len(calls) == stage["calls"]
    for key, field in [("fix", "expectedFixes"), ("loss", "expectedLosses"), ("net", "net")]:
        assert stage["gain"][field] == pytest.approx(sum(c[key] for c in calls))


def test_gain_weights_reach_policy_and_can_make_all_calls_too_costly():
    request = api.route_example()
    report = api.run_routing(**request, strategy="gain", lossWeight=1, costWeight=0.5)
    assert report["decision"] == "review"
    assert report["gain"]["lossWeight"] == 1
    assert report["gain"]["costWeight"] == 0.5
    cheap = routing.estimate(report["policy"], routing.Fast("orders", {"margin": 0.2}, cost=0.02))
    assert cheap["net"] == pytest.approx(cheap["fix"] - cheap["loss"] - 0.01)
    assert cheap["call"]
    costly = routing.estimate(report["policy"], routing.Fast("orders", {"margin": 0.2}, cost=3))
    assert not costly["call"]
    denied = api.run_routing(**request, strategy="gain", costWeight=100)
    assert denied["decision"] == "keep_baseline"
    assert denied["policy"] is denied["validation"] is None


def test_gain_protects_fast_answers_even_with_an_overall_improvement():
    data = _sample()
    data["validation"].append(dict(data["validation"][0], id="v5", input="Change my order",
                                   expected="billing", required=False))
    report = api.run_routing(json.dumps(data), strategy="gain", maxCallPct=60)
    assert report["decision"] == "blocked" and report["policy"] is None
    stage = report["validation"]
    assert stage["correct"] > stage["fastCorrect"]
    assert stage["regressed"] == ["v5"]


@pytest.mark.parametrize("params", [
    {"strategy": "other"}, {"strategy": None}, {"strategy": []},
    {"lossWeight": 0.99}, {"lossWeight": 101}, {"lossWeight": True},
    {"costWeight": -0.1}, {"costWeight": 100.01}, {"costWeight": "0"},
])
def test_invalid_gain_parameters(params):
    with pytest.raises(api.Problem):
        api.run_routing(**api.route_example(), **({"strategy": "gain"} | params))


def test_gain_evidence_is_optional_and_separate_from_scored_cases():
    data = _sample_with_evidence()
    with pytest.raises(api.Problem, match="gain"):
        api.run_routing(json.dumps(data))
    report = api.run_routing(json.dumps(data), strategy="gain")
    assert report["development"]["total"] == 8
    assert report["validation"]["total"] == 4
    data["evidence"] = [None] * (5001 - 8 - 4)
    with pytest.raises(api.Problem, match="5,000"):
        api.run_routing(json.dumps(data), strategy="gain")


@pytest.mark.parametrize("evidence", [None, {}, [], "invalid"])
def test_gain_evidence_must_be_an_array(evidence):
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(_sample() | {"evidence": evidence}), strategy="gain")


@pytest.mark.parametrize("strategy", ["rules", "gain"])
def test_verification_can_preserve_a_fast_answer_without_refunding_the_call(strategy):
    payload = _sample()
    case = payload["validation"][2]
    case.update(expected=case["fast"], advantage=0.01)
    data = json.dumps(payload)
    unverified = api.run_routing(data, strategy=strategy)
    assert unverified["decision"] == "blocked"
    assert unverified["validation"]["regressed"] == ["v3"]
    report = api.run_routing(data, strategy=strategy, verify=True)
    assert report["decision"] == "review"
    assert report["verification"]["threshold"] > case["advantage"]
    stage = report["validation"]
    assert stage["correct"] == 4 and stage["fixed"] == ["v1"]
    assert stage["calls"] == 2 and stage["cost"] == pytest.approx(0.04)
    check = stage["verification"]
    assert check["beforeCorrect"] == unverified["validation"]["correct"] == 3
    assert check["accepted"] == ["v1"]
    assert check["rejected"] == check["protected"] == ["v3"]
    assert check["missed"] == check["missing"] == []
    assert case["input"] not in json.dumps(report)

    def predict(row):
        return routing.Fast(row["fast"], row["signals"], cost=row["cost"])

    def rerank(row, quick):
        return routing.Reranked(row["reranked"], row["advantage"])

    bound = routing.bind(json.loads(json.dumps(report["policy"])), predict, rerank)
    assert [bound(r)["response"] for r in payload["validation"]] == [
        r["expected"] for r in payload["validation"]
    ]


@pytest.mark.parametrize("explicit_null", [False, True])
def test_missing_post_call_evidence_blocks_a_required_correction(explicit_null):
    payload = _sample()
    if explicit_null:
        payload["validation"][0]["advantage"] = None
    else:
        del payload["validation"][0]["advantage"]
    assert api.run_routing(json.dumps(payload))["decision"] == "review"
    report = api.run_routing(json.dumps(payload), verify=True)
    assert report["decision"] == "blocked" and report["policy"] is None
    stage = report["validation"]
    assert stage["requiredFailed"] == ["v1"]
    assert stage["verification"]["missed"] == stage["verification"]["missing"] == ["v1"]


@pytest.mark.parametrize("flag", [None, 0, 1, "false"])
def test_verification_requires_a_boolean(flag):
    with pytest.raises(api.Problem):
        api.run_routing(**api.route_example(), verify=flag)


@pytest.mark.parametrize("value", [True, "0.9", []])
def test_verification_rejects_malformed_advantage(value):
    payload = _sample()
    payload["development"][0]["advantage"] = value
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(payload), verify=True)


def test_post_call_evidence_does_not_change_default_routing():
    data = _sample()
    baseline = api.run_routing(json.dumps(data))
    for split in ["development", "validation"]:
        for row in data[split]:
            del row["advantage"]
    assert api.run_routing(json.dumps(data), verify=False) == baseline


def test_post_call_advantage_is_reserved_in_pre_call_signals():
    data = _sample()
    for split in ["development", "validation"]:
        for row in data[split]:
            row["signals"]["Advantage"] = row.pop("advantage")
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(data))


def test_gain_learns_from_verified_outcomes_in_separate_evidence():
    payload = _sample_with_evidence()
    assert api.run_routing(json.dumps(payload), strategy="gain", verify=True)["decision"] == "review"
    for row in payload["evidence"]:
        del row["advantage"]
    data = json.dumps(payload)
    assert api.run_routing(data, strategy="gain")["decision"] == "review"
    verified = api.run_routing(data, strategy="gain", verify=True)
    assert verified["decision"] == "keep_baseline"
    assert verified["policy"] is verified["validation"] is None


def test_confidence_does_not_change_default_gain_replay():
    baseline = api.run_routing(json.dumps(_sample_with_evidence()), strategy="gain")
    data = json.dumps(_sample_with_confidence())
    assert api.run_routing(data, strategy="gain") == baseline
    assert api.run_routing(data, strategy="gain", reliability=False) == baseline


@pytest.mark.parametrize("verify", [False, True])
def test_small_evidence_sample_exports_a_working_policy_without_adjustments(verify):
    payload = _sample_with_confidence()
    report = api.run_routing(json.dumps(payload), strategy="gain", reliability=True, verify=verify)
    assert report["decision"] == "review"
    assert report["reliability"]["minSupport"] > len(payload["evidence"])
    assert ("verification" in report) == verify
    stage = report["validation"]
    assert stage["correct"] == 4 and stage["calls"] == 2
    assert stage["reliability"] == dict(adjusted=[], extraCalls=[], fixed=[], regressed=[])
    assert "My account is locked" not in json.dumps(report)
    for row in payload["validation"]:
        quick = routing.Fast(row["fast"], row["signals"], cost=row["cost"], confidence=row["confidence"])
        score = routing.estimate(report["policy"], quick)
        assert score["support"] == 4 and not score["adjusted"]
        assert score["baseNet"] == score["net"]
        assert score["call"] == (row["id"] in stage["fixed"])


@pytest.mark.parametrize("flag", [None, 0, 1, "false"])
def test_reliability_requires_a_boolean(flag):
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(_sample_with_confidence()), strategy="gain", reliability=flag)


def test_reliability_requires_gain_and_separate_evidence():
    payload = _sample_with_confidence()
    del payload["evidence"]
    for strategy in ("rules", "gain"):
        with pytest.raises(api.Problem):
            api.run_routing(json.dumps(payload), strategy=strategy, reliability=True)
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(payload | {"evidence": []}), strategy="gain", reliability=True)


@pytest.mark.parametrize("split", ["development", "evidence", "regression", "validation"])
def test_reliability_requires_confidence_on_each_split(split):
    payload = _sample_with_confidence()
    payload["regression"] = [dict(payload["validation"][3], id="r1", input="Remember my password")]
    del payload[split][0]["confidence"]
    with pytest.raises(api.Problem, match="confidence"):
        api.run_routing(json.dumps(payload), strategy="gain", reliability=True)


@pytest.mark.parametrize("value", [None, True, -0.1, 1.1, "0.5"])
def test_reliability_rejects_invalid_confidence(value):
    payload = _sample_with_confidence()
    payload["development"][0]["confidence"] = value
    with pytest.raises(api.Problem, match="confidence"):
        api.run_routing(json.dumps(payload), strategy="gain", reliability=True)
