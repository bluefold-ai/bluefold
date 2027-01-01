"""Joint shortlist and dispatch decisions under an end-to-end latency budget."""

import json

import pytest

from bluefold import api
from bluefold.engine import Problem
from yoomi import routing


def cases(prefix, size=3):
    rows = []
    for i in range(size):
        # The alternative recovers access and keeps billing. The third
        # request must bypass a slow call that would lose a fast pass.
        expected, alternative, bypass = (
            ("access", "access", False),
            ("billing", "billing", False),
            ("orders", "access", True),
        )[i % 3]
        rows.append(
            dict(
                id=f"{prefix}{i}",
                input=f"request {prefix}{i}",
                expected=expected,
                fast="orders",
                required=expected == "billing",
                signals={"agreement": int(bypass)},
                confidence=0.8 if bypass else 0.2,
                candidates=["orders", "billing", "shipping"],
                reranked="billing",
                advantage=1,
                cost=3,
                fastMs=1,
                elapsedMs=300 if bypass else 26,
                variants={
                    "other": dict(
                        candidates=["orders", alternative],
                        reranked=alternative,
                        cost=2,
                        advantage=2,
                        elapsedMs=250 if bypass else 20,
                    )
                },
            )
        )
    return rows


def run(**kwargs):
    options = dict(
        strategy="joint",
        max_call_pct=100,
        max_p95_ms=120,
        verify=True,
        reliability=True,
        evidence=cases("e"),
        regression=lambda: cases("r"),
        validation=lambda: cases("v"),
    )
    return routing.run(cases("d"), **(options | kwargs))


def closed(*args):
    pytest.fail("Unexpected dispatch or access to validation")


@pytest.mark.parametrize("verify,reliability", [(False, False), (True, True)])
def test_joint_policy_frozen_before_validation_and_replayed_by_api(verify, reliability):
    selected = []

    def validate():
        assert len(selected) == 1 and selected[0]["variant"] == "other"
        selected[0]["variant"] = "fixed"
        return cases("v")

    report = run(
        verify=verify,
        reliability=reliability,
        on_selected=selected.append,
        validation=validate,
    )
    assert report["decision"] == "review"
    joint = report["joint"]
    assert joint["selected"] == "other" and joint["maxP95Ms"] == 120
    trials = {t["name"]: t for t in joint["trials"]}
    assert set(trials) == {"fixed", "other"}
    assert trials["other"]["eligible"] and trials["other"]["correct"] == 3
    assert trials["other"]["calls"] == 2 and trials["other"]["cost"] == 4
    assert trials["other"]["p95Ms"] == 20
    for key, prefix in (("development", "d"), ("regression", "r"), ("validation", "v")):
        stage = report[key]
        assert stage["correct"] == 3 and stage["calls"] == 2 and stage["cost"] == 4
        delta = stage["joint"]
        assert delta["p95Ms"] == delta["replayP95Ms"] == 20
        assert delta["measured"] is False
        assert delta["fixedHits"] == 2 and delta["hits"] == 3
        assert delta["recovered"] == [prefix + "0"] and delta["lost"] == []
    assert report["policy"]["variant"] == "other"
    assert report["policy"]["schema"] == "yoomi-rerank-joint-v1"
    assert "request " not in json.dumps(report)
    payload = dict(
        development=cases("d"),
        regression=cases("r"),
        validation=cases("v"),
        evidence=cases("e"),
    )
    replay = api.run_routing(
        json.dumps(payload),
        strategy="joint",
        maxCallPct=100,
        maxP95Ms=120,
        verify=verify,
        reliability=reliability,
    )
    assert replay == dict(report, example=False)


def quick(agreement=0):
    return routing.Fast(
        "orders",
        {"agreement": agreement},
        context="original",
        cost=3,
        confidence=0.2,
        variants={"other": routing.Expansion(2, "replacement")},
    )


def test_json_round_trip_selects_context_and_charges_selected_cost_only():
    policy = json.loads(json.dumps(run()["policy"]))
    plan = routing.estimate(policy, quick())
    assert plan["call"] and plan["variant"] == "other" and plan["cost"] == 2
    bypass = routing.estimate(policy, quick(1))
    assert not bypass["call"] and bypass["cost"] == 0
    calls = []

    def slow(_, result):
        calls.append((result.context, result.cost))
        return routing.Reranked("access", 2)

    predict = routing.bind(policy, quick, slow, max_cost=2)
    policy["variant"] = "fixed"
    assert not predict(1)["called"]
    assert predict(0)["response"] == "access"
    assert predict(0)["limited"]
    assert calls == [("replacement", 2)]


def test_known_latency_veto_can_choose_fixed_without_using_new_inputs_for_selection():
    known = cases("r")
    known[1]["variants"]["other"]["elapsedMs"] = 121
    report = run(regression=lambda: known)
    assert report["decision"] == "review"
    assert report["joint"]["selected"] == "fixed"
    assert report["regression"]["joint"]["p95Ms"] == 26
    policy = report["policy"]
    assert routing.estimate(policy, quick())["cost"] == 3
    predict = routing.bind(
        policy, quick, lambda _, result: routing.Reranked(result.context, 2)
    )
    assert predict(0)["response"] == "original"


@pytest.mark.parametrize("failure", ["call", "bypass", "required", "budget"])
def test_ineligible_candidates_never_open_validation(failure):
    known = cases("r")
    if failure == "call":
        known[1]["elapsedMs"] = known[1]["variants"]["other"]["elapsedMs"] = 130
    elif failure == "bypass":
        known[2]["fastMs"] = 130
    elif failure == "required":
        known[1]["expected"] = "outside"
    report = run(
        regression=lambda: known,
        max_call_pct=0 if failure == "budget" else 100,
        validation=closed,
        on_selected=closed,
    )
    assert report["decision"] in ("blocked", "keep_baseline")
    assert report["policy"] is report["validation"] is None


@pytest.mark.parametrize("score", [None, 1.4])
def test_verification_uses_its_own_score_and_never_refits_on_validation(score):
    known = cases("r")
    # At the original floor of 2 this required correction would be rejected.
    known[1]["variants"]["other"]["advantage"] = 1.6
    check = cases("v")
    check[1]["advantage"] = 2
    variant = check[1]["variants"]["other"]
    if score is None:
        del variant["advantage"]
    else:
        variant["advantage"] = score
    report = run(regression=lambda: known, validation=lambda: check)
    assert report["joint"]["selected"] == "other"
    assert report["verification"]["threshold"] == 1.5
    assert report["regression"]["requiredFailed"] == []
    assert report["validation"]["verification"]["rejected"] == ["v1"]
    assert report["decision"] == "blocked" and report["policy"] is None


@pytest.mark.parametrize(
    "count,decision,p95", [(19, "blocked", 120.01), (20, "review", 120)]
)
def test_validation_uses_nearest_rank_including_bypasses_and_does_not_refit(
    count, decision, p95
):
    check = cases("v", count)
    check[2]["fastMs"] = 120.01
    check[0]["variants"]["other"]["elapsedMs"] = 120
    chosen = []
    report = run(validation=lambda: check, on_selected=chosen.append)
    assert len(chosen) == 1 and chosen[0]["variant"] == "other"
    assert report["validation"]["correct"] == count
    assert report["validation"]["joint"]["p95Ms"] == p95
    assert report["decision"] == decision
    assert (report["policy"] is None) == (decision == "blocked")


def test_lost_candidate_cannot_silently_drop_a_required_answer():
    check = cases("v")
    check[1]["variants"]["other"].update(
        candidates=["orders", "access"], reranked="access"
    )
    report = run(validation=lambda: check)
    assert report["decision"] == "blocked" and report["policy"] is None
    assert report["validation"]["requiredFailed"] == ["v1"]
    assert report["validation"]["joint"]["lost"] == ["v1"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_p95_ms", None),
        ("max_p95_ms", 0),
        ("max_p95_ms", -1),
        ("max_p95_ms", float("inf")),
        ("max_p95_ms", True),
        ("recall", True),
        ("evidence", None),
    ],
)
def test_invalid_joint_options_fail_before_opening_fresh_cases(key, value):
    with pytest.raises(Problem):
        run(**{key: value}, validation=closed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("fastMs", False),
        ("elapsedMs", float("nan")),
        ("cost", None),
        ("candidates", []),
        ("variants", {}),
        ("variants", []),
        ("variants", {"other": "bad"}),
    ],
)
def test_validate_evidence_too(field, value):
    data = cases("e")
    data[0][field] = value
    with pytest.raises(Problem):
        run(evidence=data, validation=closed)


@pytest.mark.parametrize("names", [["fixed"], ["other name"], list("abcde")])
def test_invalid_or_excessive_variant_names(names):
    data, evidence = cases("d"), cases("e")
    for row in data + evidence:
        row["variants"] = dict.fromkeys(names, row["variants"]["other"])
    with pytest.raises(Problem):
        routing.run(data, strategy="joint", max_p95_ms=120, evidence=evidence)


@pytest.mark.parametrize(
    "change",
    [
        {"elapsedMs": -1},
        {"cost": True},
        {"advantage": float("nan")},
        {"candidates": ["access"]},
        {"candidates": ["orders", "access", "orders"]},
        {"reranked": "missing"},
        {"signals": {"leak": 1}},
        {"expected": "orders"},
    ],
)
def test_bad_variant_in_one_case_is_rejected(change):
    check = cases("r")
    check[0]["variants"]["other"].update(change)
    with pytest.raises(Problem):
        run(regression=lambda: check, validation=closed)


def test_same_variants_required_even_in_validation():
    check = cases("v")
    for r in check:
        r["variants"] = {"renamed": r["variants"]["other"]}
    with pytest.raises(Problem):
        run(validation=lambda: check)


@pytest.mark.parametrize(
    "change",
    [
        {"variant": ""},
        {"variant": []},
        {"maxP95Ms": -1},
        {"maxP95Ms": True},
        {"route": {}},
        {"extra": "not part of a policy"},
    ],
)
def test_malformed_export_is_rejected_before_dispatch(change):
    policy = run()["policy"] | change
    with pytest.raises(Problem):
        routing.estimate(policy, quick())
    with pytest.raises(Problem):
        routing.bind(policy, closed, closed)


def test_missing_selected_variant_does_not_fall_back_to_another_list():
    policy = run()["policy"]
    missing = routing.Fast("orders", {"agreement": 0}, confidence=0.2)
    with pytest.raises(Problem):
        routing.estimate(policy, missing)
    with pytest.raises(Problem):
        routing.bind(policy, lambda _: missing, closed)("request")


def test_p95_budget_and_variant_fields_are_opt_in():
    plain = cases("d")
    for row in plain:
        for field in ("variants", "fastMs", "elapsedMs"):
            del row[field]
    for strategy in ("rules", "gain"):
        with pytest.raises(Problem):
            routing.run(cases("d"), strategy=strategy)
        with pytest.raises(Problem):
            routing.run(plain, strategy=strategy, max_p95_ms=100)
        assert "joint" not in routing.run(plain, strategy=strategy)
