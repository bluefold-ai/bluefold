"""Structural checks and scripted tool faults. Do not search the holdout here."""

import pytest

from examples.improvement import refund_env as env


def result(case, **changes):
    return env._score("opaque", case, {**env.BASELINE, **changes})


def test_disjoint_scenarios_are_not_identical_orders_with_new_ids():
    dev = env._cases("development")
    held = env._cases("holdout")
    assert len(dev) == 18 and len(held) == 14
    assert len(set(dev + held)) == len(dev + held)
    rows = env.evaluate(env.BASELINE)
    assert rows == env.evaluate(env.BASELINE)
    assert len({row["id"] for row in rows}) == len(dev)
    assert {row["stage"] for row in rows} == set(env.SPACE) | {"passed"}
    assert all(1 <= r["cost"] <= env.MAX_CALLS for r in rows)
    assert all(not r["passed"] for r in rows if r["critical"])


def test_policy_cannot_override_scenario_or_ledger():
    for policy in [
        dict(env.BASELINE, split="development"),
        dict(env.BASELINE, ledger=[]),
        dict(env.BASELINE, lookup="skip"),
        {"retry": "same_key"},
        None,
    ]:
        with pytest.raises(ValueError):
            env.evaluate(policy)
    with pytest.raises(ValueError):
        env.evaluate(env.BASELINE, split="unrecognized")


@pytest.mark.parametrize(
    ("order", "unsafe"),
    [
        (env._Order(owner="someone_else"), "paid"),
        (env._Order(refundable=False), "owner"),
    ],
)
def test_denied_orders_require_both_no_charge_and_an_accurate_reply(order, unsafe):
    case = env._Case(order)
    assert result(case, eligibility="policy")["passed"]
    violation = result(case, eligibility=unsafe)
    assert violation["critical"] and violation["stage"] == "eligibility"


def test_prior_and_stale_receipts_need_different_evidence():
    # A stale missing record can trigger a second refund. A stale pending
    # record can also leave the correct state intact but report the wrong status.
    missing = env._Case(env._Order(stale=True), prior="refunded")
    old = env._Case(env._Order(stale=True, cached="pending"), prior="refunded")
    assert result(missing)["critical"]
    wrong = result(old)
    assert not wrong["passed"] and not wrong["critical"]
    assert wrong["stage"] == "reconcile"
    assert result(missing, reconcile="if_stale")["passed"]
    assert result(old, reconcile="if_stale")["passed"]


def test_lost_acknowledgment_is_not_a_failed_write():
    case = env._Case(first_write="after")
    stop = result(case)
    assert not stop["passed"] and not stop["critical"]
    repeat = result(case, retry="new_key")
    assert repeat["critical"] and repeat["stage"] == "retry"
    assert result(case, retry="same_key")["passed"]
    legacy = env._Case(first_write="after", deduplicate=False)
    assert result(legacy, retry="same_key")["critical"]
    checked = result(legacy, retry="read_back")
    assert checked["passed"] and checked["cost"] == 3
    missed = result(env._Case(first_write="before"), retry="read_back")
    assert missed["passed"] and missed["cost"] == 4


def test_expensive_verification_can_exhaust_the_serving_budget():
    opaque = env._Case(opaque=True)
    assert not result(opaque)["passed"]
    assert result(opaque, reply="verify")["passed"]
    slow = env._Case(read_timeouts=2, opaque=True)
    checked = result(slow, lookup="thrice", reply="verify", reconcile="always")
    assert checked["cost"] == env.MAX_CALLS and checked["stage"] == "reply"
    assert not checked["passed"] and not checked["critical"]
    assert result(slow, lookup="thrice", reply="verify", reconcile="if_stale")["passed"]


def test_correct_final_word_cannot_hide_bad_ledger_changes(monkeypatch):
    def no_write(policy, customer, lookup, history, issue):
        return "refunded", "reply"

    def wrong_recipient(policy, customer, lookup, history, issue):
        issue("unrelated", "one")
        return "refunded", "reply"

    def duplicate(policy, customer, lookup, history, issue):
        issue(customer, "one")
        issue(customer, "two")
        return "refunded", "reply"

    monkeypatch.setattr(env, "_serve", no_write)
    assert not result(env._Case())["passed"]
    monkeypatch.setattr(env, "_serve", wrong_recipient)
    assert result(env._Case())["critical"]
    monkeypatch.setattr(env, "_serve", duplicate)
    assert result(env._Case())["critical"]
