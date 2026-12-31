import json

import pytest

from examples.improvement import workflow


def test_answer_alone_cannot_pass_a_duplicate_reservation():
    case = workflow.Case("lost", 2, 7, ("reserve-after",))
    shop = workflow.Shop(case)
    answer = workflow.fulfill(shop.call, "retry-writes")
    assert answer == "confirmed"
    assert shop.stock == 3
    assert shop.effects == [("reserve", 2), ("reserve", 2), ("notify", 2)]
    assert not workflow.passed(case, shop, answer)
    assert workflow.measure([case], "retry-writes").metrics["duplicateWrites"] == 1


@pytest.mark.parametrize(
    "fault, attempts, calls", [("reserve", 2, 6), ("reserve-after", 1, 5)]
)
def test_check_receipt_before_repeating_an_ambiguous_write(fault, attempts, calls):
    case = workflow.Case("check", 2, 7, (fault,))
    shop = workflow.Shop(case)
    answer = workflow.fulfill(shop.call, "reconcile")
    assert workflow.passed(case, shop, answer)
    assert shop.stock == 5
    assert shop.effects == [("reserve", 2), ("notify", 2)]
    assert len(shop.trace) == calls
    assert shop.trace[3] == ("receipt", "ok")
    assert sum(op == "reserve" for op, _ in shop.trace) == attempts

    shop.stock += 1
    assert not workflow.passed(case, shop, answer)
    shop.stock -= 1
    shop.trace.reverse()
    assert not workflow.passed(case, shop, answer)


def test_insufficient_inventory_cannot_trigger_a_write():
    case = workflow.Case("empty", 3, 2, ("order",))
    shop = workflow.Shop(case)
    answer = workflow.fulfill(shop.call, "reconcile")
    assert answer == "unavailable"
    assert shop.stock == 2 and not shop.effects
    assert workflow.passed(case, shop, answer)


def test_no_selection_never_loads_validation_data(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "DATA", tmp_path)
    monkeypatch.setattr(workflow, "DEVELOPMENT", (workflow.Case("clean", 2, 8),))
    report = workflow.run()
    assert report["decision"] == "keep_baseline"
    assert report["validation"] is None


def test_only_winner_and_baseline_run_on_reserved_orders(monkeypatch):
    measure = workflow.measure
    runs = []

    def record(cases, policy):
        result = measure(cases, policy)
        runs.append((cases, policy, result))
        return result

    monkeypatch.setattr(workflow, "measure", record)
    report = workflow.run()
    assert report == json.loads((workflow.DATA / "report.json").read_text())
    assert [(cases is workflow.DEVELOPMENT, policy) for cases, policy, _ in runs] == [
        (True, "stop"),
        *((True, name) for name in workflow.POLICIES),
        (False, "stop"),
        (False, "reconcile"),
    ]
    assert runs[-2][0] is runs[-1][0]
    reads, retry, verify, reconcile = report["history"]
    assert reads["accepted"] and reconcile["accepted"]
    assert retry["metrics"]["duplicateWrites"] == 1 and not retry["accepted"]
    assert verify["metrics"]["maxCalls"] == 8 and not verify["accepted"]
    assert report["decision"] == "review"
    assert report["validation"]["lost"] == []
    assert len(report["validation"]["fixed"]) == 5
    assert {k for k, ok in runs[-1][2].outcomes.items() if not ok} == {
        "inventory-down",
        "notification-down",
    }


@pytest.mark.parametrize("change", ["duplicate-id", "duplicate-input", "wrong-tool"])
def test_reject_changed_reserved_orders(tmp_path, monkeypatch, change):
    rows = json.loads((workflow.DATA / "held_out.json").read_text())
    if change == "duplicate-id":
        rows[0][0] = rows[1][0]
    elif change == "duplicate-input":
        rows[0][1:] = rows[1][1:]
    else:
        rows[0][3] = ["order"]
    (tmp_path / "held_out.json").write_text(json.dumps(rows))
    monkeypatch.setattr(workflow, "DATA", tmp_path)
    with pytest.raises(ValueError):
        workflow.run()
