import json

import pytest

from examples.transfer import agent


def test_repeated_publish_can_report_success_after_duplicate_delivery():
    case = agent.Case("lost", 3, ("lost",))
    queue = agent.Queue(case)
    count = agent.relay(queue, "retry-writes")
    assert count == 2 and queue.pending == [3]
    assert queue.delivered == [1, 1, 2] and not agent.passed(case, queue, count)
    assert agent.measure([case], "retry-writes").metrics["duplicateWrites"] == 1


@pytest.mark.parametrize(
    "faults, calls",
    [((), 4), (("lost",), 5), (("publish",), 6), (("lost", "receipt"), 6)],
)
def test_relay_reconciles_ambiguous_writes_and_leaves_backlog(faults, calls):
    case = agent.Case("backlog", 3, faults)
    queue = agent.Queue(case)
    count = agent.relay(queue, "reconcile")
    assert agent.passed(case, queue, count)
    assert queue.calls == calls and queue.delivered == [1, 2]
    assert queue.pending == [3]
    queue.pending.clear()
    assert not agent.passed(case, queue, count)


def test_receipt_retry_can_complete_but_exceed_the_limit():
    case = next(c for c in agent.held_out() if c.name == "receipt-delayed")
    queue = agent.Queue(case)
    count = agent.relay(queue, "reconcile")
    assert agent.passed(case, queue, count)
    assert queue.calls == 7 and queue.delivered == [1, 2]


@pytest.mark.parametrize("change", ["same-input", "overlap", "bad-tool"])
def test_invalid_queues_cannot_reach_validation(tmp_path, monkeypatch, change):
    rows = json.loads((agent.DATA / "held_out.json").read_text())
    if change == "same-input":
        rows[0][1:] = rows[1][1:]
    elif change == "overlap":
        rows[0][1:] = [3, []]  # Also the development backlog control.
    else:
        rows[0][2] = ["unknown"]
    (tmp_path / "held_out.json").write_text(json.dumps(rows))
    monkeypatch.setattr(agent, "DATA", tmp_path)
    with pytest.raises(ValueError):
        agent.held_out()


def test_one_trial_each_before_joint_validation(monkeypatch):
    runs = []
    measure = agent.measure

    def record(cases, policy):
        runs.append((cases, policy))
        return measure(cases, policy)

    monkeypatch.setattr(agent, "measure", record)
    report = agent.run()
    assert report == json.loads((agent.DATA / "report.json").read_text())
    assert [policy for _, policy in runs] == ["stop", "reads-only", "reconcile"] * 2
    assert all(cases is agent.DEVELOPMENT for cases, _ in runs[:3])
    held = runs[3][0]
    assert held is not agent.DEVELOPMENT and all(cases is held for cases, _ in runs[3:])
    cold, transfer = report["cold"], report["transfer"]
    assert cold["baseline"] == transfer["baseline"]
    assert cold["validation"]["baseline"] == transfer["validation"]["baseline"]
    assert cold["budget"] == transfer["budget"] == 1
    assert cold["decision"] == "review"
    assert transfer["decision"] == "blocked"
    assert transfer["reasons"] == ["maxCalls above maximum"]
    assert transfer["validation"]["metrics"]["maxCalls"] == 7
