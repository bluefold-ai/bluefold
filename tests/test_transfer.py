import json

import pytest

from bluefold.engine import Problem
from yoomi import improvement, transfer
from yoomi.improvement import Goal, Measurement

GOAL = Goal(maximums={"work": 5})
DEFAULTS = dict(goal=GOAL, project="target", protocol="local-v1")
METHODS = ("first", "next", "last")


def cases(count, part="development", work=4):
    return Measurement({f"{part}-{i}": i < count for i in range(4)}, {"work": work})


def report():
    return improvement.optimize(
        cases(1),
        {
            "first": lambda: cases(3, work=6),
            "next": lambda: cases(2),
            "last": lambda: cases(3),
        },
        goal=GOAL,
        validate=lambda name: (cases(2, "reserved"), cases(0, "reserved")),
    )


def source(project="source"):
    return transfer.summarize(report(), project=project, protocol="local-v1")


def test_summary_never_uses_reserved_outcomes_or_exposes_project_data():
    row = report()
    assert row["decision"] == "blocked"
    expected = source()
    row.update(validation=object(), decision="review", reasons=["sensitive note"])
    row["history"][0]["reasons"] = ["another sensitive note"]
    assert transfer.summarize(row, project="source", protocol="local-v1") == expected
    wire = json.dumps(expected)
    for key in (
        *METHODS,
        "work",
        "source",
        "local-v1",
        "development-",
        "reserved",
        "note",
    ):
        assert key not in wire
    assert sorted(expected["votes"].values()) == ["accepted", "rejected", "selected"]


def test_positive_unknown_negative_priority_and_deduplication():
    old = source()
    plan = transfer.plan((*METHODS, "untested"), sources=[old, old], **DEFAULTS)
    assert plan["transfer"] == ["last", "next", "untested", "first"]
    assert plan["evidence"]["last"] == dict(
        accepted=1, projects=1, selected=1, rejected=0
    )
    assert not plan["evidence"]["untested"]["projects"]
    plan = transfer.plan(METHODS, sources=[source("a"), source("b")], **DEFAULTS)
    assert plan["evidence"]["first"]["rejected"] == 2


@pytest.mark.parametrize(
    "change",
    [
        {"project": "source"},
        {"protocol": "local-v2"},
        {"goal": Goal(maximums={"work": 4})},
        {"goal": Goal(metric="correct", maximums={"work": 5})},
        {"goal": Goal(direction="minimize", maximums={"work": 5})},
        {"goal": Goal(target=90, maximums={"work": 5})},
        {"goal": Goal(minimums={"work": 5})},
        {"goal": Goal(max_increase_pct={"work": 5})},
    ],
)
def test_mismatch_or_own_project_keeps_original_order(change):
    plan = transfer.plan(METHODS, sources=[source()], **(DEFAULTS | change))
    assert plan["transfer"] == list(METHODS)
    assert not any(e["projects"] for e in plan["evidence"].values())


def test_registry_is_local_and_budget_is_enforced_before_building():
    called = []

    def use(name):
        called.append(name)
        return cases(2)

    result = transfer.optimize(
        cases(1),
        {name: lambda name=name: use(name) for name in ("unseen", "next")},
        **DEFAULTS,
        sources=[source()],
        budget=1,
        validate=lambda name: (cases(1, "fresh"), cases(3, "fresh", 6)),
    )
    assert called == ["next"]
    assert result["selected"] == "next" and result["decision"] == "blocked"
    assert result["validation"]["reasons"] == ["work above maximum"]


def test_local_memory_supports_new_processes_without_sharing_current_project(tmp_path):
    memory = tmp_path / "shared.json"
    candidates = {"first": lambda: cases(0), "next": lambda: cases(3)}
    transfer.optimize(cases(1), candidates, memory=memory, **DEFAULTS)
    snapshot = memory.read_text()
    assert "development-" not in snapshot and "first" not in snapshot
    other = dict(DEFAULTS, project="other", goal=Goal(maximums={"work": 5.0}))
    fresh = transfer.optimize(cases(1), candidates, budget=1, **other)
    assert fresh["decision"] == "keep_baseline"
    reused = transfer.optimize(cases(1), candidates, memory=memory, budget=1, **other)
    assert reused["selected"] == "next" and reused["decision"] == "needs_validation"
    again = transfer.optimize(cases(1), candidates, memory=memory, budget=1, **other)
    assert again["plan"] == reused["plan"]
    assert len(json.loads(memory.read_text())["records"]) == 2
    assert (
        transfer.optimize(
            cases(4), candidates, memory=memory, **dict(other, goal=Goal(target=100))
        )["stop"]
        == "goal"
    )
    assert len(json.loads(memory.read_text())["records"]) == 2


def test_no_memory_write_on_failure_or_over_unrelated_data(tmp_path):
    memory = tmp_path / "shared.json"

    def fail():
        raise RuntimeError("aborted")

    with pytest.raises(RuntimeError):
        transfer.optimize(cases(1), {"first": fail}, memory=memory, **DEFAULTS)
    assert not memory.exists()
    for contents in ("{", "[]", '{"records": [], "other": 2}'):
        memory.write_text(contents)
        with pytest.raises(Problem):
            transfer.optimize(cases(1), {"first": fail}, memory=memory, **DEFAULTS)
        assert memory.read_text() == contents


def test_paired_trial_only_opens_validation_after_both_development_decisions():
    calls = []

    def evaluate(split, names):
        calls.append((split, names))
        if split == "development":
            return cases(1), {"first": cases(3), "last": cases(4)}
        return cases(1, split), {"first": cases(2, split), "last": cases(4, split, 6)}

    result = transfer.compare_one(evaluate, METHODS, sources=[source()], **DEFAULTS)
    assert calls == [
        ("development", ("first", "last")),
        ("validation", ("first", "last")),
    ]
    assert (
        result["cold"]["decision"] == "review"
        and result["transfer"]["decision"] == "blocked"
    )
    assert all(len(result[arm]["history"]) == 1 for arm in ("cold", "transfer"))


@pytest.mark.parametrize("success", [False, True])
def test_tied_schedules_run_once_per_split_and_skip_ineligible_trials(success):
    calls = []

    def evaluate(split, names):
        calls.append((split, names))
        return cases(1, split), {"first": cases(2 if success else 1, split)}

    result = transfer.compare_one(evaluate, METHODS, sources=[], **DEFAULTS)
    assert result["cold"] == result["transfer"]
    assert calls == [("development", ("first",))] + (
        [("validation", ("first",))] if success else []
    )


def test_reject_unrequested_evaluations_and_inconsistent_source():
    with pytest.raises(Problem):
        transfer.compare_one(
            lambda *_: (cases(1), {"x": cases(2)}), METHODS, sources=[], **DEFAULTS
        )
    bad = source()
    with pytest.raises(Problem):
        transfer.plan(METHODS, sources=[bad | {"raw": "not permitted"}], **DEFAULTS)
    with pytest.raises(Problem):
        transfer.plan(METHODS, sources=[bad, bad | {"votes": {}}], **DEFAULTS)
    invalid = report()
    invalid["history"][0]["accepted"] = True
    with pytest.raises(Problem):
        transfer.summarize(invalid, project="old", protocol="local-v1")


def test_write_failure_preserves_completed_validation(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("Disk full")

    monkeypatch.setattr(transfer, "write_json", fail)
    result = transfer.optimize(
        cases(1),
        {"one": lambda: cases(2)},
        **DEFAULTS,
        memory=tmp_path / "records.json",
        validate=lambda _: (cases(1, "fresh"), cases(2, "fresh")),
    )
    assert result["decision"] == "review" and result["validation"]["accepted"]
    assert "memoryWarning" in result


def test_batched_cost_is_visible_even_if_baseline_already_satisfies_target():
    settings = dict(DEFAULTS, goal=Goal(target=75))
    result = transfer.compare_one(
        lambda split, names: (cases(3), {"first": cases(4)}),
        METHODS,
        **settings,
        sources=[],
    )
    assert result["plan"]["measuredWithoutSelection"] == {
        "cold": "first",
        "transfer": "first",
    }
    assert not result["transfer"]["history"]
    direct = transfer.optimize(
        cases(3), {"one": lambda: pytest.fail("No need to call evaluator")}, **settings
    )
    assert not direct["history"]


def test_three_project_replay_uses_one_trial_for_each_arm():
    from examples.transfer.__main__ import describe, reports

    audits = reports()
    assert len(audits) == 3
    for pair in audits.values():
        assert pair["cold"]["baseline"] == pair["transfer"]["baseline"]
        assert pair["cold"]["goal"] == pair["transfer"]["goal"]
        for arm in ("cold", "transfer"):
            row = pair[arm]
            assert row["budget"] == len(row["history"]) == 1
            assert row["history"][0]["name"] == pair["plan"][arm][0]
            assert row["decision"] in describe(row)
