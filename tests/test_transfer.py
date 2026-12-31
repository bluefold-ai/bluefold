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
        {"goal": Goal(maximums={"work": 5}, min_gain=1)},
        {"goal": Goal(maximums={"work": 5}, max_regressions=1)},
    ],
)
def test_mismatch_or_own_project_keeps_original_order(change):
    plan = transfer.plan(METHODS, sources=[source()], **(DEFAULTS | change))
    assert plan["transfer"] == list(METHODS)
    assert not any(e["projects"] for e in plan["evidence"].values())


def test_development_target_miss_cannot_displace_a_local_success():
    goal = Goal(target=100)
    old = improvement.optimize(cases(1), {"partial": lambda: cases(2)}, goal=goal)
    assert old["decision"] == "blocked"
    old.update(decision="review", reasons=[], validation=object())
    summary = transfer.summarize(old, project="other", protocol="local-v1")
    result = transfer.optimize(
        cases(1),
        {"full": lambda: cases(4), "partial": lambda: cases(2)},
        sources=[summary],
        budget=1,
        **dict(DEFAULTS, goal=goal),
    )
    assert result["selected"] == "full"
    assert result["plan"]["evidence"]["partial"] == dict(
        projects=0, accepted=0, selected=0, rejected=0, neutral=1
    )


def test_eligibility_uses_initial_baseline_and_preserves_blockers():
    old = improvement.optimize(
        cases(1),
        {
            "best": lambda: cases(3),
            "good": lambda: cases(2),
            "blocked": lambda: Measurement(
                cases(2).outcomes, {"work": 4}, blockers=("No strict improvement",)
            ),
            "too-costly": lambda: cases(2, work=6),
        },
        goal=GOAL,
    )
    assert not old["history"][1]["accepted"] and old["history"][1]["eligible"]
    summary = transfer.summarize(old, project="other", protocol="local-v1")
    order = transfer.plan(
        ("blocked", "too-costly", "new", "good"), sources=[summary], **DEFAULTS
    )
    assert order["transfer"] == ["good", "new", "blocked", "too-costly"]
    assert order["evidence"]["good"] == dict(
        projects=1, accepted=1, selected=0, rejected=0
    )


def test_eligible_trial_can_meet_target_even_if_incumbent_missed_it():
    goal = Goal(target=75)
    old = improvement.optimize(
        cases(1),
        {
            "partial": lambda: Measurement(
                {f"development-{i}": i in (0, 3) for i in range(4)}
            ),
            "full": lambda: cases(3),
        },
        goal=goal,
    )
    summary = transfer.summarize(old, project="other", protocol="local-v1")
    order = transfer.plan(
        ("partial", "full"), sources=[summary], **dict(DEFAULTS, goal=goal)
    )
    assert order["transfer"] == ["full", "partial"]
    assert order["evidence"]["full"]["selected"] == 0


def test_allowances_match_only_equivalent_profiles_and_count_baseline_losses():
    def outcome(*ids):
        return Measurement({str(i): i in ids for i in range(6)})

    goal = Goal(max_regressions=1, min_gain=25)
    old = improvement.optimize(
        outcome(0),
        {
            "first": lambda: outcome(0, 1, 2),
            "next": lambda: outcome(2, 3, 4, 5),
        },
        goal=goal,
    )
    assert old["selected"] == "next"
    assert old["history"][1]["lost"] == ["0", "1"]
    assert old["history"][1]["regressed"] == ["0"]
    summary = transfer.summarize(old, project="other", protocol="local-v1")
    settings = dict(DEFAULTS, goal=Goal(max_regressions=1, min_gain=25.0))
    assert (
        transfer.plan(METHODS, sources=[summary], **settings)["transfer"][0] == "next"
    )
    old["history"][1]["regressed"] = ["a", "b"]
    with pytest.raises(Problem):
        transfer.summarize(old, project="other", protocol="local-v1")


def test_satisfying_a_target_has_its_own_profile():
    goal = Goal(target=75, maximums={"work": 5}, satisfy=True)
    old = improvement.optimize(cases(4, work=7), {"last": lambda: cases(4)}, goal=goal)
    summary = transfer.summarize(old, project="other", protocol="local-v1")
    settings = dict(DEFAULTS, goal=goal, sources=[summary])
    assert transfer.plan(METHODS, **settings)["transfer"][0] == "last"
    settings["goal"] = Goal(target=75, maximums={"work": 5})
    assert transfer.plan(METHODS, **settings)["transfer"] == list(METHODS)


def test_equal_positive_and_negative_votes_lose_the_winner_tiebreaker():
    old = improvement.optimize(cases(1), {"last": lambda: cases(0)}, goal=GOAL)
    rejection = transfer.summarize(old, project="other", protocol="local-v1")
    order = transfer.plan(("new", "last"), sources=[source(), rejection], **DEFAULTS)
    assert order["evidence"]["last"]["selected"] == 1
    assert order["transfer"] == order["cold"]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_project_minimum(bad):
    with pytest.raises(Problem):
        transfer.plan(METHODS, min_projects=bad, **DEFAULTS)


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


def test_preview_matches_both_runners_and_requires_distinct_projects(tmp_path):
    path = tmp_path / "new" / "history.json"
    options = dict(DEFAULTS, memory=path, min_projects=2)
    assert transfer.plan(METHODS, **options)["transfer"] == list(METHODS)
    assert not path.parent.exists()
    path.parent.mkdir()
    path.write_text(json.dumps({"schema": source()["schema"], "records": [source()]}))
    snapshot = path.read_bytes()
    preview = transfer.plan(METHODS, sources=[source()], **options)
    assert preview["transfer"] == list(METHODS)
    assert preview["minProjects"] == 2
    assert (
        transfer.plan(METHODS, sources=[source("second")], **options)["transfer"][0]
        == "last"
    )
    pair = transfer.compare_one(
        lambda split, names: (cases(1), {"first": cases(0)}), METHODS, **options
    )
    assert pair["plan"] == preview
    assert path.read_bytes() == snapshot and list(path.parent.iterdir()) == [path]
    result = transfer.optimize(
        cases(1), {name: lambda: cases(0) for name in METHODS}, budget=1, **options
    )
    assert result["plan"] == preview


def test_legacy_votes_are_preserved_without_influencing_new_priorities(tmp_path):
    memory = tmp_path / "history.json"
    old = dict(source(), schema="yoomi-transfer-v1")
    memory.write_text(json.dumps({"schema": old["schema"], "records": [old]}))
    assert transfer.plan(METHODS, memory=memory, **DEFAULTS)["transfer"] == list(
        METHODS
    )
    transfer.optimize(cases(1), {"last": lambda: cases(2)}, memory=memory, **DEFAULTS)
    assert json.loads(memory.read_text())["records"][0] == old
    other = dict(DEFAULTS, project="other", memory=memory)
    assert transfer.plan(METHODS, **other)["transfer"][0] == "last"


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
