"""Protect a rejected trial's gains when retrying it on development cases."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import transfer
from yoomi.experiment import Case, Repair, run
from yoomi.improvement import Goal, Measurement, Search


def measured(passes):
    return Measurement({key: key in passes for key in "ihgfedcba"})


def test_repair_partitions_case_changes_and_protects_history_snapshots():
    search = Search(measured("abcd"), goal=Goal())
    source = search.consider("wider", measured("abefg"))
    assert not source["accepted"] and "repair" not in source
    source["fixed"].clear()
    result = search.consider("partial", measured("acefhi"), repair_of="wider")
    assert not result["accepted"]
    assert result["repair"] == {
        "source": "wider",
        "recovered": ["c"],
        "unresolved": ["d"],
        "retained": ["e", "f"],
        "dropped": ["g"],
        "introduced": ["b"],
    }
    result["repair"]["retained"].clear()
    assert search.feedback()["history"][-1]["repair"]["retained"] == ["e", "f"]
    full = search.consider("complete", measured("abcdefgh"), repair_of="wider")
    assert full["accepted"]
    assert full["repair"] == {
        "source": "wider",
        "recovered": ["c", "d"],
        "unresolved": [],
        "retained": ["e", "f", "g"],
        "dropped": [],
        "introduced": [],
    }
    assert search.finish()["selected"] == "complete"


@pytest.mark.parametrize(
    "passes, problem, ids",
    [
        ("abcdeghi", "dropped", ["f"]),
        ("abcefghi", "unresolved", ["d"]),
        ("acdefghi", "introduced", ["b"]),
    ],
)
def test_higher_score_and_regression_allowance_cannot_override_repair(
    passes, problem, ids
):
    search = Search(measured("abcd"), goal=Goal(max_regressions=2))
    search.consider("source", measured("abef"))
    improved = search.consider("attempt", measured(passes), repair_of="source")
    assert improved["repair"][problem] == ids
    assert not improved["accepted"]
    assert len(improved["reasons"]) == 1
    assert search.feedback()["selected"] is None
    assert search.consider("ordinary", measured(passes))["accepted"]


def test_repair_still_protects_incumbent_and_incomplete_repairs_cannot_transfer():
    search = Search(measured("abcd"), goal=Goal())
    search.consider("source", measured("abef"))
    search.consider("incumbent", measured("abcdg"))
    partial = search.consider("partial", measured("abcdehi"), repair_of="source")
    assert not partial["accepted"] and not partial.get("eligible")
    full = search.consider("full", measured("abcdefh"), repair_of="source")
    assert not full["accepted"] and full["eligible"]
    assert full["lost"] == ["g"] and full["reasons"] == ["Lost passing cases"]
    summary = transfer.summarize(search.finish(), project="one", protocol="v1")
    assert list(summary["votes"].values()) == [
        "rejected",
        "selected",
        "rejected",
        "accepted",
    ]


def test_invalid_sources_cannot_spend_budget_or_chain_repairs():
    search = Search(measured("abcd"), goal=Goal(max_regressions=1))
    search.consider("gains", measured("abcde"))
    search.consider("accepted", measured("abcefg"))
    search.consider("only-loss", measured("a"))
    search.consider("only-gain", measured("abcdf"))
    search.consider("mixed", measured("abef"))
    search.consider("retry", measured("abefg"), repair_of="mixed")
    for name in ("missing", "accepted", "only-loss", "only-gain", "retry", ""):
        with pytest.raises(Problem, match="repair source"):
            search.consider("another", measured("abcdefg"), repair_of=name)
    assert search.feedback()["remaining"] == 2


@pytest.mark.parametrize("source", [None, "unknown", "future", 1, []])
def test_bad_repair_rejected_before_building(source):
    def never():
        pytest.fail("No model should be trained")

    with pytest.raises(Problem, match="repair source"):
        run(
            lambda _: False,
            development=[Case("dev", 0, True)],
            propose=lambda _: Repair("future", never, source),
        )


@pytest.mark.parametrize(
    "budget, passes, decision",
    [(1, "abc", "keep_baseline"), (2, "abc", "review"), (2, "ab", "blocked")],
)
def test_repair_uses_one_trial_and_only_winner_gets_one_independent_check(
    budget, passes, decision
):
    events = []

    def build():
        events.append("build")
        return lambda x: x in passes

    def propose(feedback):
        events.append("propose")
        assert feedback["remaining"] == 1
        (source,) = feedback["history"]
        source["fixed"].clear()
        return Repair("repair", build, source["name"])

    def validate():
        events.append("validation")
        return [Case("unseen", "c", True)]

    report = run(
        lambda x: x == "a",
        {"first": lambda: lambda x: x == "b"},
        development=[Case("old", "a", True), Case("new", "b", True)],
        validation=validate,
        propose=propose,
        budget=budget,
    )
    assert report["decision"] == decision
    assert report["stop"] == "budget"
    assert len(report["history"]) == budget
    assert events == (["propose", "build", "validation"] if budget == 2 else [])
    if budget == 2:
        assert report["history"][-1]["repair"]["retained"] == ["new"]
        assert "unseen" not in json.dumps(report["history"])
        assert "repair" not in report["validation"]


def test_required_cases_still_block_a_complete_repair():
    report = run(
        lambda x: x == 1,
        {"first": lambda: lambda x: x == 2},
        development=[Case(str(x), x, True, required=x == 3) for x in (1, 2, 3)],
        propose=lambda _: Repair("attempt", lambda: lambda x: x != 3, "first"),
        budget=2,
    )
    assert report["selected"] is None
    assert report["history"][-1]["reasons"] == ["requiredFailures above maximum"]
