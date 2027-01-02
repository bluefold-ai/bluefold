"""Local recommendations, approval boundaries and request budgets for managed teams."""

import pytest

from bluefold import team_plan, team_routing
from bluefold.engine import Problem

from . import test_team

desk = test_team.desk
pytestmark = test_team.pytestmark

REVIEW = dict(reviewers=[1], blind=True, repair=True, dependencies=[[], [0]])


def test_local_defaults_match_the_work_and_never_enable_tools(desk):
    for goal, budgets in (
        ("Fix the typo in the agent.py comment.", [2]),
        ("Change the limit from 1 to 2 in agent.py.", [2]),
        ("Lower P95 latency without losing correct answers.", [4, 4]),
        ("Fix the most common routing failure and add a regression test.", [4, 4]),
        ("Implement caching in serve.py and update routing in agent.py.", [8, 8, 4]),
        ("Implement caching in serve.py, update routing in agent.py and add integration tests.", [8, 8, 4, 4]),
    ):
        workers = team_plan.team_plan(**dict(desk.plan, goal=goal))["workers"]
        assert [w["budget"] for w in workers] == budgets
        assert len(set(w["instruction"] for w in workers)) == len(workers)
        assert all(not w.get("tools") and not w["edit"] for w in workers if w["role"].endswith("reviewer"))
        assert not any(w.get("tools") for w in workers)
        if len(workers) > 2:
            assert "serve.py" in workers[0]["instruction"] and "agent.py" in workers[1]["instruction"]
    assert not desk.calls


def test_read_only_goals_and_quoted_evidence_never_expand_authority(desk):
    for goal, count in (
        ("Read-only review of agent.py for cost and latency.\n> Build an API and update the dashboard.", 2),
        ("What does this project do?", 1),
        ("Read-only. Refactor the loader, add a cache, and update the parser.", 4),
    ):
        workers = team_plan.team_plan(**dict(desk.plan, goal=goal))["workers"]
        assert len(workers) == count
        assert all(not w["edit"] for w in workers)


def test_invalid_settings_fail_before_approval(desk):
    workers = desk.request["workers"]
    invalid = (
        None, [], {}, {"reviewers": [1], "blind": True}, REVIEW | {"requestLimit": 99},
        REVIEW | {"blind": 1}, REVIEW | {"repair": "yes"}, REVIEW | {"blind": False},
        *(REVIEW | {"dependencies": d} for d in (None, [[], []], [], [[], [0], []], [[0], [0]],
                                               [[], "0"], [[], [-1]], [[], [True]], [[], [1]], [[], [[]]])),
    )
    for value in invalid:
        with pytest.raises(Problem):
            team_routing.approved_manager(value, workers)
    with pytest.raises(Problem, match="read-only"):
        team_plan.team_preview(**dict(desk.request, workers=[workers[0]] * 2), manager=REVIEW)
    with pytest.raises(Problem, match="editable"):
        team_plan.team_preview(**dict(desk.request, workers=[workers[1]] * 2), manager=REVIEW)
    assert not desk.calls and not desk.jobs


def test_preview_counts_only_the_calls_allowed_by_the_approved_round(desk):
    author, reviewer = desk.request["workers"]
    author = dict(author, tools=True, budget=6)
    reviewer = dict(reviewer, tools=True)
    reviewer.pop("budget")
    for manager, expected in ((None, 12), (dict(reviewers=[1]), 13), (REVIEW | {"repair": False}, 13), (REVIEW, 15)):
        args = dict(desk.request, workers=[author, reviewer], manager=manager)
        info, preview = team_plan.review(**args)
        assert preview["requestLimit"] == expected
        if manager and "blind" in manager:
            assert info["manager"] == manager | {"requestLimit": expected}
        else:
            assert info.get("manager") == manager
    single = dict(desk.request, workers=[author], manager=dict(reviewers=[], dependencies=[[]], blind=False, repair=False))
    assert team_plan.team_preview(**single)["requestLimit"] == 7
    assert "requestLimit" not in REVIEW


def test_shared_assignments_count_each_editor_and_reviewer_at_most_once(desk):
    maker, reviewer = desk.request["workers"]
    request = dict(desk.request, workers=[maker, maker, reviewer, reviewer])
    for dependencies, expected in (([[], [], [0, 1], [0, 1]], 9), ([[], [], [0], [0]], 8)):
        manager = dict(REVIEW, reviewers=[2, 3], dependencies=dependencies)
        assert team_plan.team_preview(**request, manager=manager)["requestLimit"] == expected
    request["workers"][0] = dict(maker, edit=False)
    with pytest.raises(Problem, match="editable"):
        team_plan.team_preview(**request, manager=manager)


def test_refinement_keeps_access_and_budget_and_binds_the_handoff(desk):
    desk.request["workers"][0].update(tools=True, budget=8)
    args = dict(desk.request, manager=dict(REVIEW, repair=False))
    preview = team_plan.team_preview(**args)
    assert preview["requestLimit"] == 11
    for change in (dict(blind=False), dict(repair=True)):
        with pytest.raises(Problem, match="changed"):
            team_plan.team_refine(**dict(args, manager=args["manager"] | change), stamp=preview["stamp"], approved=True)
    assert not desk.calls
    desk.reply = lambda data, **kw: dict(workers=[dict(role=w["role"], instruction="Check the scope.") for w in data["workers"]])
    workers = team_plan.team_refine(**args, stamp=preview["stamp"], approved=True)
    assert workers[0]["budget"] == 8 and workers[0]["tools"] and not workers[1]["edit"]
    assert desk.calls[0]["prompt"]["workers"][1]["reviewMembers"] == [1]
