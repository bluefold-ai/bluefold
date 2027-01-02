"""Exercise the production selection, explicit consent boundary and paired replay."""

import json
from copy import deepcopy

import pytest

from bluefold import agents, api, routing_evaluation
from bluefold.engine import Problem

from .test_agent_routing import A, B, C, rule

CASES = [
    dict(id="R1", task="draft", prompt="Give a vowel", expected="a"),
    dict(id="R2", task="research", prompt="Name a color", expected="blue"),
]
RULES = [rule(A, 0.003, ["draft"]), rule(B, 0.007, ["research"])]


def record():
    def reply(text, ms, usd):
        return dict(response=text, durationMs=ms, costUsd=usd, inputTokens=10, outputTokens=2)

    return dict(agents=[dict(target=A), dict(target=B)], cases=[
        dict(id="R1", task="draft", expected="a", selected=0, routeMs=1,
             results=[reply("a ", 5, 0.01), reply("a", 30, 0.03)]),
        dict(id="R2", task="research", expected="blue", selected=1, routeMs=3,
             results=[reply("red", 8, 0.01), reply("blue", 20, 0.04)]),
        dict(id="R3", task="draft", expected="no", selected=0, routeMs=2,
             results=[reply(None, 6, 0.01), reply("no", 25, 0.03)]),
    ])


def test_replay_counts_regressions_errors_and_selection_time(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An offline report contacted the router or a provider")

    monkeypatch.setattr(agents, "ask", forbidden)
    monkeypatch.setattr(routing_evaluation.agent_routing, "recommend_agent", forbidden)
    data = record()
    report = api.evaluate_agent_routing(data)
    assert report["calls"] == 6 and report["count"] == 3
    assert report["routed"] == dict(passed=2, errors=1, totalMs=37, meanMs=37 / 3, medianMs=8, p95Ms=23, tokens=36,
                                    costUsd=0.06, estimatedCostUsd=None)
    assert report["routeMs"] == 6
    assert report["experimentCostUsd"] == pytest.approx(0.13)
    first, second = report["fixed"]
    assert [first["passed"], second["passed"]] == [1, 3]
    assert first["fixed"] == ["R2"] and not first["regressed"]
    assert second["regressed"] == ["R3"] and not second["fixed"]
    assert first["selected"] == 2 and second["selected"] == 1
    assert first["pairedP"] == 1
    assert first["totalMs"] == 19 and second["totalMs"] == 75
    assert data == record()


def test_telemetry_never_uses_partial_totals_or_estimates_as_real_cost():
    data = record()
    data["agents"][0]["estimatedCostUsd"] = 0.1
    data["agents"][1]["estimatedCostUsd"] = 0.3
    data["cases"][0]["results"][0].update(costUsd=None, outputTokens=None)
    report = api.evaluate_agent_routing(data)
    assert report["routed"]["costUsd"] is report["routed"]["tokens"] is None
    assert report["fixed"][0]["costUsd"] is report["experimentCostUsd"] is None
    assert report["fixed"][1]["costUsd"] == pytest.approx(0.10)
    assert report["routed"]["estimatedCostUsd"] == pytest.approx(0.5)
    assert report["experimentEstimateUsd"] == pytest.approx(1.2)


@pytest.mark.parametrize("edit", [
    lambda p: p["cases"].append(deepcopy(p["cases"][0])),
    lambda p: p["agents"].__setitem__(1, p["agents"][0]),
    lambda p: p["cases"][0].update(selected=True),
    lambda p: p["cases"][0].update(selected=2),
    lambda p: p["cases"][0].update(task="test"),
    lambda p: p["cases"][0].update(routeMs=-1),
    lambda p: p["cases"][0]["results"].pop(),
    lambda p: p["cases"][0]["results"][0].update(durationMs=None),
    lambda p: p["cases"][0]["results"][0].update(costUsd=float("inf")),
    lambda p: p["cases"][0]["results"][0].update(inputTokens=3.5),
    lambda p: p["cases"][0]["results"][0].update(expected="other"),
])
def test_bad_pairing_cannot_hide_failures_or_change_grades(edit):
    data = record()
    edit(data)
    with pytest.raises(Problem):
        api.evaluate_agent_routing(data)


def test_preview_freezes_production_choices_before_answering_and_rotates_order(place, monkeypatch):
    api.set_agent_routing(RULES)
    sent = []

    def ask(agent, prompt, schema, model, **opts):
        assert opts["use"] == "test" and opts["account"] == "default"
        assert api.routing_evaluation_status(token) == dict(done=len(sent), total=4)
        assert "blue" not in prompt + opts["role"] + json.dumps(schema)
        sent.append((agent, model, prompt))
        if agent == "claude" and prompt == CASES[1]["prompt"]:
            raise Problem("No answer", "agent_failed")
        return dict(answer=dict(answer="a" if prompt == CASES[0]["prompt"] else "blue"), inputTokens=7, outputTokens=1)

    monkeypatch.setattr(agents, "ask", ask)
    preview = api.agent_routing_preview(CASES, [B, A])
    token = preview["id"]
    assert preview["calls"] == 4 and preview["estimatedCostUsd"] == 0.02
    assert [r["selected"] for r in preview["cases"]] == [0, 1]
    for row in preview["cases"]:
        recipient = preview["agents"][row["selected"]]["target"]
        assert recipient == api.recommend_agent(row["task"], [A, B])["ranked"][0]["target"]
    preview["cases"][0]["prompt"] = "unexpected edit"
    with pytest.raises(Problem):
        api.run_routing_evaluation(token)
    assert not sent
    result = api.run_routing_evaluation(token, approved=True)
    assert [a for a, _, _ in sent] == ["claude", "codex", "codex", "claude"]
    assert [p for _, _, p in sent] == [case["prompt"] for case in CASES for _ in range(2)]
    assert api.routing_evaluation_status(token) is None
    assert not api.agent_routing()["automatic"]
    assert result["report"] == api.evaluate_agent_routing(result["record"])
    assert result["report"]["routed"]["passed"] == 2
    assert result["report"]["fixed"][0]["errors"] == 1
    assert "Give a vowel" not in json.dumps(result)
    with pytest.raises(Problem):
        api.run_routing_evaluation(token, True)
    assert len(sent) == 4


def test_disabled_changed_deleted_or_expired_approval_cannot_dispatch(place, monkeypatch):
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: pytest.fail("Unexpected agent call"))
    api.set_agent_routing(RULES, True)
    with pytest.raises(Problem):
        api.agent_routing_preview(CASES, [A, C])
    with pytest.raises(Problem):
        api.agent_routing_preview(CASES * 2, [A, B])
    with pytest.raises(Problem):
        api.agent_routing_preview(CASES * 26, [A, B])
    preview = api.agent_routing_preview(CASES, [A, B])
    api.set_agent_routing(RULES, False)
    with pytest.raises(Problem, match="settings changed"):
        api.run_routing_evaluation(preview["id"], True)
    cancelled = api.agent_routing_preview(CASES, [A, B])["id"]
    assert api.stop_routing_evaluation(cancelled)["stopped"]
    with pytest.raises(Problem, match="Preview"):
        api.run_routing_evaluation(cancelled, True)
    expired = api.agent_routing_preview(CASES, [A, B])["id"]
    monkeypatch.setattr(routing_evaluation.time, "monotonic", lambda: float("inf"))
    with pytest.raises(Problem, match="Preview"):
        api.run_routing_evaluation(expired, True)


def test_stop_during_a_call_never_sends_the_next_request(place, monkeypatch):
    api.set_agent_routing(RULES)
    token = api.agent_routing_preview(CASES, [A, B])["id"]
    sent = []

    def ask(agent, *args, **kwargs):
        sent.append(agent)
        api.stop_routing_evaluation(token)
        kwargs["check"]()

    monkeypatch.setattr(agents, "ask", ask)
    with pytest.raises(Problem, match="stopped"):
        api.run_routing_evaluation(token, True)
    assert sent == ["claude"]
    assert api.routing_evaluation_status(token) is None


def test_random_mix_matches_an_exhaustive_shuffle_including_ties():
    from itertools import combinations

    data = record()
    data["cases"].append(dict(id="R4", task="draft", expected="yes", selected=1, routeMs=2,
                              results=[dict(response="yes", durationMs=2), dict(response="no", durationMs=5)]))
    report = api.evaluate_agent_routing(data)
    scores = [sum(row["passed"][int(i not in chosen)] for i, row in enumerate(report["rows"]))
              for chosen in combinations(range(4), 2)]
    mixed = report["randomMix"]
    assert mixed["expectedPasses"] == sum(scores) / len(scores)
    assert mixed["extraPasses"] == report["routed"]["passed"] - mixed["expectedPasses"]
    assert mixed["atLeastAsGood"] == sum(s >= report["routed"]["passed"] for s in scores) / len(scores)
    assert report["missed"] == ["R3", "R4"] and not report["unsolved"]
    for row in data["cases"]:
        row["selected"] = 0
    assert api.evaluate_agent_routing(data)["randomMix"]["atLeastAsGood"] == 1
    data["agents"].append(dict(target=C))
    for row in data["cases"]:
        row["results"].append(dict(response=None, durationMs=8))
    assert api.evaluate_agent_routing(data)["randomMix"]["atLeastAsGood"] is None


def test_study_replays_against_original_cli_references(place):
    from pathlib import Path

    rows = json.loads((Path(__file__).parents[1] / "site/assets/cli-study.json").read_text())["fresh"]
    data = api.agent_routing_example()
    assert [(r["id"], r["expected"]) for r in data["cases"]] == [(r["id"], r["expected"]) for r in rows]
    report = api.evaluate_agent_routing(data)
    assert [c["selected"] for c in report["fixed"]] == [23, 25]
    assert [c["passed"] for c in report["fixed"]] == [31, 44]
    assert report["routed"]["passed"] == 38 and not report["routed"]["errors"]
    assert report["randomMix"]["expectedPasses"] == pytest.approx(31 + 25 * 13 / 48)
    assert report["randomMix"]["atLeastAsGood"] == pytest.approx(0.5704254688547661)
    assert len(report["missed"]) == 6 and len(report["unsolved"]) == 4
    assert report["experimentCostUsd"] is None
    assert report["byTask"] == [
        dict(task="analysis", count=23, routed=16, fixed=[16, 22], missed=6),
        dict(task="improve", count=21, routed=18, fixed=[13, 18], missed=0),
        dict(task="trial", count=4, routed=4, fixed=[2, 4], missed=0),
    ]


def test_disappeared_second_agent_stops_before_first_spend(place, monkeypatch):
    from bluefold import choices

    from .test_agent_routing import cache

    monkeypatch.setattr(agents, "ask", lambda *a, **kw: pytest.fail("No partial spending"))
    api.set_agent_routing(RULES)
    preview = api.agent_routing_preview(CASES, [A, B])
    cache(B, [choices.window("Daily", 100)])
    with pytest.raises(Problem, match="Plan limit"):
        api.run_routing_evaluation(preview["id"], approved=True)
