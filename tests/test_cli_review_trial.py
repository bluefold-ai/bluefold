"""The same reviewer decides every allocation. Only public inputs may reach it."""

import json
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.improvement import cli_review_trial as trial


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setattr(trial, "QUOTAS", {"dev": 1, "work": 1, "wf": 1})
    rows = [
        dict(id=f"{group}-{i}", input="request")
        for group in trial.QUOTAS
        for i in range(2)
    ]
    routes = [
        dict(id=r["id"], baseline="run", specialist="check" if i % 2 else "run")
        for i, r in enumerate(rows)
    ]
    gaps = {
        r["id"]: (0.25 if i == 1 else 0.08 if i % 2 else 0.04)
        for i, r in enumerate(rows)
    }
    return trial._plan(rows, routes, gaps)


def test_frozen_arms_and_negative_margin_guards(plan):
    assert set(plan["arms"]["risk"]) == {"dev-0", "work-1", "wf-1"}
    assert set(plan["arms"]["disagreement"]) == {"dev-1", "work-1", "wf-1"}
    assert trial._random(plan["groups"], 0) == set(plan["arms"]["random0"])
    for source in plan["groups"].values():
        assert len(set(source).intersection(plan["arms"]["random0"])) == 1
    inputs = [dict(id="dev-0", input="text")]
    routes = [dict(id="dev-0", baseline="run", specialist="run")]
    for invalid in [-0.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="margin"):
            trial._plan(inputs, routes, {"dev-0": invalid})
    with pytest.raises(ValueError, match="exactly once"):
        trial._plan(inputs, routes * 2, {"dev-0": 0})
    with pytest.raises(ValueError, match="quotas"):
        trial._plan(inputs, routes, {"dev-0": 0})


def test_reviewer_sees_menu_and_text_only_and_rejects_extra_tokens(plan):
    conn = Mock()
    data = dict(
        truncated=False,
        tokens_predicted=1,
        tokens_evaluated=400,
        content="A",
        timings=dict(cache_n=380, prompt_n=20),
    )
    conn.getresponse.return_value = SimpleNamespace(
        status=200, read=lambda: json.dumps(data)
    )
    result = trial._review(conn, "example", plan, "Help me")
    assert result["prediction"] == plan["options"]["A"]
    method, route, body, headers = conn.request.call_args.args
    assert (
        method == "POST"
        and route == "/completion"
        and headers["Authorization"] == "Bearer example"
    )
    request = json.loads(body)
    assert request == dict(
        plan["settings"], prompt=plan["prefix"] + "Help me" + plan["suffix"]
    )
    assert request["n_predict"] == 1 and request["temperature"] == 0
    assert "dev-0" not in body and len(plan["options"]) == 38
    for change in (dict(truncated=True), dict(tokens_predicted=2), dict(content="z")):
        data.update(truncated=False, tokens_predicted=1, content="A")
        data.update(change)
        with pytest.raises(ValueError, match="one valid option"):
            trial._review(conn, "example", plan, "Help me")


def test_full_recording_required_before_any_subset_can_score(plan):
    records = [
        dict(
            id=k,
            prediction="check",
            promptTokens=11,
            timings=dict(prompt_n=2, cache_n=9),
            generated=1,
            elapsedMs=i + 1,
        )
        for i, k in enumerate(plan["baseline"])
    ]
    chosen = set(plan["arms"]["risk"])
    assert trial._answers(plan, records, chosen)["dev-1"] == "run"
    assert trial._cost(records, chosen) == dict(
        calls=3,
        promptTokens=33,
        computedTokens=6,
        outputTokens=3,
        reviewerMs=11,
        reviewerP95Ms=6,
    )
    for bad in (
        records[:-1],
        records + records[:1],
        records[:-1] + [dict(records[-1], generated=4)],
    ):
        with pytest.raises(ValueError, match="valid reviewer prediction"):
            trial._answers(plan, bad, chosen)


@pytest.mark.parametrize("quota", range(6))
def test_random_expectation_matches_enumerating_every_multistep_allocation(quota):
    local = dict(a="ok", b="bad", c="ok", d="bad", e="ok")
    review = dict(a="bad", b="ok", c="ok", d="ok", e="ok")
    task = dict(a="ok", b="ok", c="ok", d="ok")
    results = []
    for keys in combinations(local, quota):
        answers = {**local, **{i: review[i] for i in keys}}
        results.append(bool(trial._pass({"test": task}, answers)))
    assert trial._expect(task, local, review, 5, quota) == sum(results) / len(results)
    assert trial._expect(task, local, dict(review, d="bad"), 5, quota) == 0


def test_agent_prediction_does_not_override_a_real_execution_failure():
    report = dict(
        development=dict(correct=1),
        original=dict(total=1, passed=0, cases=[dict(id="a", passed=False)]),
        added=dict(rows=[], passed=0, total=0),
    )
    with pytest.raises(ValueError, match="Executable"):
        trial._checked(report, dict(dev={"p"}, work={"a"}, wf=set()))
