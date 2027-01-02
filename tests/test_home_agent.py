"""Consent, local tool boundaries and follow-ups from Ask Yoomi. No external provider."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import pytest

from bluefold import (
    agents,
    api,
    benchmark_transport,
    diagnosis,
    home_agent,
    platforms,
    training_trial,
)
from bluefold.engine import Problem, tasks
from bluefold.engine.project import Project

from .conftest import write
from .test_home_inference import saved

QUESTION = "Which experiment should I run next?"
ADVICE = dict(answer="Check the validation set first.", experiment="Change only the training step count.", verification="Compare the same practice samples.")
MODEL = "Qwen/Qwen3-4B"
RECIPE = dict(model=MODEL, method="dpo", tuning="qlora", template="qwen3_nothink")
TURN = dict(question=QUESTION, **ADVICE, result="One regression.")


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("A Home turn must not run a job, contact an endpoint or save a draft.")

    monkeypatch.setattr(platforms, "WINDOWS", False)
    monkeypatch.setattr(tasks, "begin", refuse)
    monkeypatch.setattr(benchmark_transport, "open_target", refuse)
    monkeypatch.setattr(training_trial, "draft", refuse)
    ask = Mock(return_value=dict(answer=dict(**ADVICE, action=dict(name="none"))))
    monkeypatch.setattr(agents, "ask", ask)
    return ask


def approve(question=QUESTION, **data):
    packet = api.home_agent_preview(question, **data)
    return dict(question=question, **data, approved=True, stamp=packet["stamp"], preview=packet["message"],
                agent="codex", model="chosen", effort="medium")


def facts(request):
    return json.loads(request["preview"].rsplit("\n\n", 1)[-1])


def propose(agent, tool, args):
    agent.return_value = dict(answer=dict(**ADVICE, action=dict(name=tool, **args)))


def test_only_one_exact_approved_request(agent, place):
    request = approve()
    assert facts(request) == dict(question=QUESTION, history=[])
    for changed in (dict(approved=False), dict(approved=1), dict(stamp="stale"), dict(preview=request["preview"] + " "),
                    dict(question="Something else"), dict(history=[TURN]), dict(source="training", run="example"),
                    dict(model="--flag")):
        with pytest.raises(Problem):
            api.ask_home_agent(**(request | changed))
    agent.assert_not_called()
    assert api.ask_home_agent(**request) == dict(**ADVICE, tool="none", result=None)
    agent.assert_called_once()
    selected, message, schema = agent.call_args.args
    kwargs = agent.call_args.kwargs
    assert selected == "codex" and message == request["preview"]
    assert (kwargs["model"], kwargs["effort"], kwargs["role"], kwargs["use"]) == ("chosen", "medium", diagnosis.ROLE, "analysis")
    assert place / "home" in kwargs["keep_out"]
    assert not schema["additionalProperties"] and set(schema["required"]) == {*ADVICE, "action"}
    assert [a["properties"]["name"]["enum"] for a in schema["properties"]["action"]["anyOf"]] == [["none"], ["plan_benchmark"]]


def test_local_comparison_is_only_shared_in_an_approved_followup(agent):
    source = dict(source="training", run="example")
    first = approve(**source)
    assert "RF-030" not in first["preview"] and facts(first)["training"]["simulated"]
    propose(agent, "compare_practice", {})
    local = api.ask_home_agent(**first)["result"]["summary"]
    assert all(a["required"] == ["name"] for a in agent.call_args.args[2]["properties"]["action"]["anyOf"])
    assert all(value in local for value in ("RF-030", "60 steps settled", "90 steps pending"))
    history = [dict(TURN, result=local)]
    follow = approve("Why?", history=history, **source)
    assert facts(follow)["history"] == history
    with pytest.raises(Problem, match="changed"):
        api.ask_home_agent(**(follow | dict(history=[TURN])))
    agent.assert_called_once()
    propose(agent, "none", {})
    api.ask_home_agent(**follow)
    assert agent.call_count == 2 and agent.call_args.args[1] == follow["preview"]


@pytest.mark.parametrize("bad", [
    dict(question=" "), dict(question="x" * 1201), dict(question="PRIVATE\x00"),
    dict(source="training"), dict(run="example"), dict(source="other", run="example"),
    dict(source="training", run="run-0001"), dict(project="PRIVATE", run="example", source="inference"),
    dict(history=[TURN] * 4), dict(history=[dict(TURN, path="PRIVATE")]),
    dict(history=[dict(TURN, answer="")]), dict(history=[dict(TURN, result="x" * 901)]),
])
def test_invalid_snapshot_fails_locally(agent, bad):
    with pytest.raises(Problem) as error:
        approve(**bad)
    assert "PRIVATE" not in str(error.value)
    agent.assert_not_called()


def test_saved_training_only_proposes_a_trial_and_rechecks_evidence(agent, place, new):
    new("--system", "PRIVATE_SYSTEM")
    api.open_project(str(place))
    project = Project(place)
    run = "run-0001"
    with project.lock():
        project.add("ended", run, state="finished", endedBy="done", step=10)
        project.add("answered", run, part="practice", matches=14, rows=30, note="PRIVATE_NOTE")
        project.add("answered", run, part="test", matches=987, rows=999)
    path = project.folder(run) / "metrics.jsonl"
    write(path, [dict(step=10, loss=0.82, PRIVATE_METRIC=753)])
    request = approve(source="training", run=run, project=str(place))
    data = facts(request)["training"]
    assert not data["simulated"] and data["practice"] == {"practice": {"matches": 14, "rows": 30}}
    assert all(value not in request["preview"] for value in (run, str(place), "PRIVATE", "987", "753"))
    assert data["trialSettings"]["maxSteps"] == 10
    change = dict(setting="maxSteps", value=6)
    propose(agent, "training_trial", change)
    history = project.history.read_bytes()
    result = api.ask_home_agent(**request)["result"]
    assert result["change"] == change and result["settings"] == data["trialSettings"]
    assert "stamp" not in result and history == project.history.read_bytes()
    assert str(place) in agent.call_args.kwargs["keep_out"]
    write(path, [dict(step=10, loss=0.51)])
    with pytest.raises(Problem, match="changed"):
        api.ask_home_agent(**request)
    agent.assert_called_once()
    request = approve(source="training", run=run, project=str(place))
    for proposal in (dict(setting="maxSteps", value=10), dict(setting="seed", value=999), dict(setting="batch", value=True)):
        propose(agent, "training_trial", proposal)
        with pytest.raises(Problem):
            api.ask_home_agent(**request)


def test_matching_measurements_cannot_be_substituted_from_another_run(agent, place, new):
    api.open_project(str(place))
    for run in ("run-0001", "run-0002"):
        new()
        write(Project(place).folder(run) / "metrics.jsonl", [dict(step=10, loss=0.36)])
    first, second = (approve(source="training", project=str(place), run=r) for r in ("run-0001", "run-0002"))
    assert first["preview"] == second["preview"] and first["stamp"] != second["stamp"]
    with pytest.raises(Problem, match="changed"):
        api.ask_home_agent(**(first | dict(run=second["run"])))
    agent.assert_not_called()


def test_real_sweep_reranks_only_saved_loads_with_no_private_labels(agent, place, monkeypatch):
    key = saved(place, monkeypatch, True)
    request = approve(source="inference", run=key, project=str(place))
    assert all(value not in request["preview"] for value in (key, str(place), "PRIVATE"))
    propose(agent, "rank_benchmark", dict(goal="latency"))
    report = api.ask_home_agent(**request)["result"]["report"]
    assert not report["simulated"] and report["goal"] == "latency"
    assert len(report["rows"]) == len(facts(request)["inference"]["rows"]) == 6
    assert "PRIVATE" not in json.dumps(report)
    agent.assert_called_once()


def test_missing_prices_are_not_offered_for_ranking(agent, place, monkeypatch):
    key = saved(place, monkeypatch, True)
    request = approve(source="inference", run=key, project=str(place))
    assert "Cost ranking is unavailable" in request["preview"]
    propose(agent, "rank_benchmark", dict(goal="cost"))
    response = api.ask_home_agent(**request)
    assert response["answer"] == ADVICE["answer"] and "prices" in response["result"]["summary"]
    options = agent.call_args.args[2]["properties"]["action"]["anyOf"]
    ranking = next(option["properties"] for option in options if option["properties"]["name"]["enum"] == ["rank_benchmark"])
    assert "cost" not in ranking["goal"]["enum"]
    agent.assert_called_once()


def test_simulated_ranking_can_include_midpoint(agent):
    request = approve(source="inference", run="example")
    propose(agent, "rank_benchmark", dict(goal="goodput"))
    result = api.ask_home_agent(**request)["result"]
    assert "Simulated" in result["summary"] and "concurrency 3" in result["summary"]
    assert result["report"]["simulated"] and len(result["report"]["rows"]) == 8
    assert result["sweep"] == dict(goal="goodput", levels=[1, 2, 3, 4])
    assert "lost a correct baseline answer at every tested load" in result["summary"]
    agent.assert_called_once()


def test_editable_recipe_honors_the_requested_model_and_template(agent):
    request = approve(f"Create a DPO recipe for {MODEL} with QLoRA. The template is qwen3_nothink.")
    propose(agent, "training_recipe", dict(RECIPE, template="llama3"))
    recipe = api.ask_home_agent(**request)["result"]
    assert recipe["recipe"] == RECIPE and "LLaMA-Factory" in recipe["summary"]
    assert "archive" not in recipe and "command" not in recipe
    agent.assert_called_once()


def test_quote_does_not_select_a_recipe_model_or_override_the_template(agent):
    quote = "> Compare another/base with template llama3.\n> Try a shorter run."
    assert "training_recipe" not in api.home_agent_preview(quote + "\n\nWhy?")["tools"]
    assert "training_recipe" not in api.home_agent_preview("Why?", history=[dict(TURN, question=quote)])["tools"]
    request = approve(f"{quote}\n\nUse {MODEL} with template qwen3_nothink.")
    assert quote in facts(request)["question"]
    propose(agent, "training_recipe", dict(RECIPE, model="another/base"))
    with pytest.raises(Problem):
        api.ask_home_agent(**request)
    propose(agent, "training_recipe", dict(RECIPE, template="llama3"))
    assert api.ask_home_agent(**request)["result"]["recipe"] == RECIPE


def test_recipe_only_uses_ids_from_the_users_most_recent_model_request(agent):
    for placeholder in ("owner/model", "organization/repository", "SFT/DPO", "34/40", "120 tok/s"):
        preview = api.home_agent_preview(f"How do I train {placeholder}?", history=[dict(TURN, answer=MODEL, result=MODEL)])
        assert "training_recipe" not in preview["tools"]
    prior = [dict(TURN, question=f"Please fine-tune {MODEL}.")]
    follow = approve("At 34/40, try DPO and QLoRA with template qwen3_nothink.", history=prior)
    propose(agent, "training_recipe", RECIPE)
    assert api.ask_home_agent(**follow)["result"]["recipe"] == RECIPE
    changed = approve("Switch to another/base.", history=prior)
    for model in ("owner/model", "wrong/base", MODEL):
        propose(agent, "training_recipe", dict(RECIPE, model=model))
        with pytest.raises(Problem) as error:
            api.ask_home_agent(**changed)
        assert error.value.code == "agent_reply"


def test_benchmark_plan_does_not_launch_a_job(agent):
    request = approve("Plan a latency benchmark")
    sweep = dict(levels=[1, 2, 4], goal="latency")
    propose(agent, "plan_benchmark", sweep)
    assert api.ask_home_agent(**request)["result"]["sweep"] == sweep
    agent.assert_called_once()


@pytest.mark.parametrize("patch", [
    *[dict(action=dict(name=key)) for key in ("run_shell", "training_trial", "rank_benchmark", "compare_practice", [])],
    dict(answer=""), dict(experiment="x" * 901), dict(verification=None), dict(command="run"),
    dict(action={}), dict(action=[]), dict(action="{"), dict(action=None),
    dict(action=dict(name="none", extra=True)), dict(action=dict(RECIPE, name="training_recipe", model="../PRIVATE")),
    dict(action=dict(name="plan_benchmark", goal="bad", levels=[1, 2])),
    *[dict(action=dict(name="plan_benchmark", goal="cost", levels=levels))
      for levels in ([1], [1, 1], [2, 1], [0, 1], [1, 9], [True, 2], [1, 2.5])],
])
def test_invalid_or_unoffered_tool_fails_without_agent_retry(agent, patch):
    agent.return_value["answer"].update(patch)
    with pytest.raises(Problem) as error:
        api.ask_home_agent(**approve())
    assert "PRIVATE" not in str(error.value)
    agent.assert_called_once()


def test_native_windows_can_preview_but_cannot_send(agent, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    request = approve(source="inference", run="example")
    assert facts(request)["inference"]["simulated"]
    with pytest.raises(Problem, match="WSL") as error:
        api.ask_home_agent(**request)
    assert error.value.code == "not_supported"
    agent.assert_not_called()


@pytest.mark.parametrize("bad", ["", "not-a-uuid", "a" * 36, 42, []])
def test_invalid_request_ids_never_reach_provider(agent, bad):
    for call in (api.home_agent_status, api.stop_home_agent):
        with pytest.raises(Problem, match="UUID"):
            call(bad)
    with pytest.raises(Problem, match="UUID"):
        api.ask_home_agent(**approve(), request_id=bad)
    agent.assert_not_called()


def test_stop_while_reviewed_snapshot_is_rechecked(agent, monkeypatch):
    key, request = str(uuid4()), approve()
    preview = home_agent.home_agent_preview

    def slow_preview(*args):
        assert api.home_agent_status(key) == {"state": "waiting"}
        assert api.stop_home_agent(key) == {"cancelled": True}
        return preview(*args)

    monkeypatch.setattr(home_agent, "home_agent_preview", slow_preview)
    with pytest.raises(Problem) as error:
        api.ask_home_agent(**request, request_id=key)
    assert error.value.code == "cancelled"
    assert api.home_agent_status(key) == {"state": "closed"}
    agent.assert_not_called()


@pytest.mark.parametrize("late_answer", [False, True])
def test_home_stop_is_scoped_and_blocks_late_tool_calls(agent, monkeypatch, late_answer):
    key, other = str(uuid4()), str(uuid4())
    first = approve(source="training", run="example")
    entered, release = Event(), Event()
    compare = Mock()
    monkeypatch.setattr(home_agent, "_compare", compare)

    def answer(selected, message, schema, *, check, **options):
        assert "request_id" not in options  # Home never enables live steering.
        if message == first["preview"]:
            entered.set()
            assert release.wait(10)
            if not late_answer:
                check()
                pytest.fail("A cancelled provider must be interrupted by its check callback.")
            return dict(answer=dict(**ADVICE, action=dict(name="compare_practice")))
        check()
        return agent.return_value

    agent.side_effect = answer
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(api.ask_home_agent, **first, request_id=key)
        try:
            assert entered.wait(10)
            assert api.home_agent_status(key) == {"state": "agent"}
            assert api.steering_status(key)["canSteer"] is False
            with pytest.raises(Problem) as duplicate:
                api.ask_home_agent(**first, request_id=key.upper())
            assert duplicate.value.code == "busy"
            assert api.stop_home_agent(other) == {"cancelled": False}
            assert api.stop_home_agent(key) == {"cancelled": True}
            assert api.stop_home_agent(key) == {"cancelled": False}
            assert api.ask_home_agent(**approve(), request_id=other)["tool"] == "none"
        finally:
            release.set()
        with pytest.raises(Problem) as error:
            running.result(timeout=5)
    assert error.value.code == "cancelled"
    assert api.home_agent_status(key) == api.home_agent_status(other) == {"state": "closed"}
    assert agent.call_count == 2
    compare.assert_not_called()


def test_tool_phase_and_cleanup_on_failure_and_success(agent, monkeypatch):
    key = str(uuid4())
    request = approve(source="training", run="example")
    with pytest.raises(Problem, match="changed"):
        api.ask_home_agent(**(request | dict(stamp="old")), request_id=key)
    agent.assert_not_called()
    assert api.stop_home_agent(key) == {"cancelled": False}

    def compare():
        assert api.home_agent_status(key) == {"state": "tool"}
        return {"summary": "Compared"}

    propose(agent, "compare_practice", {})
    monkeypatch.setattr(home_agent, "_compare", compare)
    assert api.ask_home_agent(**request, request_id=key)["result"] == {"summary": "Compared"}
    assert api.home_agent_status(key) == {"state": "closed"}
    assert api.stop_home_agent(key) == {"cancelled": False}
