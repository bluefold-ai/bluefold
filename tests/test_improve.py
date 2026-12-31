import json
import os
import re
import signal
import subprocess
import sys
import time

import pytest

from bluefold import agents, api, improve
from bluefold.engine import Problem

from .conftest import propose, write


def done(task):
    for _ in range(600):
        task = api.task(task["id"], 0.2)
        if task["state"] in ("done", "failed", "cancelled"):
            return task
    raise AssertionError(task)


def test_the_agent_plans_and_bluefold_runs(planner, new, place):
    new("--system", "Answer in one word.")
    planner.plan(propose("Twice the steps, because the loss is still falling.", maxSteps=20), propose("A smaller step.", learningRate=1e-4, maxSteps=5))
    task = done(api.improve(".", "run-0001", "planner", runs=2, minutes=5, goal="Short answers"))
    assert task["state"] == "done", task
    rows = {r["run"]: r for r in api.runs(".")}
    assert list(rows) == ["run-0001", "run-0002", "run-0003"] and {r["state"] for r in rows.values()} == {"finished"}
    # The new runs have the same data, the same system prompt and the same test questions.
    assert len({r["set"] for r in rows.values()}) == len({r["testSet"] for r in rows.values()} if "testSet" in rows["run-0001"] else {1}) == 1
    assert {json.loads((place / f"runs/{r}/job.json").read_text())["systemPrompt"] for r in rows} == {"Answer in one word."}
    assert (rows["run-0002"]["settings"]["maxSteps"], rows["run-0003"]["settings"]["learningRate"], rows["run-0003"]["settings"]["maxSteps"]) == (20, 1e-4, 5)
    assert rows["run-0002"]["userNote"] == "Twice the steps, because the loss is still falling."
    assert 0 < rows["run-0002"]["settings"]["timeLimitMinutes"] <= 5
    # All of them answer everything right, so the lowest practice loss decides.
    assert task["result"]["best"] == "run-0002" and "run-0002 did best, with 30 of 30 practice answers right" in task["result"]["sentence"]
    assert rows["run-0001"]["answers"]["practice-before"]["matches"] == 0 and rows["run-0001"]["answers"]["practice"]["matches"] == 30
    session = api.improvements(".")[0]
    assert [(r["n"], r["run"], r["changed"]) for r in session["rounds"]] == [(1, "run-0002", {"maxSteps": 20}), (2, "run-0003", {"learningRate": 1e-4, "maxSteps": 5})]
    assert (session["state"], session["best"], session["agentName"], session["startingRun"]) == ("done", "run-0002", "Planner", "run-0001")

    first, second = planner.prompts()
    assert "The person says: Short answers" in first and "2 runs left" in first and "1 run left" in second
    facts = json.loads(second.split("The numbers:\n")[1].split("\n\nReply with one JSON")[0])
    assert [r["run"] for r in facts["runsSoFar"]] == ["run-0001", "run-0002"]
    assert facts["runsSoFar"][0]["practiceRight"] == 30 and facts["runsSoFar"][0]["practiceRightBeforeTraining"] == 0 and facts["runsSoFar"][0]["practiceLoss"][0] == [0, 2.0]
    assert facts["runsSoFar"][1]["reasonForThisRun"].startswith("Twice the steps")
    # Nothing of the data is in there, and the test questions are still unused.
    for text in (first, second):
        assert not re.search(r"(train|practice|test) question \d", text) and "Answer in one word" not in text and str(place) not in text
    assert not any(e["event"] == "test used" for e in map(json.loads, (place / "history.jsonl").read_text().splitlines()))
    kept = api.sent_to_agent(".", session["id"], 1)
    assert kept["sent"] in first and kept["answer"]["answer"]["settings"] == {"maxSteps": 20}


def test_only_real_changes_are_shown(planner, new):
    """Some agents repeat every setting of the starting run."""
    new()
    same = {k: api.run(".", "run-0001")["settings"][k] for k in ("learningRate", "batch")}
    planner.plan(propose("Longer.", **same, maxSteps=20))
    assert done(api.improve(".", "run-0001", "planner", runs=1, minutes=5))["state"] == "done"
    assert api.improvements(".")[0]["rounds"][0]["changed"] == {"maxSteps": 20}


def test_a_run_that_got_only_its_steps_does_not_name_the_times_through_the_rows(planner, new):
    """Those of the starting run would not be true for it."""
    new("--epochs", 1)
    planner.plan(propose(maxSteps=4), propose(batch=8))
    assert done(api.improve(".", "run-0001", "planner", runs=2, minutes=5))["state"] == "done"
    assert [(r["settings"]["epochs"], r["settings"]["maxSteps"], r["settings"]["batch"]) for r in api.runs(".")] == [(1, 10, 4), (None, 4, 4), (1, 5, 8)]


def test_an_agent_changes_the_training_and_nothing_else(planner, new):
    """And null keeps the value of the starting run, so our own defaults are not mentioned."""
    new()
    planner.plan(propose(answersAtOnce=1), propose(maxSteps=4))
    assert done(api.improve(".", "run-0001", "planner", runs=1, minutes=5))["state"] == "done"
    first, second = planner.prompts()
    assert "answersAtOnce cannot be changed." in second
    for text in (first, json.dumps(improve.SCHEMA)):
        assert "answersAtOnce" not in text and "default" not in text and "Steps between two checks" not in text and "How many times to go through the training rows." in text


def test_another_seed_is_never_a_proposal(planner, new):
    """It moves the score by luck alone. It is shown, so that a person's own run with another one is not taken for the same settings."""
    new()
    new("--seed", 7, "--max-steps", 20)
    planner.plan(propose("A luckier start.", seed=137), propose("Longer.", seed=42, maxSteps=20))
    assert done(api.improve(".", "run-0001", "planner", runs=1, minutes=5))["state"] == "done"
    first, second = planner.prompts()
    assert "- seed" not in first and '"seed": 42' in first and "seed" not in json.dumps(improve.SCHEMA)
    assert "Your last proposal was refused: seed cannot be changed." in second
    assert [(r["settings"]["seed"], r["settings"]["maxSteps"]) for r in api.runs(".")] == [(42, 10), (7, 20), (42, 20)]
    assert api.improvements(".")[0]["rounds"][0]["changed"] == {"maxSteps": 20}


def test_practice_questions_only_when_asked_and_test_questions_never(planner, new):
    new("--system", "Answer in one word.")
    planner.plan(propose(maxSteps=3))
    assert done(api.improve(".", "run-0001", "planner", runs=1, examples=4))["state"] == "done"
    text = planner.prompts()[0]
    assert len(re.findall(r"practice question \d", text)) == 4 and "Answer in one word." in text and '"modelSaid": "yes"' in text
    assert not re.search(r"(train|test) question \d", text)


def test_the_preview_is_the_first_message_word_for_word(planner, new):
    new("--system", "Answer in one word.")
    planner.plan(propose("Shorter.", maxSteps=3), dict(stop=True, reason="Enough.", settings={}))
    assert done(api.improve(".", "run-0001", "planner", runs=1))["state"] == "done"
    shown = api.message_to_agent(".", "run-0001", 2, 5, "Short answers", 3)
    task = done(api.improve(".", "run-0001", "planner", runs=2, minutes=5, goal="Short answers", examples=3))
    assert api.sent_to_agent(".", task["result"]["id"], 1)["sent"] == shown
    assert "Short answers" in shown and len(re.findall(r"practice question \d", shown)) == 3 and '"run": "run-0002"' in shown and "Shorter." not in shown


@pytest.mark.parametrize("words", [
    "ValueError: cannot read 'train question 7' in /Users/someone/secret/train.jsonl",
    "torch.cuda.CudaError: train question 7 at /Users/someone/secret",
    "could not open /Users/someone/secret/train.jsonl: it says train question 7",
])  # fmt: skip
def test_the_words_of_a_tool_that_failed_stay_here(planner, new, place, words):
    """They can hold a path, or a piece of a row. A person sees them, the agent learns only what kind of error it was."""
    script = next((place / "home").rglob("sft.py"))
    script.write_text(script.read_text().replace('raise RuntimeError("out of memory (made up)")', f"print({words!r}, file=sys.stderr, flush=True); os._exit(3)"))
    new("--learning-rate", 7)
    planner.plan(propose(learningRate=1e-4))
    assert done(api.improve(".", "run-0001", "planner", runs=1, minutes=5))["state"] == "done"
    row = api.run(".", "run-0001")
    assert row["state"] == "failed" and "train question 7" in "".join(row["logTail"]) and "/" in row["reason"]
    text = planner.prompts()[0]
    assert "train question" not in text and "/Users" not in text and "secret" not in text and str(place) not in text
    first = json.loads(text.split("The numbers:\n")[1].split("\n\nReply with one JSON")[0])["runsSoFar"][0]
    kind = words.split(":")[0] if "Error" in words else "subprocess.CalledProcessError"  # from the program that started the tool
    assert (first["ended"], first["why"]) == ("failed", f"The tool failed with {kind}")


def test_reasons_of_an_earlier_improvement_stay_there(planner, new):
    """Its agent may have been allowed to read questions, and can have written one into its reason."""
    new()
    planner.plan(propose("It answers practice question 3 wrong.", maxSteps=3), propose(maxSteps=4))
    assert done(api.improve(".", "run-0001", "planner", runs=1, examples=4))["state"] == "done"
    assert done(api.improve(".", "run-0001", "planner", runs=1))["state"] == "done"
    assert api.run(".", "run-0002")["userNote"] == "It answers practice question 3 wrong."
    text = planner.prompts()[1]
    assert '"run": "run-0002"' in text and "practice question 3" not in text


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS has the command that closes folders")
def test_the_agent_cannot_open_the_project(planner, new, place):
    new()
    (planner.folder / "look.txt").write_text(str(place / "data"))
    look = next((place / "data/tests").glob("*.jsonl"))
    (planner.folder / "look.txt").write_text(str(look))
    planner.plan(propose(maxSteps=3))
    assert done(api.improve(".", "run-0001", "planner", runs=1))["state"] == "done"
    assert (planner.folder / "read.txt").read_text().startswith("refused")
    assert api.improvements(".")[0]["rounds"][0]["fenced"] is True


def test_a_bad_proposal_is_sent_back_with_the_reason(planner, new):
    new()
    planner.plan(propose(learningRate=-1), propose(maxSteps=10), propose(maxSteps=12))
    assert done(api.improve(".", "run-0001", "planner", runs=1))["state"] == "done"
    _, second, third = planner.prompts()
    assert "Your last proposal was refused: learningRate must be at least 0." in second
    assert "Your last proposal was refused: run-0001 already had these settings." in third
    assert [r["run"] for r in api.runs(".")] == ["run-0001", "run-0002"]


def test_three_bad_proposals_end_it(planner, new):
    new()
    planner.plan(propose(maxNewTokens=5))
    task = done(api.improve(".", "run-0001", "planner", runs=1))
    assert (task["state"], task["code"]) == ("failed", "agent_reply") and "maxNewTokens cannot be changed" in task["reason"]
    assert len(api.runs(".")) == 1 and api.improvements(".")[0]["state"] == "failed"


def test_an_answer_without_json(planner, new):
    new()
    planner.plan("I would rather talk about it.")
    task = done(api.improve(".", "run-0001", "planner", runs=1))
    assert (task["state"], task["code"], task["reason"]) == ("failed", "agent_reply", "The agent did not answer with JSON")


def test_the_agent_may_stop(planner, new):
    new()
    planner.plan(dict(stop=True, reason="Every practice question is right already.", settings={}))
    task = done(api.improve(".", "run-0001", "planner", runs=5))
    assert task["state"] == "done" and task["result"]["runs"] == [] and "Planner stopped: Every practice question is right already." in task["result"]["sentence"]
    assert task["result"]["best"] == "run-0001"


def test_cancel_stops_the_run_as_well(planner, new):
    new()
    planner.plan(propose(maxSteps=4000))
    task = api.improve(".", "run-0001", "planner", runs=3)
    while (rows := api.runs("."))[-1]["run"] == "run-0001" or rows[-1]["state"] != "running":
        assert api.task(task["id"])["state"] in ("waiting", "running")
        time.sleep(0.1)
    with pytest.raises(Problem, match="already going on"):
        api.improve(".", "run-0001", "planner")
    assert api.cancel(task["id"])["state"] == "cancelled"
    last = api.runs(".")[-1]
    assert (last["state"], last["endedBy"]) == ("stopped", "you")
    assert api.improvements(".")[0]["state"] == "cancelled"


def test_it_waits_for_a_run_that_is_still_going_on(planner, new):
    """`yoomi sample --start` and then `yoomi improve run-0001`, one right after the other."""
    new("--max-steps", 100)
    planner.plan(propose(maxSteps=3))
    api.start(".", "run-0001")
    task = done(api.improve(".", "run-0001", "planner", runs=1))
    assert task["state"] == "done", task
    assert '"steps": "100 of 100"' in planner.prompts()[0]


def test_a_run_of_the_person_goes_on_when_the_improvement_ends(planner, new):
    new("--max-steps", 4000)
    api.start(".", "run-0001")
    task = api.improve(".", "run-0001", "planner", runs=1)
    while api.task(task["id"])["reason"] != "Waiting for run-0001 to end":
        time.sleep(0.05)
    assert api.cancel(task["id"])["state"] == "cancelled"
    time.sleep(1)
    assert api.run(".", "run-0001")["state"] == "running" and not planner.prompts()
    api.stop(".", "run-0001")


def test_it_carries_on_after_its_process_was_lost(planner, new):
    new()
    planner.plan(propose(maxSteps=30), propose(maxSteps=12), propose(maxSteps=14))
    task = api.improve(".", "run-0001", "planner", runs=2)
    while api.runs(".")[-1]["run"] == "run-0001" or api.runs(".")[-1]["state"] != "running":
        time.sleep(0.05)
    found = subprocess.run(["pgrep", "-f", f"bluefold.engine.tasks {task['id']}"], capture_output=True, text=True).stdout.split()
    assert found
    for pid in found:
        os.kill(int(pid), signal.SIGKILL)
    while (lost := api.improvements(".")[0])["state"] == "running":
        time.sleep(0.05)
    assert (lost["state"], lost["code"], len(lost["rounds"])) == ("failed", "interrupted", 1)
    assert done(api.carry_on(".", task["id"]))["state"] == "done"
    kept = api.improvements(".")[0]
    # The run it had started is used, not made again, and the agent is only asked for the second one.
    assert [r["run"] for r in kept["rounds"]] == ["run-0002", "run-0003"] and len(planner.prompts()) == 2 and kept["minutesUsed"] > 0
    assert all(r["answers"]["practice"]["matches"] == 30 for r in api.runs(".")[1:])
    with pytest.raises(Problem, match="has ended"):
        api.carry_on(".", task["id"])


def test_a_run_without_steps_to_repeat_follows_the_rows(new, ft, place):
    from bluefold import improve
    from bluefold.engine.project import Project

    files = [x for part in ("train", "practice") for x in ("--" + part, place / f"{part}.jsonl")]
    model = next((place / "models--some--model/snapshots").iterdir())
    ft("new", *files, "--model-dir", model, "--epochs", 2)  # 40 rows, 4 at a time, twice
    p = Project(".")

    def find(**s):
        return improve.proposal(p, "run-0001", propose(**s))[0].get("maxSteps")

    assert find(learningRate=1e-3) == 20 and find(batch=8) is None and find(epochs=1) is None and find(maxSteps=7) == 7
    new("--max-steps", 7)  # exactly 7 steps, whatever the rows say
    assert improve.proposal(p, "run-0002", propose(batch=8))[0]["maxSteps"] == 7


def test_what_cannot_start(planner, new, place):
    new()
    for options, text in ((dict(agent="nobody"), "Unknown agent"), (dict(agent="planner", runs=0), "runs must be"), (dict(agent="planner", minutes=0), "minutes must be"),
                          (dict(agent="planner", runs=1.5), "runs must be"), (dict(agent="planner", examples=31), "examples must be")):  # fmt: skip
        with pytest.raises(Problem, match=text):
            api.improve(".", "run-0001", **options)
    write(place / "metrics.jsonl", [{"step": 1, "loss": 1.0}])
    api.import_run(".", metrics="metrics.jsonl")
    with pytest.raises(Problem, match="made elsewhere"):
        api.improve(".", "run-0002", "planner")


class Counting:
    """Stands in for the questions of a real agent, with their tokens."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, id, prompt, schema, model=None, effort=None, **options):
        self.asked.append((id, model, effort))
        return dict(answer=self.answers.pop(0), inputTokens=100, outputTokens=10, seconds=0.1, fenced=True, model=model or "its-own")


class Here:
    """The task of an improvement, without a process of its own."""

    def check(self):
        pass

    def tell(self, *args, **options):
        pass


@pytest.fixture
def session(planner, new, monkeypatch):
    """An improvement of Claude that has not begun."""
    new()
    monkeypatch.setattr(agents, "look", lambda id: dict(installed=True, signedIn=True, name="Claude Code", version="1", account="a plan", maker="Anthropic"))
    begin = improve.tasks.begin  # the practice questions are asked as always, only the improvement itself stays in the test
    monkeypatch.setattr(improve.tasks, "begin", lambda kind, about, work, **options: work if kind == "improve" else begin(kind, about, work, **options))

    def start(*answers, **options):
        monkeypatch.setattr(agents, "ask", asked := Counting(*answers))
        return api.improve(".", "run-0001", "claude", **options)["id"], asked

    return start


def test_improvement_stops_before_starting_with_a_different_login(session, monkeypatch):
    from bluefold import choices

    monkeypatch.setattr(agents, "look", lambda id: dict(installed=True, signedIn=False, link=None))
    with pytest.raises(Problem, match="Open Agents and choose Sign in") as error:
        session()
    assert error.value.code == "agent_signed_out"
    work = api.add_agent_account("claude", "Work")["accounts"][-1]["id"]
    api.set_agent_auto_switch("claude", True)
    monkeypatch.setattr(choices.shutil, "which", lambda command: "claude")
    monkeypatch.setitem(agents.known("claude"), "account", lambda path: (True, "Claude plan"))
    with pytest.raises(Problem, match="Work") as error:
        session()
    assert error.value.code == "account_changed"
    assert api.agent_accounts("claude")["active"] == work


def test_improvement_keeps_the_approved_profile_across_rounds_and_resume(session, monkeypatch):
    work = api.add_agent_account("claude", "Work")["accounts"][-1]["id"]
    api.switch_agent_account("claude", work)
    id, planned = session(propose(maxSteps=3), dict(stop=True, reason="Enough.", settings={}), runs=2)
    api.switch_agent_account("claude", "default")
    assert api.carry_on(".", id)["id"] == id
    profiles = []

    def ask(agent, *args, **kwargs):
        profiles.append(agents.active_profile(agent).id)
        return planned(agent, *args, **kwargs)

    monkeypatch.setattr(agents, "ask", ask)
    improve.work(Here(), ".", id)
    assert profiles == [work, work]
    assert agents.active_profile("claude").id == "default"


def test_removed_profile_never_falls_back_to_another_account(session):
    work = api.add_agent_account("claude", "Work")["accounts"][-1]["id"]
    api.switch_agent_account("claude", work)
    id, planned = session()
    api.switch_agent_account("claude", "default")
    api.forget_agent_account("claude", work)
    with pytest.raises(Problem, match="account was removed"):
        api.carry_on(".", id)
    with pytest.raises(Problem, match="account was removed"):
        improve.work(Here(), ".", id)
    assert not planned.asked


def test_changed_default_directory_blocks_resume(session, monkeypatch, place):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(place / "original"))
    id, planned = session()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(place / "another"))
    with pytest.raises(Problem, match="directory changed"):
        api.carry_on(".", id)
    assert not planned.asked


def test_every_question_counts_also_those_that_were_refused(session):
    id, asked = session(propose(learningRate=-1), propose(maxSteps=12), dict(stop=True, reason="Enough.", settings={}), runs=3, model=" big-2 ", effort="high")
    improve.work(Here(), ".", id)
    s = api.improvements(".")[0]
    assert (s["model"], s["effort"], asked.asked) == ("big-2", "high", [("claude", "big-2", "high")] * 3)
    assert [(r["questions"], r["inputTokens"], r["outputTokens"], r["model"]) for r in s["rounds"]] == [(2, 200, 20, "big-2"), (1, 100, 10, "big-2")]
    assert s["spent"] == dict(questions=3, uncounted=0, inputTokens=300, outputTokens=30)


def test_the_count_stays_when_no_proposal_was_any_good(session):
    id, _ = session(*[propose(learningRate=-1)] * 3, runs=1)
    with pytest.raises(Problem, match="three times"):
        improve.work(Here(), ".", id)
    s = api.improvements(".")[0]
    assert s["rounds"] == [] and s["spent"]["inputTokens"] == 300 and (s["model"], s["effort"]) == (None, None)


def test_an_improvement_of_an_older_version_goes_on(session, place):
    id, asked = session(dict(stop=True, reason="Enough.", settings={}), runs=1)
    file = place / "improve" / id / "session.json"
    old = json.loads(file.read_text())
    del old["effort"], old["spent"], old["profileId"], old["profileKey"]
    file.write_text(json.dumps(old))
    improve.work(Here(), ".", id)
    assert asked.asked == [("claude", None, None)] and api.improvements(".")[0]["spent"]["questions"] == 1


def test_a_choice_that_cannot_be(planner, new):
    new()
    for options, text in ((dict(effort="low"), "fixed plan reads no goal"), (dict(agent="claude", effort="ultra"), "must be one of"), (dict(agent="planner", effort="low"), "takes no effort"), (dict(agent="planner", model="-x"), "Choose a model by name")):
        with pytest.raises(Problem, match=text):
            api.improve(".", "run-0001", **options)
