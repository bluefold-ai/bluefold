"""What people read in a terminal. Every other test asks for --json, so a mistake in these sentences would go unnoticed."""

import json
import re
import shlex
import shutil
from pathlib import Path

import pytest

from bluefold import api, cli, endpoint

from .conftest import propose
from .engine.conftest import REVISION

FILES = Path(__file__).parent / "files"
RESULTS = Path(__file__).parent / "engine/results"


@pytest.fixture
def say(place, capsys, monkeypatch):
    """Runs a command without --json and returns everything it printed. Agents and models of this computer do not count."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HF_HUB_CACHE", str(place / "no-models"))

    def call(*args, code=0):
        capsys.readouterr()
        ended = cli.main([*map(str, args)])
        text = "".join(capsys.readouterr())
        assert (ended or 0) == code, text
        assert text.strip() and not re.search(r"\bNone\b|\bnan\b|\{'|\['| object at 0x", text), text
        return text

    return call


@pytest.fixture
def files(place):
    return [x for part in ("train", "practice", "test") for x in ("--" + part, place / f"{part}.jsonl")]


@pytest.fixture
def made(say, files, place):
    """Two runs that are ready, made with the command line."""
    for _ in range(2):
        text = say("new", *files, "--model-dir", place / "models--some--model/snapshots" / REVISION, "--max-steps", 10)
    assert "run-0002 is ready" in text and "Next: loopomi run run-0002" in text
    return "run-0001"


def test_from_the_first_run_to_the_last_check(say, made, planner):
    assert "All 10 steps done" in say("run", made) and "All 10 steps done" in say("watch", made, "--once")
    assert "30 of 30 answers are the same as the right answer" in say("answer", made) and "0 of 30 answers" in say("answer", made, "--base")
    planner.plan(propose("Longer.", maxSteps=20), dict(stop=True, reason="This is enough.", settings={}))
    text = say("improve", made, "--agent", "planner", "--runs", 3, "--examples", 2)
    assert "Planner will also get up to 2 practice questions with their answers, and your system prompt." in text
    assert "run-0003: Longer.\n  Changed: maxSteps 20" in text and "No new run: This is enough." in text
    assert text.count("This is enough.") == 1 and "\nrun-0003 did best, with 30 of 30" in text and "Next: loopomi verdict run-0003" in text
    id = api.improvements(".")[0]["id"]
    assert id in say("improvements") and "2. no new run: This is enough." in say("improvements", id) and "Propose the settings" in say("improvements", id, "--round", 1)
    assert "This improvement has ended" in say("carry-on", id, code=1)
    assert "To go on, add --yes" in say("verdict", "run-0003")
    first, again = say("verdict", "run-0003", "--yes"), say("verdict", "run-0003")
    assert "Better. " in first and "Right before training 0, after 30, of 30" in first and first.endswith(again)
    assert "TensorBoard" in say("curves", "run-0003") and "30 of 30" in say("runs") and say("tasks")
    api.open_project(".")  # as loopomi serve does
    assert "run-0003" in endpoint.told(".") and "run-0003 answers as " in endpoint.told(".", "run-0003")


def test_the_fixed_plan_says_why_it_stops(say, made):
    text = say("improve", made, "--runs", 2)
    assert "No new run: run-0001 already gets every practice question right" in text and "Next: loopomi verdict run-0001" in text


def test_one_step_after_the_other(say, made, files, place):
    assert "5 minutes" in say("limit", made, 5) and "limit" in say("limit", made, "--none")
    assert say("set-test", made, "--test", place / "test.jsonl")
    assert "30" in say("check", *files)
    assert "has not finished training" in say("release", made, code=1) and "Next: loopomi answer run-0001" in say("run", made)
    assert "Get the practice answers first" in say("release", made, code=1) and say("answer", made)
    assert "released to run-0001" in say("release", made)
    assert "test questions answered" in say("answer", made, "--test")
    assert "run-0001: finished" in say("stop", made)


@pytest.mark.parametrize("words", ["tools", "tools show trl", "tools show wandb", "tools --kind evaluate", "models", "tasks", "settings", "settings --tool mlx-lm", "agents", "computers", "improvements", "comparisons", "runs", "sample"])
def test_lists_and_empty_projects(say, words):
    say(*words.split())


def test_files_of_other_tools(say, place):
    assert "promptfoo" in say("results", RESULTS / "promptfoo.json")
    text = say("compare", RESULTS / "inspect-old.eval", RESULTS / "inspect-new.eval", "--metric", "match")
    assert re.search(r"better|worse|uncertain", text, re.I) and say("comparisons")
    assert "TensorBoard, 2 runs" in say("log", FILES / "tensorboard")
    (place / "examples.csv").write_text("question,answer\n" + "".join(f"What is {i} plus one?,{i + 1}\n" for i in range(200)))
    text = say("split", place / "examples.csv")
    assert "Read as: " in text and "Next: loopomi new --train" in text
    assert "First: loopomi models download HuggingFaceTB/SmolLM2-135M-Instruct --yes" in text  # no model is here yet


def test_from_one_file_to_a_run_with_the_printed_commands(say, place, files, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(place))  # there is one model in it
    (place / "examples.csv").write_text("question,answer\n" + "".join(f"What is {i} plus one?,{i + 1}\n" for i in range(200)))
    printed = lambda text: shlex.split(text.split("Next: loopomi ")[1])  # noqa: E731
    text = say("split", place / "examples.csv")
    assert "First:" not in text and "--train uploads/split-" in text and text.strip().endswith("--model some/model")
    monkeypatch.setattr(cli, "first_tool", lambda method="sft": next(t for t in api.tools() if t["id"] == "trl"))
    text = say(*printed(text), "--max-steps", 10)
    assert "With TRL. Choose another tool with --tool" in text and "First:" not in text and "run-0001 is ready" in text
    text = say(*printed(text))
    assert "All 10 steps done" in text
    text = say(*printed(text))
    assert "answers are the same" in text and "Next: loopomi improve run-0001" in text
    assert "some/other is not on this computer. Download it first: loopomi models download some/other --yes" in say("new", *files, "--model", "some/other", code=1)


def test_a_new_job_says_which_tool_is_missing(say, place, files):
    shutil.rmtree(place / "home/tools")
    text = say("new", *files, "--tool", "trl", "--model-dir", place / "models--some--model/snapshots" / REVISION)
    assert text.startswith("First: loopomi tools install trl\n") and "run-0001 is ready" in text


@pytest.mark.parametrize("words, text", [
    ("run run-0009", "run-0009"), ("improve run-0009", "run-0009"), ("merge run-0009", "run-0009"), ("verdict run-0009", "run-0009"), ("tools show nothing", "nothing"), ("log nowhere", "nowhere"),
    ("computers add box", "loopomi computers add mybox"), ("carry-on improve-00000000", "No improvement called"), ("pack kit", "Say what to bring"),
])  # fmt: skip
def test_mistakes_are_one_plain_sentence(say, made, words, text):
    said = say(*words.split(), code=1)
    assert said.startswith("loopomi: ") and text in said and "Traceback" not in said and len(said.splitlines()) < 4


def test_json_is_the_same_everywhere(say, made):
    assert [r["run"] for r in json.loads(say("runs", "--json"))] == ["run-0001", "run-0002"]
