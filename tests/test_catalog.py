"""The list of tools, and the commands around them."""

import ast
import json
import shlex
from pathlib import Path

import pytest

from bluefold import api, catalog, cli, logs

FILES = Path(__file__).parent / "files"


@pytest.fixture
def run_cli(place, capsys):  # noqa: F811
    def call(*args, code=0):
        capsys.readouterr()
        assert cli.main([str(a) for a in args]) == code
        said = capsys.readouterr()
        return said.err if code else said.out

    return call


def test_every_tool_says_what_bluefold_does_with_it():
    found = api.tools()
    assert [t["id"] for t in found] == catalog.ORDER  # none is missing, and none is there twice
    assert set(catalog.CONNECTS) | set(catalog.CHANGED) <= set(catalog.ORDER)
    for t in found:
        assert t.keys() == found[0].keys() and t["what"] and t["license"] and t["link"].startswith("https://"), t["id"]
        assert t["label"] in catalog.HOW and t["how"], t["id"]
        if t["id"] in catalog.CONNECTS and t["tested"]:
            assert t["version"] in t["tested"], f"{t['id']} was tried in another version than the one in the list"
    # Tools with the same label stand together, because the window explains each label once.
    pairs = [(t["kind"], t["label"]) for t in found]
    assert len({p for p in pairs}) == 1 + sum(a != b for a, b in zip(pairs, pairs[1:], strict=False))


def test_tools_in_a_terminal(run_cli):
    text = run_cli("tools")
    assert all(id in text for id in catalog.ORDER) and "yoomi tools show" in text
    text = run_cli("tools", "--kind", "serve")
    assert "vllm" in text and "promptfoo" not in text
    text = run_cli("tools", "show", "wandb")
    assert "Shows your runs" in text and "uploads the numbers to your account there" in text
    assert json.loads(run_cli("tools", "show", "trl", "--json"))["installed"] is True
    assert "No tool named nothing" in run_cli("tools", "show", "nothing", code=1) and "One of: trl" in run_cli("tools", "show", code=1)


def test_a_log_in_a_terminal(run_cli, place, capsys):
    text = run_cli("log", FILES / "tensorboard")
    assert text.startswith("TensorBoard") and "train/loss" in text and "▁" in text
    assert "learning_rate" not in run_cli("log", FILES / "mlruns", "--number", "train/loss", "--run", "first").split("more:")[0]
    err = run_cli("log", FILES / "mlruns", "--number", "lossy", "--number", "train/loss", code=1)
    assert "lossy" in err and "train/loss" in err
    assert cli.main(["log", str(FILES / "mlruns"), "--number", "lossy", "--json"]) == 1
    assert "lossy" in json.loads(capsys.readouterr().out)["error"]
    assert "nope" in run_cli("log", FILES / "mlruns", "--run", "nope", code=1)
    assert "is now next to your own runs" in run_cli("log", FILES / "mlruns", "--keep", "--run", "first", "--name", "From MLflow")
    assert [(r["run"], r["userNote"]) for r in api.runs(".")] == [("run-0001", "From MLflow")]
    text = run_cli("curves", "run-0001")
    assert (place / "tensorboard/run-0001").is_dir() and "tensorboard --logdir" in text and "Weights & Biases, uploads the numbers" in text
    assert "Say which one" in run_cli("log", FILES / "mlruns", "--keep", code=1)


@pytest.mark.parametrize("name", ["my project", "it's $HOME", 'a "b" `c`!', "back\\slash"])
def test_commands_survive_odd_folder_names(name):
    folder = f"/x/{name}/tensorboard"
    for c in logs.commands(folder):
        words = shlex.split(c["command"])
        if c["tool"] == "Trackio":
            code = ast.parse(words[2]).body[1].value  # import trackio; trackio.import_tf_events(FOLDER, project=NAME)
            assert (ast.literal_eval(code.args[0]), ast.literal_eval(code.keywords[0].value)) == (folder, name)
        else:
            assert words[-1] == folder


def test_a_wrong_name_of_an_improvement(run_cli):
    assert "No improvement called improve-x" in run_cli("carry-on", "improve-x", code=1)


def test_every_call_is_described():
    text = (Path(__file__).parent.parent / "docs/api.md").read_text()
    assert not [name for name in api.__all__ if name != "Problem" and f"{name}(" not in text]
