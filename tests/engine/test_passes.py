"""How many times a run goes through the training rows when nobody says."""

import json
from pathlib import Path

import pytest
import yaml

from bluefold import platforms
from bluefold.engine import api

from .conftest import REVISION, write

requires_training = pytest.mark.skipif(platforms.WINDOWS, reason="Training requires WSL2 on Windows")


def make(place, rows, tool="trl", method="sft", **settings):
    answer = dict(chosen="a", rejected="b") if method == "dpo" else dict(response="a")
    for part, count in (("train", rows), ("practice", 4)):
        write(place / f"{part}.jsonl", [{"prompt": f"{part} {i}", **answer} for i in range(count)])
    made = api.create_run("p", place / "train.jsonl", place / "practice.jsonl", tool=tool, method=method, model_dir=place / "models--some--model/snapshots" / REVISION, settings=settings)
    folder = Path(made["folder"])
    job, config = json.loads((folder / "job.json").read_text()), yaml.safe_load((folder / "config.yaml").read_text())
    used = api.run("p", made["run"])["settings"]
    steps = config["iters"] // config["grad_accumulation_steps"] if tool == "mlx-lm" else config["max_steps"]
    assert used["epochs"] == job["epochs"] and used["maxSteps"] == job["limits"]["maxSteps"] == steps
    return used["epochs"], steps


RULE = {1: 20, 10: 20, 40: 20, 41: 20, 80: 10, 160: 5, 240: 4, 266: 4, 267: 3, 1000: 3, 1001: 2, 3000: 2, 3001: 1}


@requires_training
@pytest.mark.parametrize("tool, method", [("trl", "sft"), ("mlx-lm", "sft"), ("axolotl", "sft"), ("trl", "dpo")])
@pytest.mark.parametrize("rows", RULE)
def test_the_number_of_rows_decides(place, rows, tool, method):
    """Pairs are shown once, whatever their number."""
    epochs = 1 if method == "dpo" else RULE[rows]
    assert make(place, rows, tool, method) == (epochs, -(-rows // 4) * epochs)


@requires_training
def test_a_given_number_counts(place):
    assert make(place, 40, epochs=1) == (1, 10)
    assert make(place, 40, epochs=0.5) == (0.5, 5)
    assert make(place, 4000, epochs=5) == (5, 5000)
    assert make(place, 40, epochs=None) == (20, 200)  # an empty field in a form
    assert make(place, 40, maxSteps=7) == (None, 7)
    assert make(place, 40, maxSteps=7, epochs=2) == (2, 7)
    assert make(place, 40, method="dpo", epochs=3) == (3, 30)
    assert make(place, 40, method="dpo", maxSteps=7) == (None, 7)


def test_the_rule_is_said_wherever_it_can_be_set(place, capsys):
    from bluefold.engine.cli import main

    row = next(r for r in api.settings("trl", "sft") if r["name"] == "epochs")
    rule = row["text"].split(". ", 1)[1]
    assert row["default"] is None and "800 rows" in rule and "pairs" in rule
    with pytest.raises(SystemExit):
        main(["new", "--help"])
    texts = [capsys.readouterr().out, *((Path(__file__).parent.parent.parent / name).read_text() for name in ("docs/api.md",))]
    assert all(rule in " ".join(t.split()) for t in texts)


@requires_training
def test_an_old_project_keeps_its_numbers(place):
    """As 0.6.1 wrote it: 1.0 in the history, also with maxSteps, and nothing in job.json."""
    make(place, 40)
    history, file = place / "p/history.jsonl", place / "p/runs/run-0001/job.json"
    job = json.loads(file.read_text())
    del job["epochs"]
    job["limits"]["maxSteps"] = 10
    file.write_text(json.dumps(job))
    events = [json.loads(x) for x in history.read_text().splitlines()]
    events[0]["settings"].update(epochs=1.0, maxSteps=10)
    write(history, events)
    assert make(place, 40) == (20, 200)
    old, new = api.runs("p")
    assert (old["settings"]["epochs"], old["settings"]["maxSteps"], new["settings"]["epochs"]) == (1.0, 10, 20.0)
    assert old["set"] == new["set"] and api.run("p", "run-0001")["state"] == "ready"
