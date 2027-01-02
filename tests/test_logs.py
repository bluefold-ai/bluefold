"""Logs of other tools. The files in tests/files were written by the real tools, and only names of people and computers were taken out."""

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from bluefold import api, logs, platforms
from bluefold.engine import Problem

FILES = Path(__file__).parent / "files"


@pytest.fixture
def base(place):
    """Real tables of MLflow 3.19.0 and Trackio 0.47.1, with their real rows."""

    def make(name, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(target)
        con.executescript((FILES / f"{name}.sql").read_text())
        con.close()
        return target

    return make


def numbers(path, tag):
    kind, runs = logs.read(path)
    return kind, {name: [round(v, 4) for _, v, _ in tags[tag]] for name, tags in runs.items() if tag in tags}


def test_tensorboard(place):
    shutil.copytree(FILES / "tensorboard", place / "tb")
    kind, runs = logs.read(place / "tb")
    assert kind == "TensorBoard" and set(runs) == {"run-a", "run-b"}
    tag, points = next(iter(runs["run-b"].items()))
    assert [p[0] for p in points] == list(range(1, 41)) and 1.7e9 < points[0][2] < 1.9e9
    assert points[0][1] > points[-1][1] > 0
    seen = api.read_log(str(place / "tb"))
    assert seen["kind"] == "TensorBoard" and {r["name"]: r["steps"] for r in seen["runs"]} == {"run-a": 40, "run-b": 40} and tag in seen["tags"]
    assert seen["series"][seen["shown"][0]]


def test_a_growing_file_is_read_on_and_a_cut_one_waits(place):
    whole = next((FILES / "tensorboard/run-b").iterdir()).read_bytes()
    file = place / "events.out.tfevents.1.computer"
    steps = lambda: len(next(iter(logs.read(file)[1].values()))["reward/mean"])  # noqa: E731
    file.write_bytes(whole[:1500])  # in the middle of a record
    early = steps()
    file.write_bytes(whole)
    assert 0 < early < steps() == 40


def test_mlflow_and_trackio(place, base):
    file = base("mlflow", place / "work/mlflow.db")
    kind, found = numbers(file, "train/loss")
    assert kind == "MLflow" and set(found) == {"small/first", "small/second"} and all(len(v) == 40 for v in found.values())
    shutil.copytree(FILES / "mlruns", place / "mlruns")
    kind, stored = numbers(place / "mlruns", "train/loss")
    assert kind == "MLflow" and set(stored) == {"first", "second"} and stored["first"] == found["small/first"]
    assert numbers(place / "work", "train/loss")[1] == found  # also found below a folder
    kind, tracked = numbers(base("trackio", place / "trackio/small.db"), "train/loss")
    assert kind == "Trackio" and [len(v) for v in tracked.values()] == [40]
    assert all("note" not in tags for tags in logs.read(place / "trackio/small.db")[1].values())  # text is no number


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_json_lines_keep_the_first_step_and_skip_an_unfinished_last_line(place, encoding):
    path = place / "metrics.jsonl"
    path.write_text('{"step": 1, "loss": 3}\n{"step": 2, "loss": 2.5}\n{"step": 3, "loss":', encoding=encoding)
    assert numbers(path, "loss")[1] == {place.name: [3, 2.5]}


def test_lines_of_json_in_the_ways_of_several_tools(place):
    def file(folder, name, rows):
        (place / folder).mkdir()
        (place / folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return logs.read(place / folder)

    kind, runs = file("verl-run", "metrics.jsonl", [{"step": s, "data": {"train/loss": 1 / s, "val": {"loss": 2 / s}}} for s in (1, 2, 4)])
    assert (kind, runs["verl-run"]["val/loss"]) == ("verl", [(1, 2.0, None), (2, 1.0, None), (4, 0.5, None)])
    kind, runs = file("factory", "trainer_log.jsonl", [{"current_steps": 5, "total_steps": 10, "loss": 1.5, "lr": 1e-4, "elapsed_time": "0:00:05"}])
    assert kind == "LlamaFactory" and runs["factory"]["loss"] == [(5, 1.5, None)] and "elapsed_time" not in runs["factory"]
    kind, runs = file("swift", "logging.jsonl", [{"loss": 1.25, "global_step/max_steps": "5/100"}, {"train_runtime": 3}])
    assert kind == "ms-swift" and runs["swift"]["loss"] == [(5, 1.25, None)]
    # A column with the clock is the time, whatever its form, and not a number to look at.
    for n, when in enumerate((1798155462.5, 1798155462500, "2026-12-24T23:37:42.500000+00:00")):
        _, runs = file(f"clock-{n}", "metrics.jsonl", [{"step": 1, "loss": 1, "timestamp": when}])
        assert runs[f"clock-{n}"] == {"loss": [(1, 1.0, 1798155462.5)]}
    _, runs = file("since", "metrics.jsonl", [{"step": 1, "loss": 1, "time": 12.5}])
    assert runs["since"]["time"] == [(1, 12.5, None)]


def test_a_table_and_every_checkpoint_of_a_trainer(place):
    (place / "chart.csv").write_text("Step,run - loss,run - loss__MIN\n1,2.5,2.4\n2,NaN,\n3,1.5,1.5\n")
    kind, runs = logs.read(place / "chart.csv")
    assert kind == "Table" and runs["chart"]["run - loss"] == [(1, 2.5, None), (3, 1.5, None)]
    for steps in (10, 20):
        (place / f"out/checkpoint-{steps}").mkdir(parents=True)
        (place / f"out/checkpoint-{steps}/trainer_state.json").write_text(json.dumps(dict(log_history=[dict(step=s, loss=1 / s) for s in range(1, steps + 1)])))
    assert [len(t["loss"]) for t in logs.read(place / "out")[1].values()] == [20]


@pytest.mark.parametrize(
    "name, lines",
    [
        ("scalars.json", ('{"step": 1, "loss": 2.5}\n', '{"step": 2, "loss": 1.5}\n')),
        ("scalars.json", ('{"step": 1, "loss": 2.5}\n',)),
        ("SCALARS.JSON", ('{"step": 1, "loss": 2.5}\n', '{"step": 2, "loss": 1.5}\n')),
    ],
    ids=["two-lines", "one-line", "uppercase"],
)
def test_json_lines_saved_with_json_extension(place, name, lines):
    body = "".join(lines)
    control = place / "control.jsonl"
    scalars = place / name
    control.write_text(body, encoding="utf-8")
    scalars.write_text(body, encoding="utf-8")
    control_kind, control_runs = logs.read(control)
    scalars_kind, scalars_runs = logs.read(scalars)
    assert scalars_kind == control_kind == "Lines of JSON"
    assert list(scalars_runs.values()) == list(control_runs.values())


@pytest.mark.parametrize(
    "content, expected",
    [
        ('{"model": "demo", "hidden_size": 768}\n', r"config\.json is not a trainer_state\.json"),
        ('{\n  "model": "demo"\n}\n', r"config\.json is not a trainer_state\.json"),
        ('[\n{"step": 1, "loss": 2.5},\n{"step": 2, "loss": 1.5}\n]\n', r"config\.json is not a trainer_state\.json"),
        ("not json\n", r"config\.json could not be read as a log"),
    ],
    ids=["single-line-config", "pretty-config", "json-list", "malformed"],
)
def test_non_log_json_still_fails_naming_the_file(place, content, expected):
    config = place / "config.json"
    config.write_text(content, encoding="utf-8")
    with pytest.raises(Problem, match=expected):
        logs.read(config)


@pytest.mark.parametrize(
    "name, content, kind",
    [
        ("EXPORT.CSV", "step,loss\n1,2.5\n2,1.5\n", "Table"),
        ("EXPORT.TSV", "step\tloss\n1\t2.5\n2\t1.5\n", "Table"),
        ("STATE.JSON", '{"log_history": [{"step": 1, "loss": 2.5}, {"step": 2, "loss": 1.5}]}', "Hugging Face trainer"),
    ],
    ids=["csv", "tsv", "trainer-json"],
)
def test_log_extensions_ignore_case(place, name, content, kind):
    export = place / name
    control = place / ("control" + export.suffix.lower())
    for path in (control, export):
        path.write_text(content, encoding="utf-8")
        found, runs = logs.read(path)
        assert found == kind
        assert list(runs.values()) == [{"loss": [(1, 2.5, None), (2, 1.5, None)]}]


def test_a_table_finds_its_step_in_any_case(place):
    for name, step_column in (("control.csv", "Step"), ("metrics.csv", "STEP"), ("mixed.csv", "Global_Step")):
        (place / name).write_text(f"{step_column},loss,MyLoss\n1,2.5,4\n2,1.5,2\n")
        kind, runs = logs.read(place / name)
        assert kind == "Table"
        assert runs[name[:-4]] == {
            "loss": [(1, 2.5, None), (2, 1.5, None)],
            "MyLoss": [(1, 4.0, None), (2, 2.0, None)],
        }


def test_step_still_wins_over_global_step_whatever_the_case(place):
    for name, columns, rows, steps in (
        ("ordered.csv", "step,global_step", ("1,100,2.5", "2,200,1.5"), (1, 2)),
        ("reordered.csv", "global_step,step", ("100,1,2.5", "200,2,1.5"), (1, 2)),
        ("mixed.csv", "STEP,Global_Step", ("3,300,2.5", "4,400,1.5"), (3, 4)),
        ("both_cases.csv", "Step,step", ("3,1,2.5", "4,2,1.5"), (1, 2)),
    ):
        (place / name).write_text(f"{columns},loss\n" + "\n".join(rows) + "\n")
        _, runs = logs.read(place / name)
        assert runs[name[:-4]] == {"loss": [(steps[0], 2.5, None), (steps[1], 1.5, None)]}


def test_what_is_no_log_is_said_plainly(place):
    (place / "empty").mkdir()
    (place / "text.jsonl").write_text('{"hello": "world"}\n')
    (place / "broken.db").write_text("this is no database")
    for path, words in ((place / "nothing", "Not found"), (place / "empty", "No numbers found"), (place / "text.jsonl", "No numbers found"), (place / "broken.db", "could not be read")):
        with pytest.raises(Problem, match=words):
            logs.read(path)


def test_one_of_these_runs_next_to_our_own(place, base, new, ft):
    file = base("mlflow", place / "mlflow.db")
    with pytest.raises(Problem, match="more than one run") as e:
        api.keep_log(".", str(file))
    assert e.value.code == "choose" and "small/first" in e.value.detail
    made = api.keep_log(".", str(file), run="small/first", name="From MLflow")
    row = api.run(".", made["run"])
    assert (row["metricsFrom"], row["step"], row["userNote"], row["tool"], row["state"]) == ("MLflow", 40, "From MLflow", None, "unknown")
    assert api.metrics(".", made["run"])["rows"][0]["loss"] == pytest.approx(2.0, abs=0.05)
    shutil.copytree(FILES / "tensorboard/run-b", place / "rewards")
    with pytest.raises(Problem, match="holds no loss"):
        api.keep_log(".", str(place / "rewards"))


@pytest.mark.skipif(platforms.WINDOWS, reason="Training requires WSL2 on Windows")
def test_our_runs_for_other_tools(place, new, ft):
    run = new()["run"]
    with pytest.raises(Problem, match="no numbers yet"):
        api.write_log(".", run)
    ft("run", run)
    made = api.write_log(".", run)
    assert Path(made["folder"]) == (place / "tensorboard").resolve()
    # What we write is what we read, and the real TensorBoard read the same file format when it was made (see docs).
    kind, runs = logs.read(made["folder"])
    ours = [(r["step"], round(r["loss"], 5)) for r in api.metrics(".", run)["rows"] if "loss" in r]
    assert kind == "TensorBoard" and [(s, round(v, 5)) for s, v, _ in runs[run]["train/loss"]] == ours
    assert {c["tool"]: c["sends"] for c in made["commands"]} == {"TensorBoard": False, "Trackio": False, "Aim": False, "SwanLab": True, "Weights & Biases": True}
    assert all(made["folder"] in c["command"] for c in made["commands"])


def test_memory_says_whose_it_is(tmp_path):
    """On a Mac the number is what the whole computer uses, so it must not look like the training's."""
    row = dict(step=1, loss=1.0, memory=2.5)
    for name in ("gpu/memory_gib", "computer/memory_gib"):
        assert set(logs.read(logs.write_events(tmp_path / name[:3], [row], memory=name))[1][name[:3]]) == {"train/loss", name}


def test_a_long_line_keeps_its_shape():
    points = [(s, 0.0, None) for s in range(100_000)]
    points[50_123] = (50_123, 9.0, None)
    short = logs.fewer(points)
    assert len(short) <= logs.MOST_POINTS and max(p[1] for p in short) == 9.0 and (short[0][0], short[-1][0]) == (0, 99_999)


def test_kept_metrics_keep_one_canonical_field_and_no_test_timestamps():
    tags = {
        "train/loss": [(8, 1.1, 100)],
        "loss": [(8, 1.7, 100)],
        "evalLoss": [(8, 1.33, 100)],
        "learningRate": [(8, 1e-4, 100)],
        "gradNorm": [(8, 3.5, 100)],
        "reward_std": [(10, 0.65, 104)],
        "test/mean_token_accuracy": [(8, 0.71, 2), (13, 0.75, 110)],
    }
    assert logs.as_rows(tags) == [
        dict(step=8, loss=1.1, evalLoss=1.33, learningRate=1e-4, gradNorm=3.5, seconds=0),
        dict(step=10, reward_std=0.65, seconds=4),
    ]
    with pytest.raises(Problem, match="holds no loss"):
        logs.as_rows({"reward_std": tags["reward_std"], "test/loss": tags["loss"]})


def test_verl_experiments_in_folder(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    first = project / "first.jsonl"
    first.write_text('{"step":1,"data":{"loss":2}}\n{"step":2,"data":{"loss":1}}\n')
    (project / "train.jsonl").write_text('{"prompt":"a","response":"b"}\n')
    assert logs.read(project) == logs.read(first)
    (project / "second.jsonl").write_text('{"step":1,"data":{"loss":3}}\n')
    assert logs.read(tmp_path) == ("verl", {
        "project/first": {"loss": [(1, 2.0, None), (2, 1.0, None)]},
        "project/second": {"loss": [(1, 3.0, None)]},
    })
    assert {p.name for _, p in logs.places(project)} == {"first.jsonl", "second.jsonl"}


def test_verl_folder_probe_skips_oversized_first_row(tmp_path):
    large = tmp_path / "large.jsonl"
    large.write_text(json.dumps({"step": 1, "data": {}, "text": "x" * 1_000_000}) + "\n")
    assert not logs.verl_log(large)
