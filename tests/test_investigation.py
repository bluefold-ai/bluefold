"""Association is bounded by an explicit selection. Observations contain no raw context."""

import json

import pytest

from bluefold import api, investigation, projects
from bluefold.engine import Problem
from bluefold.engine.files import home


def make_log(folder):
    folder.mkdir(parents=True)
    (folder / "metrics.jsonl").write_text('{"step":1,"loss":2}\n')
    (folder / "train.py").write_text('from trl import SFTConfig\nSFTConfig(max_steps=12)\nraise Exception("RAW_SOURCE")')
    return api.training_log(str(folder))["focus"]


def test_local_recipe_only(place):
    root = place / "work"
    run = make_log(root)
    (root / "other.py").write_text("raise Exception()")
    (root / "train.yaml").write_text("batch: [")
    (root / "train_old.py").symlink_to(root / "other.py")
    (root / "secrets.json").write_text('{"PASSWORD":"RAW_SOURCE"}')
    link = api.training_sources_for_log(str(root), run)
    assert link["nearby"] == ["train.py"]
    report = link["report"]
    assert report["watchRoot"] and report["project"] == ""
    assert report["source"]["path"] == str(root)
    assert "RAW_SOURCE" not in json.dumps(report)
    assert any(e["line"] == 2 for e in report["modules"][0]["events"])
    assert not projects.known()
    assert api.training_sources_for_log(str(root / "metrics.jsonl")) == link
    with pytest.raises(Problem):
        api.training_sources_for_log(str(root), "../other")


def test_watched_folder_uses_nearest_import(place, monkeypatch):
    monkeypatch.setattr(projects, "place", lambda: place / "workspace")
    root = place / "jobs"
    child = root / "nested"
    outputs = child / "outputs"
    run = make_log(outputs)
    for folder in (root, child):
        (folder / "worker.py").write_text("from trl import SFTConfig")
        selected = api.import_project(dict(kind="local", path=str(folder)))
    linked = api.training_sources_for_log(str(outputs), run)
    assert linked["report"]["project"] == selected["project"]
    assert linked["nearby"] == ["outputs/train.py"]
    other = place / "jobs-copy"
    assert api.training_sources_for_log(str(other), make_log(other))["report"]["watchRoot"]


def test_database_names_cannot_select_sources(place, monkeypatch):
    root = place / "run"
    make_log(root)
    monkeypatch.setattr(investigation, "_read", lambda _: ("MLflow", {"run": {}}))
    assert api.training_sources_for_log(str(root), "run") is None


def window(**changes):
    return dict(dict(action="decode", metric="tpotP95Ms", before=[10, 11, 60], after=[3, 4, 5],
                     times=[1, 2, 3, 4, 5, 6], load=[10] * 6), **changes)


def test_memory_is_bounded_private_and_idempotent(place):
    scope = "PRIVATE_CONNECTION"
    assert api.observation_history(scope) == []
    rows = api.observation_history(scope, window(extra="RAW_SOURCE"))
    assert rows[0]["gain"] == 7 and rows[0]["outcome"] == "improved"
    assert api.observation_history(scope, window()) == rows
    assert not api.observation_history("other")
    for i in range(43):
        api.observation_history(scope, window(times=list(range(i + 100, i + 106))))
    assert len(api.observation_history(scope)) == 40
    saved, = (home() / "observations").glob("*.json")
    assert all(text not in saved.read_text() and text not in saved.name for text in (scope, "RAW_SOURCE"))


@pytest.mark.parametrize("changes, outcome", [
    ({"load": None}, "unmatched"), ({"load": [1, 1, 1, 2, 2, 2]}, "load"), ({"load": [0] * 6}, "load"),
    ({"metric": "reward", "action": "train"}, "regressed"), ({"metric": "evalLoss", "action": "validate"}, "improved"),
    ({"after": [11, 11, 11]}, "flat"),
])
def test_window_guardrails(place, changes, outcome):
    assert api.observation_history("a", window(**changes))[0]["outcome"] == outcome


@pytest.mark.parametrize("changes", [
    {"metric": "unknown"}, {"before": [1, True, 3]}, {"after": [1, 2, float("nan")]},
    {"times": [1, 2, 3, 3, 4, 5]}, {"load": [1]}, {"action": "../path"}, {"setting": "arbitrary"},
])
def test_reject_incomplete_or_unrecognized_input(place, changes):
    with pytest.raises(Problem):
        api.observation_history("a", window(**changes))
    assert not api.observation_history("a")


def test_inference_framework_is_a_hint_and_explicit_selection_wins(place, monkeypatch):
    monkeypatch.setattr(projects, "place", lambda: place / "workspace")
    assert api.inference_sources_for_capture(framework="vLLM")["match"] == "none"
    for name in ("one", "two"):
        root = place / name
        root.mkdir()
        (root / "serve.sh").write_text("vllm serve tiny --max-num-seqs 128")
        report = api.import_project(dict(kind="local", path=str(root)))
        if name == "one":
            found = api.inference_sources_for_capture(framework="vllm")
            assert found["match"] == "framework" and found["report"] == report
            assert api.inference_sources_for_capture(framework="SGLang")["report"] is None
    assert api.inference_sources_for_capture(framework="vLLM") == {"match": "ambiguous", "report": None}
    assert api.inference_sources_for_capture(report["project"], "vLLM") == {"match": "selected", "report": report}


def test_matching_steps_quality_and_failures(place):
    paired = window(action="train", metric="stepTime", paired=True, times=[8, 9, 10] * 2,
                    setting="batch", values=[8, 4], validation=[1.1, 1.2])
    row = api.observation_history("train", paired)[0]
    assert row["outcome"] == "quality" and row["steps"] == [8, 9, 10]
    assert row["values"] == [8, 4] and row["setting"] == "batch"
    assert api.observation_history("train", dict(paired, failed=True))[0]["outcome"] == "failed"
    with pytest.raises(Problem):
        api.observation_history("train", dict(paired, times=[8, 9, 10, 8, 9, 11]))
    with pytest.raises(Problem):
        api.observation_history("gpu", window(paired=True, times=[1, 2, 3] * 2))
    assert api.observation_history("gpu", window(preemptions=[0, 0, 0, 0, 1, 2]))[0]["outcome"] == "preemptions"


def test_long_training_keeps_actual_latest_steps(place):
    from bluefold.training_metrics import metric_series

    loss, = metric_series({"loss": [(i, 2.0) for i in range(1000)]})
    assert len(loss["points"]) <= 120
    assert loss["recent"] == [[i, 2.0] for i in range(968, 1000)]
