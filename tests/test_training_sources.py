import json
import os
import sys
from pathlib import Path

import pytest

from bluefold import convert, training_sources
from bluefold.engine import Problem, data
from bluefold.engine.files import lines
from bluefold.engine.project import Project
from bluefold.training_audit import training_data_audit
from bluefold.training_sources import training_source


def _pair(question):
    return dict(prompt=question, chosen="correct", rejected="incorrect")


def _saved(tmp_path, test=True):
    project = Project(tmp_path)
    rows = {key: [data.parse(dict(id=key, **_pair(key)))] for key in ("train", "practice")}
    name = project.save_set(rows)
    held_out = project.save_test([data.parse(dict(id="final", prompt="hidden", response="secret"))]) if test else None
    project.add("created", "run-0001", method="dpo", set=name, testSet=held_out)
    return project, name, held_out


@pytest.mark.parametrize("test", [True, False])
def test_reuse_preserves_current_splits_ids_and_method_without_touching_history(tmp_path, test):
    project, name, _ = _saved(tmp_path, test)
    if test:
        project.give_test("run-0001", [data.parse(dict(prompt="other", response="private target", id="new"))], [])
    history = project.history.read_bytes()
    result = training_source(tmp_path, dict(kind="run", run="run-0001"))
    assert result["method"] == "dpo"
    assert ("test" in result["files"]) is test
    assert "private target" not in json.dumps(result)
    report = training_data_audit(**result["files"], method=result["method"])
    assert report["ready"] and report["rows"] == dict(train=1, practice=1, test=int(test))
    parts, _ = data.read_set(result["files"]["train"], result["files"]["practice"], result["files"].get("test"), "dpo")
    assert project.save_set(parts) == name
    if test:
        assert parts["test"] == project.test("run-0001")
        assert "private target" not in Path(result["files"]["train"]).read_text()
    assert project.history.read_bytes() == history


@pytest.mark.parametrize("split", ["train", "practice", "test"])
def test_tampered_data_cannot_be_reused(tmp_path, split):
    _, name, held_out = _saved(tmp_path)
    path = tmp_path / "data" / ("tests" if split == "test" else name) / f"{held_out if split == 'test' else split}.jsonl"
    path.write_text(path.read_text().replace("secret", "modified").replace("correct", "modified"))
    with pytest.raises(Problem, match="changed"):
        training_source(tmp_path, dict(kind="run", run="run-0001"))


def test_missing_or_external_run(tmp_path):
    project = Project(tmp_path)
    project.add("created", "run-0001", set="../../invalid", method="sft", testSet=None)
    for run in ("run-0001", "run-9999", "../../other"):
        with pytest.raises(Problem):
            training_source(tmp_path, dict(kind="run", run=run))


def test_folder_preserves_shard_order_and_split_membership(tmp_path):
    folder = tmp_path / "mounted"
    folder.mkdir()
    for index in (1, 0):
        (folder / f"train-{index:05d}-of-00002.jsonl").write_text(lines([_pair(str(index))]))
    (folder / "validation.csv").write_text("prompt,chosen,rejected\nask,yes,no\n")
    (folder / "test.json").write_text(json.dumps([_pair("hidden")]))
    (folder / "dataset_info.json").write_text("{}")
    result = training_source(tmp_path, dict(kind="folder", path=str(folder)))
    assert result["name"] == folder.name
    files = result["files"]
    audit = training_data_audit(**files, method="auto")
    assert audit["ready"] and audit["method"] == "dpo"
    rows, _ = data.read_set(**files, method="dpo")
    assert [r.question for r in rows["train"]] == ["0", "1"]
    assert rows["practice"][0].question == "ask"
    assert rows["test"][0].response == "correct"
    assert rows["test"][0].rejected is None
    for path in files.values():
        assert Path(path).is_relative_to(tmp_path / "uploads")
        if os.name != "nt":
            assert Path(path).stat().st_mode & 0o077 == 0


def test_train_only_for_automatic_split(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "train.tsv").write_text("instruction\toutput\n" + "".join(f"{i}\ttext\n" for i in range(10)))
    result = training_source(tmp_path, dict(kind="folder", path=folder))
    assert "files" not in result
    split = convert.split(tmp_path, result["file"], method="auto")
    assert split["method"] == "sft" and training_data_audit(**split["files"])["ready"]


@pytest.mark.parametrize("names", [
    ["test.jsonl"], ["train.jsonl", "test.jsonl"], ["train.jsonl", "train.csv"],
    ["train.jsonl", "valid.csv", "dev.jsonl"], ["train-00001-of-00002.jsonl"],
    ["train-00000-of-00002.jsonl", "train-00001-of-00003.jsonl"],
    ["train.jsonl", "other.jsonl"], ["train.jsonl", "practice.arrow"],
])
def test_partial_or_ambiguous_layouts_fail_closed(tmp_path, names):
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(Problem, match="train"):
        training_source(tmp_path, dict(kind="folder", path=tmp_path))


def test_overlap_and_failed_staging_leave_no_copies(tmp_path):
    folder = tmp_path / "dataset"
    folder.mkdir()
    for name in ("train", "practice"):
        (folder / f"{name}.jsonl").write_text(lines([_pair("secret")]))
    with pytest.raises(Problem, match="multiple splits") as err:
        training_source(tmp_path, dict(kind="folder", path=folder))
    assert "secret" not in str(err.value)
    assert not list((tmp_path / "uploads").iterdir())


@pytest.mark.parametrize("part", ["train", "practice", "test"])
def test_individual_part_is_never_split(tmp_path, part):
    path = tmp_path / "arbitrary.ndjson"
    path.write_text(lines([dict(id="source-id", messages=[dict(role="user", content="q")], response="a")]))
    result = training_source(tmp_path, dict(kind="part", path=path, part=part))
    assert set(result["files"]) == {part}
    assert data.read(result["files"][part])[0].id == "source-id"


@pytest.mark.parametrize("extra", [dict(chosen="first"), dict(non_preferred_output="second")])
def test_reject_incomplete_preferences(tmp_path, extra):
    path = tmp_path / "one.jsonl"
    path.write_text(lines([dict(prompt="secret", response="secret", **extra)]))
    with pytest.raises(Problem) as err:
        training_source(tmp_path, dict(kind="part", path=path, part="test"))
    assert "secret" not in str(err.value)


def test_reject_link_and_size_limits(tmp_path, monkeypatch):
    path = tmp_path / "one.jsonl"
    path.write_text(lines([_pair("large")]))
    link = tmp_path / "linked.jsonl"
    link.symlink_to(path)
    with pytest.raises(Problem):
        training_source(tmp_path, dict(kind="part", path=link, part="train"))
    monkeypatch.setattr(training_sources, "_LIMIT", 1)
    with pytest.raises(Problem, match="128 MiB"):
        training_source(tmp_path, dict(kind="part", path=path, part="train"))


def test_missing_pyarrow_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    path = tmp_path / "dataset.parquet"
    path.touch()
    with pytest.raises(Problem, match="PyArrow"):
        training_source(tmp_path, dict(kind="parquet", path=path))


def test_parquet_conversational_and_presplit(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    folder = tmp_path / "snapshot"
    folder.mkdir()
    train = folder / "train.parquet"
    chats = [dict(messages=[dict(role="user", content=str(i)), dict(role="assistant", content="reply")]) for i in range(10)]
    pq.write_table(pa.Table.from_pylist(chats), train)
    result = training_source(tmp_path, dict(kind="parquet", path=train))
    split = convert.split(tmp_path, result["file"], method="auto")
    assert split["method"] == "sft" and training_data_audit(**split["files"])["ready"]
    pq.write_table(pa.Table.from_pylist([dict(prompt="validation", response="yes")]), folder / "validation.parquet")
    result = training_source(tmp_path, dict(kind="folder", path=folder))
    assert training_data_audit(**result["files"])["ready"]
    assert len(data.read(result["files"]["train"])) == 10
    pair = folder / "pair.parquet"
    pq.write_table(pa.Table.from_pylist([dict(
        chosen=chats[0]["messages"],
        rejected=[chats[0]["messages"][0], dict(role="assistant", content="no")],
    )]), pair)
    result = training_source(tmp_path, dict(kind="part", path=pair, part="practice"))
    row = data.read(result["files"]["practice"], ("chosen", "rejected"))[0]
    assert (row.question, row.chosen, row.rejected) == ("0", "reply", "no")


def test_used_test_stays_reserved_after_reuse(tmp_path):
    project, name, held_out = _saved(tmp_path)
    project.use_test("run-0001", "released")
    result = training_source(tmp_path, dict(kind="run", run="run-0001"))
    rows = data.read(result["files"]["test"])
    assert project.save_test(rows) == held_out
    project.add("created", "run-0002", method="dpo", set=name, testSet=held_out)
    with pytest.raises(Problem, match="already used"):
        project.use_test("run-0002", "released")


@pytest.mark.parametrize("name", ["split", " Split "])
def test_labeled_holdout_cannot_be_split_into_training(tmp_path, name):
    path = tmp_path / "train.jsonl"
    path.write_text(lines([{name: "test", **_pair("private")}]))
    with pytest.raises(Problem, match="split column"):
        training_source(tmp_path, dict(kind="part", path=path, part="train"))


def test_bad_parquet_is_private(tmp_path):
    pytest.importorskip("pyarrow")
    file = tmp_path / "examples.parquet"
    file.write_bytes(b"secret payload")
    with pytest.raises(Problem) as err:
        training_source(tmp_path, dict(kind="parquet", path=file))
    assert "secret" not in str(err.value)


def test_mismatched_preference_context_is_rejected(tmp_path):
    file = tmp_path / "pairs.jsonl"
    file.write_text(lines([dict(
        chosen=[dict(role="user", content="first"), dict(role="assistant", content="yes")],
        rejected=[dict(role="user", content="second"), dict(role="assistant", content="no")],
    )]))
    with pytest.raises(Problem):
        training_source(tmp_path, dict(kind="part", path=file, part="train"))
