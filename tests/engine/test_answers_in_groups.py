"""Several questions at once: the plan of groups, memory that runs out, interruptions. Stand-ins as in test_older_cards.py; real models are in checks/groups.py."""

import json
import shutil
from collections import Counter

import pytest

from bluefold import platforms
from bluefold.engine import answers, api
from bluefold.engine.cli import main

from .conftest import REVISION, write
from .test_older_cards import HERE, away, back, elsewhere, made  # noqa: F401 - fixtures

requires_training = pytest.mark.skipif(platforms.WINDOWS, reason="Training requires WSL2 on Windows")


def read(folder, name="practice"):
    return [json.loads(x) for x in (folder / f"answers/{name}.jsonl").read_text().splitlines()]


def sizes(rows):
    return Counter(r["meta"]["group"]["size"] for r in rows)


def bare(rows):
    return [{**r, "ms": r["ms"] is not None, "meta": {**r["meta"], "date": None}} for r in rows]


def plan(folder):
    return json.loads((folder / "answers/practice-groups.json").read_text())


@pytest.fixture
def trained(made, elsewhere, place):  # noqa: F811
    def call(size=8, count=30, folder=None, end="", **options):
        write(place / "practice.jsonl", [{"prompt": "practice " + "x" * (n * 7 % 31) + f" {n}{end}", "response": "yes"} for n in range(count)])
        limits = {"answersAtOnce": size, "maxNewTokens": 16}
        run = api.create_run("p", place / "train.jsonl", place / "practice.jsonl", model_dir=place / "models--some--model/snapshots" / REVISION, device="cuda", settings={"maxSteps": 10, **limits, **options})["run"]
        folder = away(place / "p/runs" / run, place)
        assert elsewhere(folder, "train", card="new")[0] == 0
        return folder

    return call


@requires_training
def test_both_sides_follow_one_plan(trained, elsewhere, place):  # noqa: F811
    folder = trained()
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0
    asked = [tuple(map(int, x.split())) for x in (place / "fake/asked").read_text().splitlines()]
    assert asked == [(1, 8)] + [(1, 16)] * 8 + [(8, 16)] * 3 + [(6, 16)]  # warming up, eight alone for the time, then the groups
    first = plan(folder)
    assert elsewhere(folder, "answer", "practice", "--base", card="new")[0] == 0
    assert plan(folder)["groups"] == first["groups"] and len(plan(folder)["ms"]) == 2
    one, two = read(folder), read(folder, "practice-before")
    assert [r["id"] for r in one] == [json.loads(x)["id"] for x in (folder / "questions/practice.jsonl").read_text().splitlines()]
    assert [r["meta"]["group"] for r in one] == [r["meta"]["group"] for r in two] and sizes(one) == {8: 24, 6: 6}
    timed = {r["id"] for r in one if r["ms"] is not None}
    assert timed == {r["id"] for r in two if r["ms"] is not None} == set(first["timed"]) and len(timed) == 8
    long = {r["id"]: r["inputTokens"] for r in one}
    assert {min(long.values()), max(long.values())} <= {long[k] for k in timed} and len({long[k] for k in timed}) >= 7
    assert "answered 8 / 30\nanswered 16 / 30\nanswered 24 / 30\nanswered 30 / 30\n" in (folder / "log.txt").read_text()
    assert "practice " not in json.dumps(first)  # IDs only
    result, row = back(folder, place)
    assert result["answers"]["practice"]["atOnce"] == {"sameWay": True, "trained": {"8": 24, "6": 6}, "before": {"8": 24, "6": 6}, "text": None}
    assert row["answers"]["practice"]["atOnce"]["sameWay"] and result["answers"]["practice"]["matches"] == 30


@requires_training
def test_memory_runs_out_then_interrupted_then_it_goes_on(trained, elsewhere):  # noqa: F811
    """The same answers as from a run that went through with the same plan."""
    folder = trained()
    whole = shutil.copytree(folder, folder.with_name("whole"))
    # Two groups of 8 are finished with enough memory. Then it is interrupted, and there is less.
    assert elsewhere(folder, "answer", "practice", card="new", TELL="1", KILLED="3")[0] != 0
    assert sizes(read(folder)) == {8: 16}
    times = plan(folder)["ms"]
    assert elsewhere(folder, "answer", "practice", card="new", TELL="1", ROOM="4", KILLED="2")[0] != 0
    assert sizes(read(folder)) == {8: 16, 4: 4} and [len(g) for g in plan(folder)["groups"]] == [8, 8, 4, 4, 3, 3]
    # A half-written line, and a group of which one answer is missing.
    file = folder / "answers/practice.jsonl"
    file.write_text("".join(file.read_text().splitlines(True)[:-1]) + '{"id": "half')
    assert elsewhere(folder, "answer", "practice", card="new", TELL="1", ROOM="4")[0] == 0
    rows = read(folder)
    assert len(rows) == 30 and sizes(rows) == {8: 16, 4: 8, 3: 6} and plan(folder)["ms"] == times
    # What a run without an interruption gives with this plan.
    (whole / "answers/practice-groups.json").write_text((folder / "answers/practice-groups.json").read_text())
    assert elsewhere(whole, "answer", "practice", card="new", TELL="1")[0] == 0
    assert bare(read(whole)) == bare(rows)
    assert "out of memory" not in (folder / "log.txt").read_text() and "Going on with 4." in (folder / "log.txt").read_text()


@requires_training
def test_the_second_side_starts_with_the_plan_of_the_first(trained, elsewhere, place):  # noqa: F811
    folder = trained()
    assert elsewhere(folder, "answer", "practice", card="new", ROOM="4")[0] == 0
    assert elsewhere(folder, "answer", "practice", "--base", card="new", ROOM="4")[0] == 0
    assert "8 16" not in (place / "fake/asked").read_text().splitlines()  # it did not run out again
    assert back(folder, place)[0]["answers"]["practice"]["atOnce"]["sameWay"] is True


@requires_training
def test_the_second_side_has_to_split(trained, elsewhere, place, capsys):  # noqa: F811
    folder = trained()
    assert elsewhere(folder, "answer", "practice", card="new", KILLED="3")[0] != 0  # two groups of 8 finished
    assert elsewhere(folder, "answer", "practice", "--base", card="new", ROOM="4")[0] == 0
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0  # the first side goes on with the smaller groups
    assert sizes(read(folder)) == {8: 16, 4: 8, 3: 6} and sizes(read(folder, "practice-before")) == {4: 24, 3: 6}
    assert main(["import", "--project", "p", "--job", str(folder)]) in (None, 0)
    found = api.run("p", "run-0001")["answers"]["practice"]["atOnce"]
    assert found["sameWay"] is False and found["trained"] == {"8": 16, "4": 8, "3": 6} and found["before"] == {"4": 24, "3": 6}
    assert found["text"].startswith("16 of 30 questions were not answered in the same way on both sides. Asked at once with the trained model: 8. Before training: 4.")
    assert found["text"] in capsys.readouterr().out


@requires_training
def test_other_answers_show_it_on_both_sides(trained, elsewhere, place):  # noqa: F811
    from bluefold.engine.project import Project

    folder = trained()
    elsewhere(folder, "answer", "practice", card="new")
    run = back(folder, place)[0]["run"]
    assert api.run("p", run)["answers"]["practice"]["atOnce"]["sameWay"] is None
    elsewhere(folder, "answer", "practice", "--base", card="new")
    file = place / "p/runs" / run / "answers/practice-before.jsonl"
    shutil.copy(folder / "answers/practice-before.jsonl", file)
    answers.keep(Project("p"), run, "practice", file, base=True)
    row = api.run("p", run)["answers"]
    assert row["practice"]["atOnce"] == row["practice-before"]["atOnce"] and row["practice"]["atOnce"]["sameWay"] is True


@requires_training
def test_one_question_alone_that_does_not_fit_fails(trained, elsewhere):  # noqa: F811
    folder = trained()
    assert elsewhere(folder, "answer", "practice", card="new", ROOM="1")[0] == 0  # down to one at a time
    assert sizes(read(folder)) == {1: 30}
    assert elsewhere(folder, "answer", "practice", "--base", card="new", ROOM="0")[0] != 0 and "CUDA out of memory" in (folder / "log.txt").read_text()


@requires_training
def test_very_long_questions_start_in_small_groups(trained, elsewhere):  # noqa: F811
    folder = trained(size=32, maxNewTokens=4000)
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0
    assert sizes(read(folder)) == {4: 28, 2: 2}
    few = trained(size=256, count=3)
    assert elsewhere(few, "answer", "practice", card="new")[0] == 0
    assert sizes(read(few)) == {3: 3} and all(r["ms"] is not None for r in read(few))
    one = trained(count=1)
    assert elsewhere(one, "answer", "practice", card="new")[0] == 0 and sizes(read(one)) == {1: 1}


@requires_training
def test_other_questions_get_a_new_plan(trained, elsewhere):  # noqa: F811
    folder = trained()
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0
    file, before = folder / "questions/practice.jsonl", plan(folder)
    file.write_text("".join(file.read_text().splitlines(True)[:-1]))
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0
    assert plan(folder)["about"] != before["about"] and len(read(folder)) == 29


@requires_training
def test_with_one_at_a_time_it_is_as_before(trained, elsewhere):  # noqa: F811
    """The answer.py of Bluefold 0.1.0 on the same job writes the same file."""
    folder = trained(size=1)
    old = shutil.copytree(folder, folder.with_name("old"))
    for name, target in (("answer.py", "answer.py"), ("engine_trl.py", "engine.py")):
        shutil.copyfile(HERE.parent / "files/job-0.1.0" / name, old / target)
    for f in (folder, old):
        assert elsewhere(f, "answer", "practice", card="new")[0] == 0
        assert sorted(x.name for x in (f / "answers").iterdir()) == ["practice.jsonl"]
    assert bare(read(folder)) == bare(read(old)) and all(r["ms"] is not None and "group" not in r["meta"] for r in read(folder))


@requires_training
def test_a_job_of_0_1_0_answers_and_comes_back(trained, elsewhere, place):  # noqa: F811
    from .test_older_cards import as_010

    folder = trained()
    shutil.rmtree(folder.parent)
    folder = as_010(place / "p/runs/run-0001")
    away_ = away(folder, place)
    assert elsewhere(away_, card="new")[0] == 0 and elsewhere(away_, "answer", "practice", "--base", card="new")[0] == 0
    found = back(away_, place)[0]["answers"]["practice"]
    assert found["matches"] == 30 and found["atOnce"] == {"sameWay": True, "trained": {"1": 30}, "before": {"1": 30}, "text": None}


@pytest.mark.parametrize("tool, program", [("axolotl", "axolotl"), ("trl", "trl"), ("mlx-lm", "mlx_lm.lora")])
@requires_training
def test_a_tool_finds_the_other_programs_of_its_environment(elsewhere, place, tool, program):  # noqa: F811
    """On a real card Axolotl stopped at once: it starts `accelerate` by its name."""
    if tool == "mlx-lm":
        (place / "models--some--model/snapshots" / REVISION / "chat_template.jinja").write_text("{{ messages }}")
    run = api.create_run("p", place / "train.jsonl", place / "practice.jsonl", tool=tool, model_dir=place / "models--some--model/snapshots" / REVISION,
                         device="cuda" if tool == "trl" else None, settings={"maxSteps": 10})["run"]
    folder = away(place / "p/runs" / run, place)
    programs = place / "fake/bin"
    (programs / program).write_text("#!/usr/bin/env python3\nimport os\nos.execvpe('accelerate', ['accelerate', 'launch'], os.environ)\n")
    (programs / "accelerate").write_text('#!/bin/sh\necho "$@" > "$RECORD/launched"\n')
    for name in (program, "accelerate"):
        (programs / name).chmod(0o755)
    if tool == "mlx-lm":
        (folder / "engine.py").write_text("")  # its own steps before and after need a real model
    elsewhere(folder, "train", card="new")
    assert (place / "fake/launched").read_text() == "launch\n", (folder / "log.txt").read_text()


@requires_training
def test_the_setting(place):
    rows = {t: next(r for r in api.settings(t, "sft") if r["name"] == "answersAtOnce") for t in ("trl", "mlx-lm")}
    assert [(r["default"], r["min"], r["max"]) for r in rows.values()] == [(32, 1, 256), (1, 1, 1)]
    files = [place / f"{p}.jsonl" for p in ("train", "practice")]
    model = place / "models--some--model/snapshots" / REVISION
    for tool, given, used, notes in (("trl", None, 32, 0), ("trl", 5, 5, 0), ("mlx-lm", None, 1, 0), ("mlx-lm", 32, 1, 1)):
        if tool == "mlx-lm":
            (model / "chat_template.jinja").write_text("{{ messages }}")
        new = api.create_run("p", *files, tool=tool, model_dir=model, settings={"answersAtOnce": given})
        job = json.loads((place / "p/runs" / new["run"] / "job.json").read_text())
        assert job["limits"]["answersAtOnce"] == api.run("p", new["run"])["settings"]["answersAtOnce"] == used and len([n for n in new["notes"] if "one question" in n]) == notes


def test_progress_is_read_with_and_without_commas():
    from bluefold.engine import judge

    assert judge.ANSWERED.fullmatch("answered 64 / 1,000") and judge.ANSWERED.fullmatch("answered 64 / 1000") and judge.ANSWERED.fullmatch("Measuring the time of one answer.")


def test_a_file_from_elsewhere_says_nothing_about_groups(place):
    write(place / "a.jsonl", [{"id": "x", "response": "yes"}])
    assert answers.groups(place / "a.jsonl") is None and answers.groups(place / "none.jsonl") is None


@pytest.mark.parametrize("size", [1, 8])
@requires_training
def test_texts_with_line_separators(trained, elsewhere, size):  # noqa: F811
    """JSON allows U+2028, U+2029 and U+0085 unescaped inside a text. The job's own script must read them in questions, rows and saved answers."""
    marks = "\u2028 \u2029 \u0085"
    folder = trained(size, end=f" {marks}")
    assert all(marks in (folder / f).read_text(encoding="utf-8") for f in ("questions/practice.jsonl", "data/validation.jsonl"))
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0
    # The last answer is missing. The others stay, whatever characters the model wrote, except those asked together with it.
    file = folder / "answers/practice.jsonl"
    *kept, last = map(json.loads, file.read_text(encoding="utf-8").rstrip("\n").split("\n"))
    file.write_text("".join(json.dumps({**r, "response": f"kept {marks}"}, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    assert elsewhere(folder, "answer", "practice", card="new")[0] == 0
    found = Counter(json.loads(x)["response"] for x in file.read_text(encoding="utf-8").rstrip("\n").split("\n"))
    again = last["meta"]["group"]["size"] if size > 1 else 1
    assert found == {f"kept {marks}": 30 - again, "yes": again}
