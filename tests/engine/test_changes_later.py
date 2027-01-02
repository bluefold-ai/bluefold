"""What the app needs next: test questions that come later, a tag, a changing time limit, and downloads that give up."""

import json
import subprocess
import sys
import time

import pytest

from bluefold.engine import Problem, api, files, judge, models
from bluefold.engine.project import Project

REVISION = "a" * 40


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def until(test, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := test():
            return value
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


def parts(place):
    return [place / f"{p}.jsonl" for p in ("train", "practice", "test")]


def make(place, test=True, **options):
    train, practice, last = parts(place)
    options = {"model_dir": place / "models--some--model/snapshots" / REVISION, "settings": {"maxSteps": 10}} | options
    return api.create_run("p", train, practice, last if test else None, **options)


def finish(run):
    api.start("p", run)
    row = until(lambda: (r := api.run("p", run))["state"] in ("finished", "failed", "stopped") and r)
    return row


def done(task):
    end = api.task(task["id"], 20)
    assert end["state"] == "done", end
    return end["result"]


def test_test_questions_come_later(place):
    made = make(place, test=False)
    run = made["run"]
    assert made["rows"] == {"train": 40, "practice": 30, "test": 0} and made["testQuestionsUsed"] is False
    assert finish(run)["state"] == "finished"
    done(api.answer("p", run))
    with pytest.raises(Problem, match="no test questions yet") as e:
        api.release("p", run)
    assert e.value.code == "not_ready"
    write(place / "t.jsonl", [dict(prompt="other", response="yes", split="train")])
    with pytest.raises(Problem, match="split column"):
        api.set_test("p", run, place / "t.jsonl")
    for part, text in (("train", "training rows"), ("practice", "practice rows")):
        rows = [{"prompt": f"new {i}", "response": "yes"} for i in range(5)] + [{"id": "stolen", "prompt": f"  {part.upper()} question 3", "response": "yes"}]
        write(place / "mixed.jsonl", rows)
        with pytest.raises(Problem, match=f"1 of the 6 test questions is in this run's {text}: stolen"):
            api.set_test("p", run, place / "mixed.jsonl")
    write(place / "other.jsonl", [{"prompt": f"other {i}", "response": "yes", "source": "x"} for i in range(31)])
    assert api.set_test("p", run, place / "other.jsonl") == {"run": run, "rows": 31, "ignored": ["source"]}
    api.set_test("p", run, place / "test.jsonl")  # others instead
    assert api.run("p", run)["rows"]["test"] == 30
    # Both are kept back, the first ones as well: they may still be used.
    for question in ("other 3", "test question 3"):
        with pytest.raises(Problem) as e:
            api.ask(question, project="p", run=run)
        assert e.value.code == "test_questions"

    # One release is enough for both sides.
    for base in (False, True):
        with pytest.raises(Problem, match="not been released"):
            api.answer("p", run, "test", base)
    assert api.release("p", run)["questions"] == 30
    assert done(api.answer("p", run, "test"))["matches"] == 30
    assert done(api.answer("p", run, "test", base=True))["matches"] == 0
    assert {"ms", "inputTokens"} <= set(api.answers("p", run, "test", base=True)[0])
    with pytest.raises(Problem, match="already released"):
        api.set_test("p", run, place / "other.jsonl")

    # Same training and practice rows: same data, with or without test questions.
    second = make(place)
    assert second["testQuestionsUsed"] and len({r["set"] for r in api.runs("p")}) == 1
    third = make(place, test=False)["run"]
    with pytest.raises(Problem, match="30 of the 30 test questions are already used in this project: .* and more") as e:
        api.set_test("p", third, place / "test.jsonl")
    assert e.value.code == "test_questions"


def test_test_questions_with_a_system_message_are_refused_when_the_run_has_one(place):
    run = make(place, test=False, system="Be brief")["run"]
    write(place / "t.jsonl", [{"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}])
    with pytest.raises(Problem, match="system"):
        api.set_test("p", run, place / "t.jsonl")


def old(place):
    """The project as version 0.2 wrote it: one folder with all three files, named after all three."""
    p = Project("p")
    events = p.events()
    for e in events:
        if e["event"] == "created":
            folder = p.root / "data" / e["set"]
            target = p.root / "data/0123456789ab"
            if not target.exists():
                target.mkdir()
                for part in ("train", "practice"):
                    (target / f"{part}.jsonl").write_bytes((folder / f"{part}.jsonl").read_bytes())
                (target / "test.jsonl").write_bytes((p.root / f"data/tests/{e['testSet']}.jsonl").read_bytes())
            e["set"] = "0123456789ab"
            for k in ("testSet", "notes"):
                e.pop(k)
    for folder in (p.root / "data").iterdir():
        if folder.name != "0123456789ab":
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
    write(p.history, events)


def test_a_project_of_version_0_2_goes_on(place):
    run = make(place)["run"]
    finish(run)
    old(place)
    done(api.answer("p", run))
    with pytest.raises(Problem, match="kept back"):
        api.ask("test question 3", project="p", run=run)
    same = make(place, test=False)["run"]
    rows = {r["run"]: r for r in api.runs("p")}
    assert rows[run]["set"] == rows[same]["set"] and rows[run]["rows"]["test"] == 30
    write(place / "answers.jsonl", [{"id": r["id"], "response": "yes"} for r in api.answers("p", run)])
    api.import_run("p", answers=place / "answers.jsonl", data_set="0123456789ab")
    api.import_run("p", answers=place / "answers.jsonl", data_set=rows[run]["set"])
    tests = files.read_lines(place / "p/data/0123456789ab/test.jsonl")
    write(place / "test-answers.jsonl", [{"id": r["id"], "response": "yes"} for r in tests])
    assert api.release("p", run)["questions"] == 30
    assert done(api.answer("p", run, "test"))["matches"] == 30
    with pytest.raises(Problem, match="already used"):
        api.import_run("p", answers=place / "test-answers.jsonl", part="test")


def test_an_import_does_not_get_in_the_way(place):
    """A run made elsewhere on data without test questions, and one on data that has them."""
    run = make(place, test=False)["run"]
    finish(run)
    done(api.answer("p", run))
    write(place / "answers.jsonl", [{"id": r["id"], "response": "yes"} for r in api.answers("p", run)])
    outside = api.import_run("p", answers=place / "answers.jsonl")["run"]
    write(place / "one.jsonl", [{"id": "a", "response": "yes"}])
    with pytest.raises(Problem, match="no test questions yet"):
        api.import_run("p", answers=place / "one.jsonl", part="test")
    api.cancel(api.ask("something else", project="p", run=run)["id"])  # looks at every test question first
    api.close_model()
    api.set_test("p", outside, place / "test.jsonl")
    ids = [r.id for r in Project("p").test(outside)]
    write(place / "test-answers.jsonl", [{"id": i, "response": "yes"} for i in ids])
    assert api.import_answers("p", outside, place / "test-answers.jsonl", "test")["matches"] == 30
    assert api.run("p", outside)["testQuestions"] == "answered before release"


TAGGED = "import json, sys; from bluefold.engine import api; a = json.loads(sys.argv[1]); print(json.dumps(api.create_run('p', *a[:3], model_dir=a[3], tag='app-1')))"


def test_one_tag_is_one_run(place):
    asked = json.dumps([str(f) for f in (*parts(place), place / "models--some--model/snapshots" / REVISION)])
    both = [subprocess.Popen([sys.executable, "-c", TAGGED, asked], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    made = [json.loads(p.communicate()[0]) for p in both]
    assert {m["run"] for m in made} == {"run-0001"} and sorted(m["created"] for m in made) == [False, False, False, True]
    assert len({json.dumps({**m, "created": 0}, sort_keys=True) for m in made}) == 1
    (place / "train.jsonl").unlink()  # after a crash the files may be gone
    again = make(place, tag="app-1")
    assert again["run"] == "run-0001" and not again["created"] and api.run("p", "run-0001")["tag"] == "app-1"
    with pytest.raises(Problem, match="File not found"):
        make(place, tag="app-2")
    with pytest.raises(Problem, match="tag"):
        make(place, tag=" ")
    assert len(api.runs("p")) == 1


def test_a_crash_while_a_run_is_made_leaves_the_next_one_alone(place):
    (place / "p/runs/run-0001/data").mkdir(parents=True)
    assert make(place, tag="x")["run"] == "run-0002"


def test_time_warning():
    assert judge.too_long(2400, 60, 15) == ["About 40 minutes left, but the limit is 15."]
    assert judge.too_long(600, 600, 15) == ["About 10 minutes left, but the time limit is reached in 5 minutes."]
    assert judge.too_long(300, 5, 1) == ["About 5 minutes left, but the limit is 1."]
    assert judge.too_long(70, 5, 1) == ["About 1 minute left, but the limit is 1 minute."]
    assert judge.too_long(50, 5, 0.5) == ["About 50 seconds left, but the limit is 30 seconds."]
    assert judge.too_long(200, 5, 0.5) == ["About 3 minutes left, but the limit is 30 seconds."]
    assert judge.too_long(200, 5, None) == judge.too_long(None, 5, 1) == judge.too_long(800, 100, 15) == []


def test_the_limit_changes_while_it_trains(place):
    run = make(place, settings={"maxSteps": 400, "timeLimitMinutes": 0.1})["run"]  # about nine seconds, limit six
    began = time.monotonic()
    api.start("p", run)
    row = until(lambda: (r := api.run("p", run))["warnings"] and r)
    assert "but the" in row["warnings"][0] and row["state"] == "running" and time.monotonic() - began < 5
    assert api.set_time_limit("p", run, 5)["settings"]["timeLimitMinutes"] == 5
    until(lambda: not api.run("p", run)["warnings"], 3)
    api.set_time_limit("p", run, 0.05)
    row = until(lambda: (r := api.run("p", run))["state"] == "stopped" and r)
    assert row["endedBy"] == "time_limit" and row["reason"] == "The time limit of 0.05 minutes was reached"
    with pytest.raises(Problem, match="already ended"):
        api.set_time_limit("p", run, 10)
    with pytest.raises(Problem, match="timeLimitMinutes"):
        api.set_time_limit("p", run, -1)
    run = make(place, settings={"maxSteps": 10, "timeLimitMinutes": 0.01})["run"]
    assert api.set_time_limit("p", run, None)["settings"]["timeLimitMinutes"] is None
    assert finish(run)["state"] == "finished"


# Downloads


def test_a_misspelled_name(shop, monkeypatch, place):
    shop()
    with pytest.raises(Problem, match="no public model called some/modle, and a private one needs a login") as e:
        api.model_info("some/modle")
    assert e.value.code == "not_found"
    with pytest.raises(Problem, match="no such revision"):
        api.model_info("some/model", "nope")
    monkeypatch.setenv("HF_TOKEN", "good")
    with pytest.raises(Problem, match="your login does not open one"):
        api.model_info("some/modle")


class Told:
    def __init__(self):
        self.reasons = []

    def tell(self, reason=None, **values):
        self.reasons.append(reason)

    def check(self):
        pass


@pytest.mark.parametrize(("options", "tries"), [(dict(cut=700_000, ranges=False), 6), (dict(cut=1), 0)])
def test_a_download_gives_up(shop, place, monkeypatch, options, tries):
    server = shop(**options)
    clock = [0.0]
    monkeypatch.setattr(models.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(models.time, "monotonic", lambda: clock[0])
    about = models.info("some/model")
    f = next(x for x in about["files"] if x["name"] == "model.safetensors") if tries else dict(name="config.json", size=32, hash="0" * 64, kind="sha256")
    url = f"{server.url}/some/model/resolve/{about['revision']}/{f['name']}"
    if tries:
        with pytest.raises(Problem, match="connection was lost") as e:
            models.get(Told(), url, place / "x.part", f, 0, None)
        assert e.value.code == "no_internet"
        assert len(server.log) == tries and clock[0] == pytest.approx(1 + 2 + 4 + 8 + 15, abs=1)
    else:  # one byte more each time is progress, so it does not give up
        with pytest.raises(Problem, match="not the file"):
            models.get(Told(), url, place / "x.part", f, 0, None)
        assert len(server.log) == 32


@pytest.mark.parametrize("silent", ["at once", 1_000_000])
def test_cancel_does_not_wait_for_a_silent_server(shop, place, silent):
    server = shop(silent=silent)
    id = api.download("some/model")["id"]
    until(lambda: server.log and (silent == "at once" or any(p.stat().st_size >= 900_000 for p in (place / "home/models").rglob("*.part"))))
    began = time.monotonic()
    assert api.cancel(id)["state"] == "cancelled" and time.monotonic() - began < 2


def test_a_server_that_always_cuts_off_ends_the_task(shop):
    """The whole way through the worker, with the real pauses."""
    server = shop(cut=700_000, ranges=False)
    end = api.task(api.download("some/model")["id"], 60)
    assert end["state"] == "failed" and end["code"] == "no_internet" and len([1 for n, _ in server.log if n == "model.safetensors"]) == 6
