import importlib.util
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bluefold.engine import cli, job, judge

from .conftest import write


def ended(ft, run):
    return ft("watch", run)["status"]


def test_single_step_run_reports_completion_and_premature_exit():
    assert judge.ended([dict(step=1, loss=1.0)], 0, 1, True, []) == ("finished", "done", "1 step done")
    assert judge.ended([], 0, 1, True, []) == ("failed", "tool_failed", "The tool ended before completing the first step.")


def until(ft, run, test):
    for _ in range(200):
        status = ft("watch", run, "--once")["status"]
        if test(status):
            return status
        time.sleep(0.05)
    raise AssertionError(status)


def test_from_files_to_test_answers(ft, new, place):
    made = new()
    run, folder = made["run"], place / "runs" / made["run"]
    text = "".join(f.read_text() for f in folder.rglob("*") if f.is_file())
    assert "test question" not in text and "yes" not in (folder / "questions/practice.jsonl").read_text()
    assert "not finished" in ft("release", run, fails=True)

    ft("run", run)
    status = ended(ft, run)
    assert status["state"] == "finished" and status["practiceLoss"] == "down" and status["step"] == 10
    assert "already started" in ft("run", run, fails=True)

    assert "answers first" in ft("release", run, fails=True)
    assert ft("answer", run, "--base")["matches"] == 0
    assert ft("answer", run) == {"run": run, "part": "practice", "file": str(folder / "answers/practice.jsonl"), "rows": 30, "matches": 30, "note": None, "atOnce": None}
    assert "not been released" in ft("answer", run, "--test", fails=True)
    assert ft("release", run)["questions"] == 30
    assert ft("answer", run, "--test")["matches"] == 30
    assert "already used" in ft("release", run, fails=True)

    # The same questions in another file, for another run, are still used.
    write(place / "test.jsonl", [{"prompt": "TEST question  1", "response": "yes"}, {"prompt": "new", "response": "yes"}])
    other = new()
    assert other["testQuestionsUsed"]
    ft("run", other["run"])
    ft("answer", other["run"])
    assert f"already used by {run}" in ft("release", other["run"], fails=True)


@pytest.mark.parametrize("rate, state, reason, loss", [
    (0, "finished", "10 steps done", "not_down"),
    (1e30, "failed", "not a number at step 3", "unknown"),
    (7, "failed", "RuntimeError: out of memory (made up)", "unknown"),
])
def test_how_a_run_ends(ft, new, rate, state, reason, loss):
    run = new("--learning-rate", rate)["run"]
    ft("run", run)
    status = ended(ft, run)
    assert status["state"] == state and reason in status["reason"] and status["practiceLoss"] == loss, status


def test_kill_leaves_a_failed_run_even_without_its_folder(ft, new, place):
    run = new("--max-steps", 2000)["run"]
    ft("run", run, "--detach")
    os.kill(until(ft, run, lambda s: "trainingPid" in s)["trainingPid"], signal.SIGKILL)
    assert "killed" in ended(ft, run)["reason"]
    shutil.rmtree(place / "runs" / run)
    row = ft("runs")[0]
    assert row["state"] == "failed" and "killed" in row["reason"] and "missing" in row["note"] and "testQuestions" not in row
    assert new()["run"] == "run-0002"


def test_paused_is_stalled_then_running_then_stopped(ft, new):
    run = new("--max-steps", 2000, "--stall-seconds", 1, "--stall-factor", 1)["run"]
    ft("run", run, "--detach")
    pid = until(ft, run, lambda s: "trainingPid" in s and s["step"] > 2)["trainingPid"]
    os.kill(pid, signal.SIGSTOP)
    until(ft, run, lambda s: s["state"] == "stalled")
    os.kill(pid, signal.SIGCONT)
    until(ft, run, lambda s: s["state"] == "running")
    assert ft("stop", run)["status"]["state"] == "stopped"
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_one_run_at_a_time(ft, new):
    first, second, third = (new("--max-steps", 2000)["run"] for _ in range(3))
    ft("run", first, "--detach")
    until(ft, first, lambda s: s["step"] > 0)
    ft("run", second, "--detach")
    ft("run", third, "--detach")
    assert "another run" in until(ft, second, lambda s: s["reason"] != "Starting")["reason"]
    assert ft("stop", third)["status"]["reason"] == "Stopped by you before it started"
    ft("stop", first)
    until(ft, second, lambda s: s["state"] == "running")
    ft("stop", second)
    assert [r["state"] for r in ft("runs")] == ["stopped"] * 3


def test_a_lost_watcher_is_replaced_and_a_lost_run_is_failed(ft, new, place):
    from bluefold.engine.run import processes, watched

    run = new("--max-steps", 2000)["run"]
    ft("run", run, "--detach")
    status = until(ft, run, lambda s: s["step"] > 2 and "trainingPid" in s)
    os.kill(status["watcher"], signal.SIGKILL)
    later = until(ft, run, lambda s: s["step"] > status["step"] + 5)
    assert later["watcher"] != status["watcher"] and later["group"] == status["group"]
    found = ft("watch", run, "--once")["metrics"]
    assert [r["step"] for r in found[:3]] == [0, 1, 2]

    other = new()["run"]
    ft("run", other, "--detach")  # must still wait: training holds the lock itself
    assert until(ft, other, lambda s: s["reason"] != "Starting")["state"] == "waiting"
    ft("stop", other)

    os.kill(later["watcher"], signal.SIGKILL)
    os.killpg(later["group"], signal.SIGKILL)
    # Wait for the watcher lock and process group to disappear. Only "runs" should settle this job.
    deadline = time.monotonic() + 10
    while watched(place / "runs" / run) or processes(later["group"]):
        if time.monotonic() >= deadline:
            pytest.fail("The watcher or training group did not stop within 10 seconds")
        time.sleep(0.05)
    row = ft("runs")[0]
    assert row["run"] == run and row["state"] == "failed" and "disappeared" in row["reason"], row


def test_a_reused_process_number_is_not_ours(place):
    from bluefold.engine.run import orphan, processes

    group = os.getpgrp()
    leader = [p for p in processes(group) if p[0] == group]
    if not leader:
        pytest.skip("this process group has no leader")
    assert orphan({"group": group, "groupStarted": leader[0][1]}) == group
    assert orphan({"group": group, "groupStarted": "Mon Jan 1 00:00:00 2001"}) is None


def test_job_from_another_computer(ft, new, place):
    run = new()["run"]
    away = place / "away"
    shutil.copytree(place / "runs" / run, away)
    assert "not run yet" in ft("import", "--job", away, fails=True)
    ft("run", run)
    ft("answer", run)
    done = place / "done"
    shutil.copytree(place / "runs" / run, done)

    for name in ("data/train.jsonl", "config.yaml", "questions/practice.jsonl", "job.json", "answer.py"):
        old = (done / name).read_text()
        (done / name).write_text(old + "\n")
        assert name in ft("import", "--job", done, fails=True)
        (done / name).write_text(old)
    (done / "data/more.jsonl").write_text("{}")
    assert "data/more.jsonl" in ft("import", "--job", done, fails=True)
    (done / "data/more.jsonl").unlink()
    (done / "out/link").symlink_to("/etc/hosts")
    assert "is a link" in ft("import", "--job", done, fails=True)
    (done / "out/link").unlink()

    back = ft("import", "--job", done)
    clock = json.loads((done / "out/exit.json").read_text())
    kept = ft("watch", back["run"], "--once")["status"]
    assert [datetime.fromisoformat(kept[k]).timestamp() for k in ("startedAt", "endedAt")] == [clock["started"], clock["ended"]]
    assert back["run"] == "run-0002" and back["state"] == "finished" and back["answers"]["practice"]["matches"] == 30
    lines = lambda r: (place / "runs" / r / "metrics.jsonl").read_text()  # noqa: E731
    assert [json.loads(x)["step"] for x in lines(run).splitlines()] == [json.loads(x)["step"] for x in lines("run-0002").splitlines()]
    # Test answers from the other computer are only right for the run the questions went to.
    ft("release", "run-0002")
    write(place / "back.jsonl", [{"id": json.loads(q)["id"], "response": "yes"} for q in (place / "runs/run-0002/questions/test.jsonl").read_text().splitlines()])
    assert "already used" in ft("import", "--to", run, "--answers", place / "back.jsonl", "--part", "test", fails=True)
    assert ft("import", "--to", "run-0002", "--answers", place / "back.jsonl", "--part", "test")["matches"] == 30


def test_a_job_that_stopped_elsewhere_is_failed(ft, new, place):
    run = new()["run"]
    away = place / "away"
    shutil.copytree(place / "runs" / run, away)
    (away / "out").mkdir()
    (away / "out/started").write_text("1700000000")
    back = ft("import", "--job", away)
    assert back["run"] == run and back["state"] == "failed" and "disappeared" in back["reason"]
    assert ft("watch", run, "--once")["status"]["endedAt"] is None


def test_run_made_elsewhere(ft, new, place):
    log = place / "trainer_log.jsonl"
    write(log, [{"current_steps": s, "total_steps": 4, "loss": 4 - s, "elapsed_time": "0:00:01"} for s in range(1, 5)])
    assert "at least one" in ft("import", fails=True)
    got = ft("import", "--metrics", log)
    assert got["state"] == "finished" and got["origin"] == "made elsewhere, settings not checked" and got["practiceLoss"] == "unknown"
    assert len(ft("watch", got["run"], "--once")["metrics"]) == 4
    (place / "adapter").mkdir()
    assert "adapter_model" in ft("import", "--adapter", place / "adapter", fails=True)
    (place / "adapter/adapter_config.json").write_text('{"base_model_name_or_path": "a/b"}')
    (place / "adapter/adapter_model.safetensors").write_text("x")
    got = ft("import", "--adapter", place / "adapter")
    assert got["state"] == "unknown" and got["adapter"]

    write(place / "answers.jsonl", [{"id": "x", "response": "y"}])
    assert "no questions yet" in ft("import", "--answers", place / "answers.jsonl", fails=True)
    run = new()["run"]
    assert "missing" in ft("import", "--answers", place / "answers.jsonl", fails=True)
    ids = [json.loads(q)["id"] for q in (place / "runs" / run / "questions/practice.jsonl").read_text().splitlines()]
    write(place / "answers.jsonl", [{"id": i, "response": "yes"} for i in ids])
    assert ft("import", "--answers", place / "answers.jsonl")["answers"]["matches"] == 30
    outside = ft("runs")[-1]["run"]
    assert ft("release", outside)["questions"] == 30
    assert "already used" in ft("release", outside, fails=True)
    assert "cannot be started here" in ft("run", got["run"], fails=True)
    assert all(r["origin"] == "made elsewhere, settings not checked" for r in ft("runs") if r["run"] != run)


def test_a_model_without_weights_is_refused(new, place):
    next(place.glob("models--*/snapshots/*/model.safetensors")).unlink()
    assert "safetensors" in new(fails=True)


def test_too_few_practice_answers(ft, new, place):
    write(place / "practice.jsonl", [{"prompt": f"p{i}", "response": "yes"} for i in range(29)])
    run = new()["run"]
    ft("run", run)
    result = ft("answer", run)
    assert "too few" in result["note"] and result["matches"] is None


def test_changed_job_does_not_start(ft, new, place):
    run = new()["run"]
    with (place / "runs" / run / "config.yaml").open("a") as f:
        f.write("max_steps: 1\n")
    assert "config.yaml" in ft("run", run, fails=True)


def test_axolotl_without_axolotl_is_not_checked(ft, new):
    made = new("--tool", "axolotl")
    assert made["configCheck"] == "not checked"
    assert "only exported" in ft("run", made["run"], fails=True)


def test_system_prompt_is_the_same_everywhere_and_never_doubled(new, place):
    folder = place / "runs" / new("--system", "Be brief.")["run"]
    first = json.loads((folder / "data/train.jsonl").read_text().splitlines()[0])
    assert first["prompt"][0] == {"role": "system", "content": "Be brief."}
    assert json.loads((folder / "job.json").read_text())["systemPrompt"] == "Be brief."
    write(place / "train.jsonl", [{"messages": [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}], "response": "c"}])
    assert "already have a system message" in new("--system", "Be brief.", fails=True)


def test_a_note_with_line_separators_keeps_its_run(ft, new):
    note = "one \u2028 two \u2029 three \u0085 four"
    made = new("--note", note)
    assert [(r["run"], r["userNote"]) for r in ft("runs")] == [(made["run"], note)]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_questions_with_line_separators(place, encoding):
    question = dict(id="a", prompt="one \u2028 two")
    (place / "ask.jsonl").write_text(json.dumps(question, ensure_ascii=False) + "\n", encoding=encoding)
    assert cli.asked(SimpleNamespace(file=place / "ask.jsonl")) == [question]


@pytest.mark.parametrize("command", ["ask", "tokens"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_question_file_reports_physical_line(ft, place, command, encoding, ending):
    path = place / "questions.jsonl"
    first = json.dumps(dict(id="a", prompt="one \u2028 two \u2029 three \u0085 four"), ensure_ascii=False)
    path.write_bytes((first + "\r\n \t\r\n" + '{"id":"b","prompt":Oops}' + ending).encode(encoding))
    error = ft(command, "--file", path, fails=True)
    assert "questions.jsonl" in error
    assert "line 3 column 20" in error
    assert "line 1" not in error


def test_practice_loss_reads_texts_with_line_separators(place, monkeypatch):
    """The Apple script, with a stand-in for MLX."""
    spec = importlib.util.spec_from_file_location("engine_mlx", Path(job.__file__).parent / "templates/engine_mlx.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    nn, engine = MagicMock(), MagicMock()
    losses = nn.losses.cross_entropy.return_value.__getitem__.return_value
    losses.sum.return_value.item.return_value, losses.item.return_value = 1.0, 0.0
    engine.tok.apply_chat_template.side_effect = lambda messages, **_: [0] * len(messages)
    for name, module in (("mlx", SimpleNamespace(core=MagicMock(), nn=nn)), ("mlx.core", MagicMock()), ("mlx.nn", nn)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(script, "METRICS", place / "metrics.jsonl")
    (place / "data").mkdir()
    row = dict(messages=[dict(role="user", content="one \u2028 two"), dict(role="assistant", content="yes \u0085")])
    (place / "data/validation.jsonl").write_text((json.dumps(row, ensure_ascii=False) + "\n") * 3, encoding="utf-8")
    assert script.measure(engine, 0)["rows"] == 3
