"""End-to-end planning, paired verification and a detached loop on a simulated Linux GPU."""

import json

import pytest

from bluefold import api, training_loop
from bluefold.engine import Problem, tasks
from bluefold.engine.project import Project

from .test_computers import box  # noqa: F401
from .test_improve import done
from .test_training_comparison import ONE, finish
from .test_training_loop_transport import linux_box  # noqa: F401

ACTION = dict(choice=1, observation="The reference missed a case.", hypothesis="This change may help.",
              check="Compare paired answers.", stop="Reject regressions.")


@pytest.fixture
def original(place, new):
    new("--system", "PRIVATE SYSTEM", "--device", "cpu")
    p = Project(place)
    finish(p, ONE, matches=range(27))
    return p


def request(**extra):
    options = dict(project=".", run=ONE, runs=3, minutes=5, setting="maxSteps", values=[9, 8])
    options.update(extra)
    return options


def run_loop(**options):
    preview = api.training_loop_preview(**options)
    return done(api.start_training_loop(**options, stamp=preview["stamp"], approved=True))


def test_remote_reference_then_full_marks_stop_early(original, linux_box, planner):  # noqa: F811
    api.add_computer("box", "me@box")
    opts = request(on="box", agent="planner")
    before = (linux_box / "commands.txt").read_text()
    plan = api.training_loop_preview(**opts)
    assert plan["needsReference"] and [point["after"] for point in plan["candidates"]] == [9, 8]
    assert (linux_box / "commands.txt").read_text() == before and not planner.prompts()
    assert plan["target"]["index"] == "1"
    planner.plan(ACTION)
    completed = run_loop(**opts)
    session, = api.improvements(".")
    assert completed["state"] == "done", (completed, session)
    assert session["loop"]["baseline"] == "run-0002", session
    row, = session["rounds"]
    assert row["changed"] == dict(maxSteps=9)
    assert "-max_steps: 10" in row["patch"] and "+max_steps: 9" in row["patch"]
    assert "PRIVATE" not in row["patch"]
    result = row["result"]
    assert result["status"] == "candidate" and result["before"] == 29 and result["after"] == 30
    assert result["paired"] == 30 and not result["regressed"] and result["fixed"] == 1
    assert len(original.runs()) == 3 and not original.used()
    # One more right answer can be luck, so the run is named and never called the best.
    assert session["best"] is None and session["loop"]["candidate"] == "run-0003"
    assert "run-0003 gets every practice answer right" in session["outcome"]
    assert "run-0003 is the strongest candidate. 1 more" in session["outcome"] and "50.0%" in session["outcome"]
    assert session["outcome"].endswith("Compare it with run-0002 on fresh questions before adopting it.")
    for run in ("run-0002", "run-0003"):
        assert api.run(".", run)["computer"] == "box" and api.run(".", run)["device"] == "cuda"
    prompt, = planner.prompts()
    assert 'PRIVATE' not in prompt and 'question 1' not in prompt and 'me@box' not in prompt and ONE not in prompt
    assert api.sent_to_agent(".", session["id"], 1)["sent"] in prompt
    for file in (linux_box / "home").rglob("*.jsonl"):
        assert "test question" not in file.read_text() and file.name != "test.jsonl"
    repeated = api.training_loop_preview(**request(run="run-0002", on="box"))
    assert not repeated["needsReference"]
    assert [x["after"] for x in repeated["candidates"]] == [8]


def test_remote_two_trials_and_budget(original, linux_box, planner):  # noqa: F811
    api.add_computer("box", "me@box")
    planner.plan(ACTION, ACTION)
    task = run_loop(**request(agent="planner", on="box", runs=2, setting="batch", values=[1, 2, 8]))
    assert task["state"] == "done", task
    session, = api.improvements(".")
    assert session["best"] is None and "trial limit" in session["outcome"]
    assert [r["result"]["status"] for r in session["rounds"]] == ["unchanged", "unchanged"]
    assert [r["changed"] for r in session["rounds"]] == [{"batch": 1}, {"batch": 2}]
    assert len(original.runs()) == 4 and not original.used()
    first, second = planner.prompts()
    assert '"unchanged"' in second and '"unchanged"' not in first
    assert ACTION["hypothesis"] not in second and "test question" not in second


def test_previews_never_execute_and_changes_require_review(original, planner):
    opts = request(agent="planner")
    stamp = api.training_loop_preview(**opts)["stamp"]
    for bad in (1, None, False, "yes"):
        with pytest.raises(Problem, match="approve"):
            api.start_training_loop(**opts, stamp=stamp, approved=bad)
    for fields in (dict(runs=2), dict(minutes=10), dict(agent="fixed"), dict(values=[99]), dict(goal="memory")):
        with pytest.raises(Problem, match="changed"):
            api.start_training_loop(**{**opts, **fields}, stamp=stamp, approved=True)
    (original.folder(ONE) / "metrics.jsonl").write_text('{"step":1,"loss":2}\n')
    with pytest.raises(Problem, match="changed"):
        api.start_training_loop(**opts, stamp=stamp, approved=True)
    assert len(original.runs()) == 1 and not planner.prompts()


@pytest.mark.parametrize("bad", [dict(runs=0), dict(minutes=0), dict(runs=9), dict(minutes=1441),
                                dict(values=[True]), dict(setting="auto"), dict(values=[1.2]), dict(values=[]),
                                dict(setting="command"), dict(goal="other"), dict(agent="fixed", model="bad")])
def test_invalid_options_do_not_start(original, bad):
    with pytest.raises(Problem):
        api.training_loop_preview(**request(**bad))
    assert len(original.runs()) == 1


def test_agent_can_stop_but_cannot_inject_code(original, planner):
    planner.plan(dict(ACTION, choice=0), dict(ACTION, command="echo bad"))
    first = run_loop(**request(agent="planner"))
    assert first["state"] == "done" and first["result"]["best"] is None, first
    second = run_loop(**request(agent="planner"))
    assert second["state"] == "failed" and second["code"] == "agent_reply", second
    assert len(original.runs()) == 1
    assert len(planner.prompts()) == 2
    again = done(api.carry_on(".", second["id"]))
    assert again["state"] == "failed" and "interrupted" in again["reason"]
    assert len(planner.prompts()) == 2


def test_changed_plan_cannot_be_resumed(original, monkeypatch):
    monkeypatch.setattr(tasks, "begin", lambda *a, **kw: kw)
    task = api.start_training_loop(**request(), stamp=api.training_loop_preview(**request())["stamp"], approved=True)
    path = original.root / "improve" / task["id"] / "session.json"
    state = json.loads(path.read_text())
    state["loop"]["deadline"] += 3600
    path.write_text(json.dumps(state))
    with pytest.raises(Problem, match="changed"):
        api.carry_on(".", task["id"])


def test_deadline_blocks_new_work(original, monkeypatch):
    monkeypatch.setattr(tasks, "begin", lambda *a, **kw: kw)
    task = api.start_training_loop(**request(), stamp=api.training_loop_preview(**request())["stamp"], approved=True)
    monkeypatch.setattr(training_loop.time, "time", lambda: 1e11)
    with pytest.raises(Problem, match="deadline"):
        api.carry_on(".", task["id"])
    assert len(original.runs()) == 1


@pytest.fixture
def trainer(tmp_path):
    """Reuse the full answer schema for local training without installing a model. The rule says which answers are right."""
    from bluefold.engine import tools

    from .test_training_loop_transport import setup_linux_box

    def write(rule):
        (tmp_path / "bin").mkdir()
        binary, fake = tools.folder("trl") / "bin/python", tmp_path / "fake-python"
        fake.write_text(binary.read_text())
        setup_linux_box(tmp_path)
        code, usual = fake.read_text(), "i != 0 or spec['limits']['maxSteps'] != 10"
        assert usual in code
        binary.write_text(code.replace(usual, rule))

    return write


@pytest.mark.parametrize(("before", "status", "best"), [(27, "candidate", None), (25, "improved", "run-0002")])
def test_local_planner_produces_verified_configuration(place, new, trainer, before, status, best):
    new("--system", "PRIVATE SYSTEM", "--device", "cpu")
    p = Project(place)
    finish(p, ONE, matches=range(before))
    trainer("True")
    task = run_loop(**request())
    assert task["state"] == "done" and task["result"]["best"] == best, task
    session, = api.improvements(".")
    assert session["loop"]["baseline"] == ONE and not session["loop"]["target"]
    row, = session["rounds"]
    assert row["result"]["fixed"] == 30 - before
    assert row["result"]["status"] == status and not p.used()
    assert not any(e["event"] == "sent" for e in p.events())


def test_a_candidate_does_not_end_the_search(original, trainer):
    trainer("i < 37 - spec['limits']['maxSteps']")  # 28 right after nine steps, 29 after eight
    assert "Only 3 practice answers are still wrong" in api.training_loop_preview(**request())["diagnosis"]
    task = run_loop(**request())
    session, = api.improvements(".")
    assert [(r["run"], r["result"]["status"], r["result"]["fixed"]) for r in session["rounds"]] == [
        ("run-0002", "candidate", 1), ("run-0003", "candidate", 2)]
    assert task["state"] == "done" and task["result"]["best"] is None and not original.used()
    assert session["loop"]["candidate"] == "run-0003"
    assert "run-0003 is the strongest candidate. 2 more practice answers right and none lost." in session["outcome"]


def test_suggested_changes_also_go_on_after_a_candidate(original, trainer):
    trainer("i < 28")
    run_loop(**request(setting="auto", values=None))
    session, = api.improvements(".")
    assert [r["result"]["status"] for r in session["rounds"]] == ["candidate"] * 3 and session["best"] is None
    assert len({json.dumps(r["changed"]) for r in session["rounds"]}) == 3
    assert session["loop"]["candidate"] == "run-0002" and "trial limit" in session["outcome"]  # the first of equals


def test_missing_hardware_stops_before_scheduling(original):
    options = request(goal="memory")
    preview = api.training_loop_preview(**options)
    assert not preview["candidates"]
    with pytest.raises(Problem, match="GPU memory"):
        api.start_training_loop(**options, stamp=preview["stamp"], approved=True)
    assert len(original.runs()) == 1


def test_consumed_final_set_blocks_unverifiable_trials(original):
    original.use_test(ONE, "earlier verification")
    with pytest.raises(Problem, match="already released"):
        api.training_loop_preview(**request())


def test_truncated_answers_prevent_unverifiable_trials(place, new):
    new("--device", "cpu")
    finish(Project(place), ONE, capped=(1,))
    with pytest.raises(Problem, match="token limit"):
        api.training_loop_preview(**request())


def test_survives_interruption_at_launch_without_another_agent_request(original, monkeypatch, planner):
    from bluefold import improve

    planner.plan(ACTION)
    with monkeypatch.context() as local:
        local.setattr(tasks, "begin", lambda *a, **kw: kw)
        task = api.start_training_loop(**request(agent="planner"),
                                       stamp=api.training_loop_preview(**request(agent="planner"))["stamp"], approved=True)
        def interrupt(*args):
            raise tasks.Cancelled
        local.setattr(training_loop._Loop, "train", interrupt)
        worker = type("TestTask", (), dict(check=lambda self: None, tell=lambda *a, **kw: None))()
        with pytest.raises(tasks.Cancelled):
            improve.work(worker, ".", task["id"])
    assert len(original.runs()) == 2
    assert original.runs()[-1]["state"] == "ready"
    result = done(api.carry_on(".", task["id"]))
    assert result["state"] == "done" and result["result"]["best"] is None, result
    assert len(planner.prompts()) == 1 and len(original.runs()) == 2
    # The default local fake omits answer provenance. No automatic promotion.
    assert api.improvements(".")[0]["rounds"][0]["result"]["status"] == "inconclusive"



def test_dpo_on_an_existing_remote_baseline(place, linux_box):  # noqa: F811
    from bluefold import computers

    from .conftest import write
    from .test_computers import ended, made, until

    for part in ("train", "practice"):
        write(place / f"{part}.jsonl", [dict(prompt=f"{part} question {i}", chosen="yes", rejected="no") for i in range(30)])
    api.add_computer("box", "me@box")
    p = Project(place)
    run = made(place, method="dpo")
    computers.start(p, run, "box", target=computers.loop_target("box"))
    assert until(run, ended)["state"] == "finished"
    args = request(run=run, on="box")
    assert not api.training_loop_preview(**args)["needsReference"]
    result = run_loop(**args)
    assert result["state"] == "done" and "run-0002 is the strongest candidate. 1 more" in result["result"]["outcome"], result
    assert p.made("run-0002")["method"] == "dpo" and p.made("run-0002")["set"] == p.made(run)["set"]
    assert not p.used()


def test_cancel_remote_trial_stops_its_job_only(original, linux_box):  # noqa: F811
    import time

    from .test_computers import until

    api.add_computer("box", "me@box")
    options = request(on="box", values=[500, 400])
    stamp = api.training_loop_preview(**options)["stamp"]
    session = api.start_training_loop(**options, stamp=stamp, approved=True)
    end = time.monotonic() + 40
    while len(original.runs()) < 3 and time.monotonic() < end:
        assert api.task(session["id"], 0.2)["state"] not in tasks.ENDED
    until("run-0003", lambda r: r["state"] == "running" and r["step"] > 0)
    assert api.cancel(session["id"])["state"] == "cancelled"
    until("run-0003", lambda r: r["state"] == "stopped")
    assert [r["state"] for r in original.runs()] == ["finished", "finished", "stopped"]
    assert not original.used()
