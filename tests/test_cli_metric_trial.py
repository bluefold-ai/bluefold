"""Exercise the auditable workflow comparison without launching the CLI or a model."""

import pytest

from examples.improvement import cli_metric_trial as trial


def test_unique_sample_and_paired_group_scores():
    sample = trial._sample()
    assert sample == trial._sample()
    assert len(set(tuple(p.items()) for p in sample.values())) == len(sample) == 65
    assert sample["baseline"] == trial.policy_text.BASELINE
    rows = [
        dict(id="a", kind="direct", expected="open", group="1"),
        dict(id="b", kind="contrast", expected="ask", group="1"),
        dict(id="c", kind="direct", expected="open", group="2"),
    ]
    answers = {"x": dict(a="open", b="open", c="open")}
    assert trial._proxies(rows, answers) == dict(
        accuracy={"x": 2 / 3},
        direct={"x": 1.0},
        contrast={"x": 0},
        groupAll={"x": 0.5},
    )


def test_incomplete_panel_or_unknown_command_rejected():
    rows = [dict(id="i")]
    answers = {k: {"i": "open"} for k in trial._sample()}
    trial._validate(rows, answers)
    for broken in ({"i": "bad"}, {}, {"i": "open", "extra": "open"}):
        with pytest.raises(ValueError, match="command"):
            trial._validate(rows, dict(answers, baseline=broken))
    del answers["baseline"]
    with pytest.raises(ValueError, match="command"):
        trial._validate(rows, answers)


def _simulated_reader(predictions):
    tasks = trial.review._tasks()
    commands = {r["id"]: r["prediction"] for r in predictions}
    passed = {k: trial.review._pass(group, commands) for k, group in tasks.items()}
    original = [
        dict(
            id=t,
            passed=t in passed["work"],
            steps=[dict(command=commands[i]) for i in steps],
        )
        for t, steps in tasks["work"].items()
    ]
    added = [
        dict(id=t, predicted=commands[t], passed=t in passed["wf"]) for t in tasks["wf"]
    ]
    return dict(
        development=dict(correct=len(passed["dev"])),
        original=dict(total=len(original), passed=len(passed["work"]), cases=original),
        added=dict(total=len(added), passed=len(passed["wf"]), rows=added),
    )


@pytest.fixture
def recording(tmp_path, monkeypatch):
    folder = tmp_path / "audit"
    views = []
    tasks = trial.review._tasks()

    def build(training, prompts, catalog, encoder, cache):
        assert len(training) == 228 and len(catalog) == 38
        assert all(isinstance(p, str) for p in prompts)
        assert (folder / "plan.json").exists() == bool(views)
        sector = len(views)
        views.append(prompts)
        targets = tasks["dev"] if not sector else {**tasks["work"], **tasks["wf"]}
        oracle = [y for steps in targets.values() for y in steps.values()]
        assert len(prompts) == len(oracle)
        sample = trial._sample()

        def predict(policy):
            if policy not in (sample["p00"], sample["p01"]):
                return ["open"] * len(prompts)
            result = oracle.copy()
            if sector == 1:
                result[1] = "open"
            if sector == 2:
                result[-1] = "open"
            return result

        return predict, {}, {"embeddings": [dict(sha256="constant")] * 3}

    monkeypatch.setattr(trial.policy_text, "build", build)
    monkeypatch.setattr(trial.reader, "evaluate", _simulated_reader)
    report = trial.run(folder, None, None, workers=2)
    assert list(map(len, views)) == [152, 43, 43]
    assert set(views[1]).isdisjoint(views[2])
    return folder, report


def test_freeze_winner_before_workflows_and_count_paired_tasks_once(
    recording, monkeypatch
):
    folder, report = recording
    for panel, count in (("original", 33), ("replica", 33), ("both", 32)):
        audit = report["audits"][panel]
        assert audit["groups"] == audit["total"] == 34
        assert audit["candidates"] == 65
        for row in audit["metrics"].values():
            assert row["winner"] == "p00"
            assert row["passed"] == count
    for panel in trial.PANELS:
        assert set(report["executions"][panel]) == {"baseline", "p00"}
        assert report["executions"][panel]["p00"]["passed"] == 33
    with pytest.raises(FileExistsError):
        trial.run(folder, None, None)
    monkeypatch.setattr(trial.reader, "evaluate", None)
    monkeypatch.setattr(trial.policy_text, "build", None)
    assert trial.verify(folder) == report


def test_replay_rejects_changed_winners_commands_and_task_verdicts(recording):
    folder, _ = recording
    plan_file = folder / "plan.json"
    plan = trial._read(plan_file)
    trial._save(plan_file, dict(plan, winners={}))
    with pytest.raises(ValueError, match="frozen"):
        trial.verify(folder)
    trial._save(plan_file, plan)
    path = trial._record(folder, "replica", "p00")
    run = trial._read(path)
    row = run["added"]["rows"][0]
    row["predicted"] = "open"
    trial._save(path, run)
    with pytest.raises(ValueError, match="commands"):
        trial.verify(folder)
    row.update(predicted="runs", passed=False)
    trial._save(path, run)
    with pytest.raises(ValueError, match="Executable"):
        trial.verify(folder)


@pytest.mark.parametrize("workers", [0, 5, True, None])
def test_worker_limit(tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        trial.run(tmp_path, None, None, workers=workers)


def test_execution_covers_each_distinct_task_and_command_tuple(recording, monkeypatch):
    from examples.improvement import cli_metric_execution as cli

    folder, report = recording
    jobs = cli._jobs(folder, report)
    assert 34 <= len(jobs) < 65 * 34

    def run(job):
        group, name, commands = job
        row = dict(id=name, passed=jobs[job])
        if group == "work":
            return dict(row, steps=[dict(command=c) for c in commands])
        return dict(row, predicted=commands[0])

    monkeypatch.setattr(cli, "_execute", run)
    assert cli.check(folder, execute=True) == cli.check(folder) == len(jobs)
    with pytest.raises(FileExistsError):
        cli.check(folder, execute=True)
    path = folder / "executions.json"
    rows = trial._read(path)
    rows[0]["passed"] = not rows[0]["passed"]
    trial._save(path, rows)
    with pytest.raises(ValueError, match="disagrees"):
        cli.check(folder)
