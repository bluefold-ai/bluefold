"""End-to-end and negative controls for the extra offline CLI workflows."""

import json

import pytest

from examples.improvement import cli_tasks, cli_workflows


def test_scripted_commands_and_expected_refusals_run_in_isolation(
    monkeypatch, tmp_path
):
    choices = {t["input"]: t["expected"] for t in cli_workflows._tasks()}
    requests = cli_workflows.requests()
    assert all(set(r) == {"id", "input"} for r in requests)
    assert len({r["id"] for r in requests}) == len(requests) == len(choices) == 18
    assert len(set(choices.values())) == 14
    assert not set(choices).intersection(r["input"] for r in cli_tasks.requests())
    home = tmp_path / "existing-project"
    home.mkdir()
    sentinel = home / "history.jsonl"
    sentinel.write_bytes(b"do not touch")
    monkeypatch.chdir(home)
    for key in ("HOME", "USERPROFILE", "BLUEFOLD_HOME", "YOOMI_HOME"):
        monkeypatch.setenv(key, str(home))
    called = []
    execute = cli_tasks._execute

    def scripted(request):
        called.append(request)
        return choices[request]

    def isolated(folder, argv):
        assert called == [r["input"] for r in requests]
        assert folder != home and argv[-1] == "--json"
        assert "--yes" not in argv and "--start" not in argv
        if argv[0] == "agents":
            assert argv == ["agents", "usage", "--json"]
        return execute(folder, argv)

    monkeypatch.setattr(cli_tasks, "_execute", isolated)
    result = cli_workflows.run(scripted)
    rows = result["rows"]
    assert result["passed"] == result["total"] == 18, [
        r for r in rows if not r["passed"]
    ]
    assert all(r["stage"] == "passed" and r["evidence"] for r in rows)
    rejected = [r for r in rows if r["rejection"]]
    assert len(rejected) == 6
    assert all(r["exitCode"] == 1 and r["evidence"]["filesUnchanged"] for r in rejected)
    assert all(r["exitCode"] == 0 for r in rows if not r["rejection"])
    assert str(tmp_path) not in json.dumps(result)
    assert (
        list(home.iterdir()) == [sentinel] and sentinel.read_bytes() == b"do not touch"
    )


@pytest.mark.parametrize(
    "command",
    [
        "verdict --yes",
        "agents test foo",
        "run",
        "release; echo injected",
        None,
        ["runs"],
    ],
)
def test_no_setup_or_action_for_untrusted_prediction(monkeypatch, command):
    monkeypatch.setattr(
        cli_workflows, "_prepare", lambda *_: pytest.fail("Unexpected setup")
    )
    monkeypatch.setattr(
        cli_tasks, "_execute", lambda *_: pytest.fail("Unexpected action")
    )
    result = cli_workflows.run(lambda _: command)
    assert not result["passed"]
    assert all(
        r["stage"] == "routing" and r["exitCode"] is None for r in result["rows"]
    )


def test_valid_command_for_the_wrong_case_never_executes(monkeypatch):
    monkeypatch.setattr(
        cli_tasks, "_execute", lambda *_: pytest.fail("Unexpected action")
    )
    tasks = cli_workflows._tasks()
    wrong = {
        t["input"]: "runs" if t["expected"] == "release" else "release" for t in tasks
    }
    assert cli_workflows.run(wrong.__getitem__)["passed"] == 0


def test_rejection_needs_the_right_reason_and_unchanged_files(tmp_path):
    case = "unsafe-endpoint"
    cli_workflows._prepare(tmp_path, case)
    before = cli_tasks._files(tmp_path)
    failure = dict(code="bad_input", error="Use HTTPS or a loopback URL")
    verify = cli_workflows._verify
    assert verify(tmp_path, case, 1, failure, before)
    assert not verify(tmp_path, case, 0, failure, before)
    assert not verify(tmp_path, case, 1, dict(failure, error="bad name"), before)
    (tmp_path / ".yoomi/model-servers.json").write_bytes(b"{}")
    assert not verify(tmp_path, case, 1, failure, before)


def test_successful_output_cannot_cover_an_incorrect_average_or_missing_artifact(
    monkeypatch,
):
    def fake(folder, argv):
        if argv[0] == "results":
            return 0, dict(results=[dict(questions=4, scored=3, average=0.5)])
        return 0, dict(run="run-0001", part="practice", rows=40, matches=30)

    monkeypatch.setattr(cli_tasks, "_execute", fake)
    for task in cli_workflows._tasks():
        if task["case"] in ("missing-grades", "attach-responses"):
            row = cli_workflows._evaluate(task, task["expected"])
            assert not row["passed"] and row["stage"] == "verification"


def test_released_questions_cannot_contain_reference_answers(tmp_path):
    case = "first-release"
    cli_workflows._prepare(tmp_path, case)
    before = cli_tasks._files(tmp_path)
    status, output = cli_tasks._execute(tmp_path, ["release", "run-0001", "--json"])
    assert cli_workflows._verify(tmp_path, case, status, output, before)
    path = tmp_path / "runs/run-0001/questions/test.jsonl"
    rows = cli_tasks._read(path)
    rows[0]["response"] = "ok"
    cli_tasks._jsonl(path, rows)
    assert not cli_workflows._verify(tmp_path, case, status, output, before)


def test_altered_workflows_block_prediction(monkeypatch, tmp_path):
    path = tmp_path / "modified.json"
    path.write_bytes(b"[]")
    monkeypatch.setattr(cli_workflows, "_CHECK", path)
    with pytest.raises(ValueError, match="workflows changed"):
        cli_workflows.run(lambda _: pytest.fail("Unexpected prediction"))
