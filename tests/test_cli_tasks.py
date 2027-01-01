"""Exercise real bounded CLI actions and deliberately break postconditions."""

import json

import pytest

from examples.improvement import cli_tasks as study


def test_all_scripted_actions_finish_in_disposable_projects(monkeypatch, tmp_path):
    tasks = json.loads(study._CHECK.read_bytes())
    choices = {
        q: a
        for t in tasks
        for q, a in zip(t["input"].split(". Then "), t["expected"], strict=True)
    }
    assert len(choices) == 25
    home = tmp_path / "user-project"
    home.mkdir()
    monkeypatch.chdir(home)
    monkeypatch.setenv("BLUEFOLD_HOME", str(home))
    called = []

    def scripted(request):
        called.append(request)
        return choices[request]

    result = study.run(scripted)
    assert called == list(choices)
    assert not result["failed"], result["failed"]
    assert result["total"] == result["passed"] == 16
    assert result["multiStep"] == result["multiStepPassed"] == 7
    assert result["steps"] == result["correctSteps"] == result["verifiedSteps"] == 25
    assert not list(home.iterdir())
    assert str(tmp_path) not in json.dumps(result)
    cases = result["cases"]
    assert cases[10]["steps"][-1]["evidence"]["format"] == "TensorBoard"
    assert cases[4]["steps"][0]["exitCode"] == 1
    assert "regressions" in cases[4]["steps"][0]["evidence"]["junitFailures"]
    for task, case in zip(tasks, cases, strict=True):
        if task["fixture"] in study._REJECTIONS:
            assert case["steps"][0]["evidence"]["filesUnchanged"]


@pytest.mark.parametrize(
    "value",
    [
        "sample --start",
        "tools install",
        "run",
        "notify",
        "open",
        "sample; echo x",
        None,
        ["sample"],
    ],
)
def test_exact_command_allowlist_and_no_partial_execution(monkeypatch, value):
    monkeypatch.setattr(study, "_execute", lambda *_: pytest.fail("Unexpected command"))
    plan = iter([value, "check"])
    case = study._task(json.loads(study._CHECK.read_bytes())[0], lambda _: next(plan))
    assert not case["passed"]
    assert case["steps"][0]["exitCode"] is None
    assert case["steps"][1]["reason"] == "previous step failed"


def test_no_grade_for_merely_printing_success_or_matching_the_expected_name(
    monkeypatch,
):
    seen = []

    def fake(folder, argv):
        seen.append(argv)
        return 0, dict(folder="tutorial")

    monkeypatch.setattr(study, "_execute", fake)
    task = json.loads(study._CHECK.read_bytes())[0]
    # No file was created despite the success status.
    assert not study._task(task, lambda _: "sample")["passed"]
    # A valid but incorrect selection is the command actually attempted.
    assert not study._task(task, lambda _: "runs")["passed"]
    assert seen == [["sample", "tutorial", "--json"], ["runs", "--json"]]


def test_rejection_needs_specific_error_and_unchanged_files(tmp_path):
    study._fixture(tmp_path, "occupied")
    before = study._files(tmp_path)
    failure = {"code": "bad_input", "error": "train.jsonl already exists"}
    assert not study._verify(
        tmp_path, "occupied", "sample", 1, dict(failure, error="failed"), before
    )
    assert study._verify(tmp_path, "occupied", "sample", 1, failure, before)
    (tmp_path / "tutorial/train.jsonl").write_bytes(b"modified")
    assert not study._verify(tmp_path, "occupied", "sample", 1, failure, before)


def test_changed_fixture_aborts_before_any_inference(monkeypatch, tmp_path):
    path = tmp_path / "untrusted.json"
    path.write_bytes(b"[]")
    monkeypatch.setattr(study, "_CHECK", path)
    with pytest.raises(ValueError, match="changed"):
        study.run(lambda _: pytest.fail("Unexpected inference"))
