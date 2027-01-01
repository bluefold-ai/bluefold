"""Independent questions, opt-in reference navigation and versioned paired evidence."""

import json
import os
import shutil
from pathlib import Path

import pytest

from bluefold import api, team, team_memory, team_plan, team_trials
from bluefold.engine import Problem

from .test_team import EDIT, desk, git  # noqa: F401
from .test_team_terminal import console  # noqa: F401
from .test_team_tools import ask, calls, waiting, worker  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX Git")


def example(desk):  # noqa: F811
    (desk.root / "main.py").write_text('from receipts import export_orders\nif __name__ == "__main__":\n    export_orders()\n')
    (desk.root / "receipts.py").write_text("def export_orders():\n    return 'orders'\n")
    (desk.root / "README.md").write_text("Sample app\n")
    git(desk.root, "add", ".")
    git(desk.root, "commit", "-qm", "Entry point")
    return dict(project=desk.project, root=str(desk.root), question="这项目干啥的", agent="codex")


def test_guide_follows_entry_and_asks_independently(desk):  # noqa: F811
    args = example(desk)
    for goal in (args["question"], "What does this project do?", "Review the entry point. No supported agent."):
        plan = team_plan.team_plan(desk.project, str(desk.root), goal, "agent")
        assert plan["selected"][:2] == ["main.py", "receipts.py"]
        assert len(plan["workers"]) == 1 and not plan["workers"][0]["edit"]
    desk.request["head"] = plan["head"]
    desk.start()
    before = desk.status()
    preview = api.project_question_preview(**args)
    assert not desk.calls
    assert preview["evidence"][0]["dependencies"] == ["receipts.py"]
    assert preview["evidence"][0]["calls"][0]["name"] == "export_orders"
    approved = dict(args, files=list(preview["sources"]), stamp=preview["stamp"])
    with pytest.raises(Problem):
        api.ask_project(**approved)
    for key, value in [("files", ["serve.py"]), ("question", "Another question"), ("agent", "claude")]:
        with pytest.raises(Problem, match="changed"):
            api.ask_project(**{**approved, key: value}, approved=True)
    desk.reply = lambda data, **kw: dict(answer="Exports orders.", references=[
        dict(path="main.py", line=3), dict(path="main.py", line=43), dict(path="serve.py", line=1)])
    result = api.ask_project(**approved, approved=True)
    assert result["references"] == [dict(path="main.py", line=3)]
    assert desk.calls[0]["prompt"] == dict(files=preview["sources"], question=args["question"])
    assert desk.status() == before
    (desk.root / "main.py").write_text("changed\n")
    with pytest.raises(Problem, match="changed"):
        api.ask_project(**approved, approved=True)
    assert len(desk.calls) == 1


def test_tools_explore_references_without_widening_edit_scope(worker):  # noqa: F811
    example(worker)
    worker.request.update(context=["main.py", "receipts.py"], head=git(worker.root, "rev-parse", "HEAD").strip())
    worker.request["workers"][0].update(budget=6)
    preview = api.team_preview(**worker.request)
    assert "receipts.py" in preview["references"]
    with pytest.raises(Problem):
        api.start_team(**dict(worker.request, context=["main.py"]), stamp=preview["stamp"], approved=True)
    worker.start()
    requests = [("list_files", "."), ("dependencies", "main.py"), ("find_symbol", "export_orders"),
                ("read_file", "receipts.py"), ("search", "orders"), ("read_file", "agent.py")]
    def respond(data, **kw):
        assert "serve.py" not in str(data) and "receipts.py" not in data["files"]
        if data["toolsRemaining"]:
            return ask(*requests[len(data["toolResults"])])
        assert data["referenceTexts"]["receipts.py"].startswith("def export")
        return dict(message="Done", edits=[EDIT])
    worker.reply = respond
    worker.run()
    events = calls(worker)
    assert len(events) == 6
    assert events[1]["links"] == [dict(path="receipts.py", relation="Imports")]
    assert events[2]["links"] == [dict(path="receipts.py", relation="export_orders", line=1)]
    assert worker.status()["changed"] == ["agent.py"]
    ref = team.team_file(*worker.worker(), "receipts.py")
    with pytest.raises(Problem, match="read only"):
        team.save_team_file(*worker.worker(), "receipts.py", "edited", ref["stamp"], approved=True)
    preview = team.team_context(*worker.worker())
    assert list(preview["references"]) == ["main.py", "receipts.py"]
    team.team_control(*worker.worker(), "send", "Inspect", approved=True, stamp=preview["stamp"])
    worker.reply = lambda data, **kw: (ask("finish", edits=[dict(path="receipts.py", old="orders", new="no")])
                                     if data["toolResults"] else ask("read_file", "receipts.py"))
    with pytest.raises(Problem):
        worker.run()
    assert worker.status()["changed"] == ["agent.py"]


def test_inbox_and_early_command_do_not_verify_later_edits(worker):  # noqa: F811
    worker.start()
    def reply(data, **kw):
        if not data["files"]:
            return ask("read_file", "agent.py")
        if len(data["toolResults"]) == 1:
            return ask("run_command", "grep -q 'limit = 1' agent.py")
        return ask("finish", edits=[EDIT])
    worker.reply = reply
    def activity():
        return api.team_activity(worker.project, [worker.key[1]])[0]
    with waiting(worker) as (request, future):
        item = activity()
        assert item["approval"] == request["id"] and item["worker"] == worker.worker()[-1]
        assert "grep" not in str(item) and "output" not in item and "stamp" not in item
        team.team_control(*worker.worker(), "approve_tool", stamp=request["stamp"], approved=True)
        future.result(timeout=12)
    assert not activity()["approval"]
    assert calls(worker)[-1]["diffStamp"] != worker.status()["patchStamp"] == team.team_diff(*worker.worker())["stamp"]


def test_successful_process_can_lose_a_case(console):  # noqa: F811
    preview = team.team_diff(*console.worker())
    cmd = """if grep -q 'limit = 1' agent.py; then echo '{"p95_ms":182,"cases":{"a":true,"b":true}}'; else echo '{"p95_ms":153,"cases":{"a":true,"b":false}}'; fi"""
    team.team_terminal(*console.worker(), cmd, compare=True, stamp=preview["stamp"], approved=True)
    console.run()
    report = console.status()["comparisons"][0]
    assert report["candidate"]["code"] == report["baseline"]["code"] == 0
    assert report["memorySaved"] and report["evidence"]["lostCases"] == ["b"]
    assert report["evidence"]["metrics"] == [dict(name="p95_ms", before=182, after=153, lower=True)]
    assert "Regression" in team.team_status(*console.key)["summary"]
    lesson = team_memory.team_memory(console.project, "agent")[0]
    assert lesson["result"] == "regression" and "182 → 153" in lesson["detail"]
    assert "lostCases" not in str(lesson)
    (Path(console.status()["tree"]) / "agent.py").write_text("limit = 3\n")
    status = team.team_status(*console.key)
    assert status["workers"][0]["patchStamp"] != report["stamp"]
    assert "Regression" not in status["summary"]


def test_unmatched_results_never_claim_a_gain():
    def case(name):
        return dict(code=0, output=json.dumps(dict(cases={name: True})))
    assert team_trials.paired_evidence(case("a"), case("b"))["verdict"] == "inconclusive"
    assert team_trials.paired_evidence(case("a"), dict(code=0, output="ok")) is None


def test_comparison_distinguishes_load_and_quality_from_speed():
    def sample(load, accuracy, throughput):
        return dict(code=0, output=json.dumps(dict(cases={"abc": True}, workload=load,
                                                   accuracy=accuracy, throughput=throughput)))
    base = sample("fixed", .95, 300)
    wrong_load = team_trials.paired_evidence(base, sample("other", .95, 350))
    assert wrong_load["verdict"] == "inconclusive" and "metrics" not in wrong_load
    lost = team_trials.paired_evidence(base, sample("fixed", .94, 350))
    assert lost["verdict"] == "regression" and lost["lost"] == 0 and lost["workloadMatched"]
    assert "fixed" not in str(lost)
    assert team_trials.paired_evidence(base, sample("fixed", .96, 350))["verdict"] == "matched"


def test_proposed_check_stays_inert_until_reviewed(desk):  # noqa: F811
    desk.start()
    desk.reply = lambda data, **kw: dict(message="Review before comparing.", edits=[EDIT], compareCommand="python check.py")
    desk.run()
    row = desk.status()
    reply = next(e for e in row["events"] if e["type"] == "agent")
    assert reply["compareCommand"] == "python check.py" and reply["patchStamp"] == row["patchStamp"]
    assert not row["terminal"] and not row.get("comparisons")
    assert "check.py" not in str(team.team_context(*desk.worker())["history"])


@pytest.mark.parametrize("invalid", ["python check.py\nanother-command", "echo \u202edemo", ["str"]])
def test_invalid_suggestion_does_not_edit(desk, invalid):  # noqa: F811
    desk.start()
    desk.reply = lambda data, **kw: dict(message="Change", edits=[EDIT], compareCommand=invalid)
    with pytest.raises(Problem, match="Invalid suggested check"):
        desk.run()
    assert not desk.status()["changed"]
