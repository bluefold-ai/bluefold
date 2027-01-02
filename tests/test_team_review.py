"""Validate anonymous review evidence and the worker's provider boundary."""

import json

import pytest

from bluefold import team, team_review, team_runtime, team_store, team_tools
from bluefold.engine import Problem

from . import test_team

desk = test_team.desk
FINDING = dict(candidate="C1", path="agent.py", case="Submit three requests.",
               expected="All three proceed.", observed="The limit blocks the third.")
PATHS = {"C1": ["agent.py"], "C2": ["other.py"]}


@pytest.mark.parametrize("patch", [
    dict(candidate="C3"), dict(candidate="C2"), dict(path="../agent.py"), dict(path="other.py"),
    dict(member=2), dict(case=""), dict(case="uncertain"), dict(observed=None),
    dict(observed="ad" * 251 + " cases"), dict(observed=FINDING["expected"].upper()),
    dict(expected="Allow\x00 three."), dict(expected="Send api_key=secret"),
])
def test_only_concrete_findings_for_this_candidate_can_be_shared(patch):
    answer = dict(message="Review", edits=[], findings=[FINDING | patch])
    with pytest.raises(Problem) as error:
        team_review.extract(answer, PATHS, requesting_tool=False)
    assert error.value.code == "agent_reply"


@pytest.mark.parametrize("patch", [
    {}, dict(findings=None), dict(findings=FINDING), dict(findings=[FINDING] * 4),
    dict(findings=[], edits=[test_team.EDIT]), dict(findings=[], message="Bearer secret"),
])
def test_malformed_reviews_cannot_trigger_a_revision(patch):
    with pytest.raises(Problem):
        team_review.extract(dict(message="Review", edits=[]) | patch, PATHS, requesting_tool=False)


def test_only_a_final_structured_counterexample_counts():
    answer = dict(message=json.dumps(FINDING), edits=[], findings=[])
    assert team_review.extract(answer, PATHS, requesting_tool=False) == []
    with pytest.raises(Problem):
        team_review.extract(dict(answer, findings=[FINDING]), PATHS, requesting_tool=True)
    assert team_review.extract(dict(answer, findings=[FINDING]), PATHS, requesting_tool=False) == [FINDING]


def test_no_author_metadata_even_if_handoff_is_malformed():
    patch = dict(candidate="C1", diff="+++ b/agent.py")
    for extra in (dict(message="Engineer verdict"), dict(member=1), dict(candidate="C2"), dict(diff="password=secret")):
        with pytest.raises(Problem):
            team_review.anonymous(json.dumps([patch | extra]), {"C1": ["agent.py"]})
    assert team_review.anonymous("[]", {}) == "[]"


@test_team.pytestmark
def test_empty_review_and_private_queue_never_trigger_repair(desk):
    desk.request["manager"] = dict(reviewers=[1], dependencies=[[], [0]], blind=True, repair=True)
    desk.start(2)
    desk.run()
    private = "Review my private follow-up."
    team.team_control(*desk.worker(1), "queue", private, approved=True)

    def reply(prompt, **kwargs):
        if prompt["request"] == private:
            assert not prompt["handoff"] and prompt["history"][-1]["text"] == private
            return dict(message="Private answer.", edits=[])
        assert json.loads(prompt["handoff"]) == [] and private not in json.dumps(prompt)
        return dict(message=json.dumps(FINDING), edits=[], findings=[])

    desk.reply = reply
    desk.run(1)
    session = team_store.load(*desk.key)
    assert len(desk.jobs) == 2 and len(desk.calls) == 3
    assert session["manager"]["phase"] == "blocked" and private not in json.dumps(session["manager"])
    assert "reviewPass" not in session["workers"][1]


@test_team.pytestmark
def test_limit_applies_before_returning_a_tool_result_to_the_provider(desk):
    desk.request["workers"][1]["tools"] = True
    desk.request["manager"] = dict(reviewers=[1], dependencies=[[], [0]], blind=True, repair=False)
    desk.start(2)
    desk.run()
    with team_store.transaction(*desk.key) as session:
        session["manager"]["requestLimit"] = 2
    desk.reply = lambda prompt, **kw: dict(message="Read source", edits=[], findings=[], tool=dict(name="read_file", argument="agent.py"))
    with pytest.raises(Problem, match="request limit"):
        desk.run(1)
    status = team.team_status(*desk.key)
    assert status["manager"]["phase"] == "blocked" and status["manager"]["requestsUsed"] == len(desk.calls) == 2


@test_team.pytestmark
def test_unsolicited_command_during_repair_cannot_use_original_tool_permissions(desk, monkeypatch):
    desk.request["workers"][0].update(tools=True, budget=1)
    desk.request["manager"] = dict(reviewers=[1], dependencies=[[], [0]], blind=True, repair=True)
    desk.start(2)

    def propose(prompt, **kwargs):
        if not prompt["files"]:
            return dict(message="Read source", edits=[], tool=dict(name="read_file", argument="agent.py"))
        return dict(message="Raise limit.", edits=[test_team.EDIT])

    desk.reply = propose
    desk.run()
    desk.reply = lambda prompt, **kw: dict(message="Blocked.", edits=[], findings=[FINDING])
    desk.run(1)
    monkeypatch.setattr(team_tools.ToolTurn, "_command", lambda *args: pytest.fail("Unexpected command request"))
    desk.reply = lambda prompt, **kw: dict(message="Check", edits=[], tool=dict(name="run_command", argument="true"))
    with pytest.raises(Problem, match="did not match"):
        desk.run()
    assert [e["name"] for e in desk.status()["events"] if e["type"] == "tool"] == ["read_file"]
    assert team.team_file(*desk.worker(), "agent.py")["text"] == test_team.AFTER
    assert team.team_status(*desk.key)["manager"]["phase"] == "blocked"


@test_team.pytestmark
def test_blind_tool_iterations_are_isolated_and_revision_turns_have_no_tools(desk, monkeypatch):
    for worker in desk.request["workers"]:
        worker.update(tools=True, budget=2)
    desk.request["manager"] = dict(reviewers=[1], dependencies=[[], [0]], blind=True, repair=True)
    desk.start(2)
    with team_store.transaction(*desk.key) as session:
        reviewer = session["workers"][1]
        team_store.event(reviewer, "agent", "Previous assessment")
        reviewer["lastRequest"] = "Previous request"

    schemas = []

    def invoke(profile, prompt, schema, *args, **kwargs):
        if "roleCheck" not in json.loads(prompt):
            assert team_store.load(*desk.key)["manager"]["requestsUsed"] == len(desk.calls) + 1
            schemas.append(schema)
        return desk.invoke(profile, prompt, schema, *args, **kwargs)

    monkeypatch.setattr(team_runtime, "invoke", invoke)

    def reply(data, **kwargs):
        if "toolsRemaining" in data:
            extra = {} if data["allowEdits"] else {"findings": []}
            if not data["toolResults"]:
                return dict(message="Read limit", edits=[], tool=dict(name="read_file", argument="agent.py"), **extra)
            assert data["files"] == {"agent.py": test_team.BEFORE}
            done = dict(name="finish", argument="")
            if data["allowEdits"]:
                return dict(message="Author verdict", edits=[test_team.EDIT], tool=done)
            return dict(message="Reviewer verdict", edits=[], findings=[FINDING], tool=done)
        if data["allowEdits"]:
            assert data["files"] == {"agent.py": test_team.AFTER}
            assert FINDING["case"] in data["handoff"] and "Reviewer verdict" not in json.dumps(data)
            return dict(message="Revised", edits=[dict(test_team.EDIT, old=test_team.AFTER, new="limit = 3\n")])
        assert "+limit = 3" in data["handoff"] and FINDING["case"] not in json.dumps(data)
        return dict(message="No blocker.", edits=[], findings=[])

    desk.reply = reply
    for index in (0, 1, 0, 1):
        desk.run(index)
    assert len(desk.calls) == 6
    for i in (2, 3, 5):
        call, schema = desk.calls[i], schemas[i]
        prompt = call["prompt"]
        assert prompt["history"] == [] and prompt["request"] == desk.plan["goal"]
        assert all(s not in json.dumps(prompt) for s in ("Previous", "Author verdict", "Reviewer verdict"))
        assert schema["additionalProperties"] is False and "findings" in schema["required"]
        assert set(schema["properties"]["findings"]["items"]["required"]) == FINDING.keys()
        assert "samePatchAs" not in call["role"]
    for schema in schemas[2:4]:
        names = schema["properties"]["tool"]["properties"]["name"]["enum"]
        assert "read_file" in names and "run_command" not in names and "compare_versions" not in names
    assert all("tool" not in schema["properties"] for schema in schemas[-2:])
    assert team.team_file(*desk.worker(), "agent.py")["text"] == "limit = 3\n"
    assert team.team_file(*desk.worker(1), "agent.py")["text"] == test_team.BEFORE
