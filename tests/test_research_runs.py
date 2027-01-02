"""Multi-turn research in a temporary library with scripted, offline providers."""

import json
import sys
import time

import pytest

from bluefold import api, papers, projects, server
from bluefold.agent_store import Store
from bluefold.engine import Problem, tasks
from bluefold.engine.files import home

from .test_agent_runs import local  # noqa: F401
from .test_research_answers import offline, reply, selection  # noqa: F401
from .test_research_questions import passage
from .test_studies import FIRST, REVISION, SECOND, TOPIC, paper


def consent(args, preview):
    return dict(args, id=preview["id"], stamp=preview["stamp"], approved=True)


def start(args):
    preview = api.preview_research_run(**args)
    api.start_research_run(**consent(args, preview))
    return preview


def read(key):
    return dict(action="read_passage", passage=key, purpose="Check the setup.", findings=[], limitations=[])


def finish(*passages):
    return dict(action="finish", passage="", purpose="", **reply(dict(passages=passages)))


def insufficient():
    return dict(action="insufficient", passage="", purpose="", findings=[], limitations=["Neither records correctness."])


def test_approval_does_not_transfer_between_modes_or_recipients(local, selection):  # noqa: F811
    assert {"preview_research_run", "start_research_run", "list_research_runs"} <= server.CALLS
    old = api.research_answer_preview(**selection)
    preview = api.preview_research_run(**selection)
    assert preview["limits"]["requests"] == 6 and preview["limits"]["tools"] == 5
    assert "read_passage" in preview["tools"]
    request = consent(selection, preview)
    for change in (dict(approved=False), dict(approved=1), dict(stamp=old["confirmation"]), dict(id="a" * 32),
                   dict(topic="Another question"), dict(refs=selection["refs"][::-1]), dict(agent="claude"),
                   dict(account="another"), dict(model="changed"), dict(effort="high")):
        with pytest.raises(Problem):
            api.start_research_run(**(request | change))
    with pytest.raises(Problem):
        api.research_answer(**selection, confirmation=preview["stamp"])
    with pytest.raises(Problem):
        api.preview_agent_run(question=TOPIC, run="research", agent="codex")
    assert not api.list_research_runs() and not local.provider.called and not local.begin.called

    local.provider.side_effect = [dict(answer=reply(old))]
    result = api.research_answer(**selection, confirmation=old["confirmation"])
    assert result["findings"] == reply(old)["findings"]
    assert local.provider.call_count == 1 and not local.begin.called and not api.list_research_runs()


def test_scope_requires_distinct_selected_works(local, selection):  # noqa: F811
    question = api.save_research_question(TOPIC, excerpt=passage(papers._preview(paper(REVISION))))
    clip = question["excerpts"][0]["id"]
    one, two = selection["refs"]
    for patch in (dict(refs=[one]), dict(refs=[one, one]), dict(refs=[one, "0" * 64]),
                  dict(refs=[two], excerpt_ids=[clip]), dict(refs=[one], question_id=question["id"], excerpt_ids=[clip])):
        with pytest.raises(Problem):
            api.preview_research_run(**(selection | patch))
    assert not local.begin.called and not local.provider.called


def test_possible_credentials_in_passages_are_rejected_before_approval(local, selection):  # noqa: F811
    source = papers._preview(dict(paper("2603.00003"), abstract="API key: synthetic fixture text"))
    question = api.save_research_question(TOPIC, excerpt=passage(source))
    with pytest.raises(Problem, match="credentials"):
        api.preview_research_run(**selection, question_id=question["id"], excerpt_ids=[question["excerpts"][0]["id"]])
    assert not local.begin.called and not local.provider.called


def test_selected_excerpt_must_still_exist_at_approval(local, selection):  # noqa: F811
    question = api.save_research_question(TOPIC, excerpt=passage(paper(SECOND)))
    qid, clip = question["id"], question["excerpts"][0]["id"]
    args = dict(selection, refs=selection["refs"][:1], question_id=qid, excerpt_ids=[clip])
    preview = api.preview_research_run(**args)
    api.remove_research_excerpt(qid, clip)
    with pytest.raises(Problem):
        api.start_research_run(**consent(args, preview))
    assert not local.begin.called and not local.provider.called and not api.list_research_runs()


@pytest.mark.parametrize(("drift", "turn"), [("source", 1), ("account", 1), ("source", 3)])
def test_changed_scope_blocks_follow_ups_and_final_publication(local, selection, drift, turn):  # noqa: F811
    preview = start(selection)

    def change(*args, **kwargs):
        if local.provider.call_count < turn:
            return dict(answer=read(f"P{local.provider.call_count}"))
        if drift == "source":
            row = next(p for p in api.paper_library() if p["id"] == FIRST)
            api.remove_paper(FIRST, row["revision"])
        else:
            accounts = api.add_agent_account("codex", "Other")
            api.switch_agent_account("codex", accounts["accounts"][-1]["id"])
        return dict(answer=read("P1") if turn == 1 else finish(*preview["snapshot"]["passages"]))

    local.provider.side_effect = change
    with pytest.raises(Problem):
        local.perform()
    row = api.agent_run_status(preview["id"], run="research")
    assert row["state"] == "failed" and row["result"] is None and "changed" in row["reason"]
    assert row["requests"] == local.provider.call_count == turn
    assert row["toolCalls"] == len(row["steps"]) == turn - 1
    assert row["events"][-1]["kind"] == "failed"


def test_only_requested_text_is_shared_and_unread_citations_need_correction(local, selection):  # noqa: F811
    saved = {row["id"]: row for row in api.paper_library()}
    api.update_paper(FIRST, saved[FIRST]["revision"], "PRIVATE notes", False)
    papers.keep(papers.pdf(SECOND), b"PRIVATE file")
    pdf = passage(saved[SECOND], mode="pdf", quote="Latency changed with retries.", page=7, offset=49, context="PRIVATE context")
    question = api.save_research_question("PRIVATE idea", excerpt=pdf)
    qid, clip = question["id"], question["excerpts"][0]["id"]
    api.add_research_excerpt(qid, dict(pdf, page=8, quote="PRIVATE unrelated result"))
    preview = start(dict(selection, question_id=qid, excerpt_ids=[clip]))
    first, unread, third = preview["snapshot"]["passages"]
    assert third["excerpt"] == dict(pdf, context="")
    queued = json.dumps(local.begin.call_args.kwargs)
    assert all(text not in queued for text in (TOPIC, first["text"], unread["text"], third["text"], "PRIVATE"))
    local.perform(read("P3"), read("P1"), finish(first, unread), finish(first, third))

    row = api.agent_run_status(preview["id"], run="research")
    assert row["state"] == "done" and row["requests"] == 4 and row["toolCalls"] == 2
    assert [c["request"] for c in row["corrections"]] == [3]
    assert [e["seq"] for e in row["events"]] == list(range(1, 11))
    assert [e["kind"] for e in row["events"]] == [
        "turn_started", "tool_started", "tool_finished", "turn_started", "tool_started", "tool_finished",
        "turn_started", "revision", "turn_started", "done",
    ]
    assert all(e.keys() <= {"seq", "kind", "request", "tool"} for e in row["events"])
    assert row["result"]["verdict"] == "supported"
    assert row["result"]["findings"] == finish(first, third)["findings"]
    assert {p["id"] for p in row["result"]["passages"]} == {"P1", "P3"}
    assert not api.research_answers()

    turns = [json.loads(c.args[1]) for c in local.provider.call_args_list]
    assert turns[0]["question"] == TOPIC and turns[3]["feedback"]
    assert turns[0]["sources"] == [dict(id=p["id"], title=p["title"], work=w)
                                   for p, w in [(first, "W1"), (unread, "W2"), (third, "W2")]]
    evidence = [{k: p[k] for k in ("id", "title", "text")} for p in (third, first)]
    assert [step["data"] for step in row["steps"]] == evidence
    both = dict(P3=evidence[0], P1=evidence[1])
    assert [turn["evidence"] for turn in turns] == [{}, dict(P3=evidence[0]), both, both]
    assert first["text"] not in json.dumps(turns[:2]) and third["text"] not in json.dumps(turns[0])
    for secret in ("PRIVATE", FIRST, SECOND, qid, clip, *selection["refs"], preview["stamp"], unread["text"]):
        assert secret not in json.dumps(turns)
    assert "PRIVATE" not in json.dumps(row) and unread["text"] not in json.dumps(row["result"])


def test_fabricated_quote_cannot_be_published_after_feedback(local, selection):  # noqa: F811
    preview = start(selection)
    bad = finish(*preview["snapshot"]["passages"])
    bad["findings"][0]["evidence"][0]["quote"] = "Invented measurement."
    with pytest.raises(Problem):
        local.perform(read("P1"), read("P2"), bad, bad)
    row = api.latest_agent_run("research")
    assert row["state"] == "failed" and row["result"] is None and local.provider.call_count == 4
    assert json.loads(local.provider.call_args.args[1])["feedback"]
    assert "Invented measurement." not in json.dumps(row)


@pytest.mark.parametrize(("text", "next_read"), [("Retries reduced latency.", "P1"), ("Retries increased latency.", "P2")])
def test_next_passage_depends_on_first_observation(local, selection, text, next_read):  # noqa: F811
    source = papers._preview(dict(paper("2603.00003"), abstract=text))
    question = api.save_research_question(TOPIC, excerpt=passage(source))
    start(dict(selection, question_id=question["id"], excerpt_ids=[question["excerpts"][0]["id"]]))

    def choose(id, prompt, schema, **kwargs):
        evidence = json.loads(prompt)["evidence"]
        if not evidence:
            return dict(answer=read("P3"))
        if len(evidence) == 1:
            return dict(answer=read("P1" if "reduced" in evidence["P3"]["text"] else "P2"))
        return dict(answer=finish(*evidence.values()))

    local.provider.side_effect = choose
    local.perform()
    row = api.latest_agent_run("research")
    assert row["state"] == "done" and row["requests"] == local.provider.call_count == 3
    assert [step["data"]["id"] for step in row["steps"]] == ["P3", next_read]


def test_insufficient_still_needs_two_independent_works(local, selection):  # noqa: F811
    question = api.save_research_question(TOPIC, excerpt=passage(papers._preview(paper(REVISION))))
    start(dict(selection, question_id=question["id"], excerpt_ids=[question["excerpts"][0]["id"]]))
    local.perform(read("P1"), read("P3"), insufficient(), read("P2"), insufficient())
    row = api.latest_agent_run("research")
    assert row["state"] == "done" and row["requests"] == 5 and row["toolCalls"] == 3
    assert json.loads(local.provider.call_args_list[3].args[1])["feedback"]
    assert row["result"]["verdict"] == "insufficient" and row["result"]["findings"] == []
    assert row["result"]["limitations"] == insufficient()["limitations"]


@pytest.mark.parametrize("bad", [read("P1"), read("P3"), read("../P2"), read(["P2"]), dict(read("P2"), text="Injected evidence"),
                                 dict(read("P2"), action="search_research")])
def test_only_distinct_available_passages_can_be_requested(local, selection, bad):  # noqa: F811
    start(selection)
    with pytest.raises(Problem):
        local.perform(read("P1"), bad)
    row = api.latest_agent_run("research")
    assert row["state"] == "failed" and row["requests"] == 2 and row["toolCalls"] == 1
    assert [step["data"]["id"] for step in row["steps"]] == ["P1"] and row["result"] is None


def test_last_turn_cannot_open_a_sixth_passage(local, selection):  # noqa: F811
    qid = api.save_research_question(TOPIC)["id"]
    clips = []
    for n in range(3, 10):
        entry = passage(papers._preview(paper(f"2603.0000{n}")))
        saved = api.add_research_excerpt(qid, entry)
        clips.append(saved["excerpts"][0]["id"])
    with pytest.raises(Problem):
        api.preview_research_run(**selection, question_id=qid, excerpt_ids=clips)
    start(dict(selection, question_id=qid, excerpt_ids=clips[:6]))
    with pytest.raises(Problem):
        local.perform(*(read(f"P{n}") for n in range(1, 7)))
    row = api.latest_agent_run("research")
    assert row["state"] == "failed" and row["requests"] == local.provider.call_count == 6
    assert row["toolCalls"] == len(row["steps"]) == 5 and row["result"] is None
    assert "read_passage" not in local.provider.call_args.args[2]["properties"]["action"]["enum"]
    turns = [json.loads(c.args[1]) for c in local.provider.call_args_list]
    assert [t["remaining"] for t in turns] == [dict(requests=n, tools=n - 1) for n in range(6, 0, -1)]
    assert not turns[-1]["tools"]


def test_stop_during_dispatch_blocks_late_result(local, selection):  # noqa: F811
    preview = start(selection)
    key = dict(id=preview["id"], run="research")

    def delayed(*args, **kwargs):
        n = api.agent_run_status(**key)["requests"]
        if n < 3:
            return dict(answer=read(f"P{n}"))
        assert api.stop_agent_run(**key)["state"] == "cancelled"
        return dict(answer=finish(*preview["snapshot"]["passages"]))

    local.provider.side_effect = delayed
    with pytest.raises(tasks.Cancelled):
        local.perform()
    row = api.agent_run_status(**key)
    assert row["state"] == "cancelled" and row["requests"] == 3 and row["toolCalls"] == 2
    assert row["events"][-1]["kind"] == "cancelled"
    assert len(row["steps"]) == 2 and row["result"] is None


def test_research_history_is_scoped_replay_safe_and_independent_of_sources(local, selection, place):  # noqa: F811
    projects.remember(place)
    first = start(selection)
    key = dict(id=first["id"], run="research")
    request = consent(selection, first)
    assert api.start_research_run(**request)["id"] == first["id"] and local.begin.call_count == 1
    for method in (api.agent_run_status, api.stop_agent_run, api.delete_agent_run):
        with pytest.raises(Problem):
            method(first["id"], run="example")
        with pytest.raises(Problem):
            method(**key, project=str(place))
    with pytest.raises(Problem):
        api.delete_agent_run(**key)
    local.perform(read("P1"), read("P2"), finish(*first["snapshot"]["passages"]))
    saved = api.agent_run_status(**key)
    other = dict(selection, topic="What is still unknown?")
    second = start(other)
    local.perform(read("P2"), read("P1"), insufficient())
    assert api.latest_agent_run("example") is None
    history = api.list_research_runs()
    assert [r["id"] for r in history] == [second["id"], first["id"]]
    assert paper(FIRST)["abstract"] not in json.dumps(history)
    assert api.delete_agent_run(id=second["id"], run="research") == {"deleted": True}
    with pytest.raises(Problem):
        api.start_research_run(**consent(other, second))
    assert local.begin.call_count == 2
    for p in api.paper_library():
        api.remove_paper(p["id"], p["revision"])
    assert api.agent_run_status(**key) == api.latest_agent_run("research") == saved
    assert api.delete_agent_run(**key) == {"deleted": True}
    assert api.list_research_runs() == []
    with pytest.raises(Problem):
        api.agent_run_status(**key)


@pytest.mark.skipif(sys.platform == "win32", reason="The offline provider is an executable fixture.")
def test_detached_research_worker_uses_only_local_provider(selection, planner):  # noqa: F811
    args = dict(selection, agent="planner")
    preview = api.preview_research_run(**args)
    first, second = preview["snapshot"]["passages"]
    planner.plan(read("P2"), read("P1"), finish(first, second))
    row = api.start_research_run(**consent(args, preview))
    end = time.monotonic() + 20
    while row["state"] == "running" and time.monotonic() < end:
        time.sleep(.05)
        row = api.agent_run_status(preview["id"], run="research")
    assert row["state"] == "done" and row["result"]["verdict"] == "supported", row
    prompts = planner.prompts()
    assert len(prompts) == 3 and first["text"] in prompts[2] and first["text"] not in prompts[1]
    assert second["text"] in prompts[1] and second["text"] not in prompts[0]
    job = Store(None, "research").job(preview["id"])
    task = api.task(job, wait=5)
    assert task["state"] == "done" and not (home() / "tasks" / job / "request.json").exists()
    for secret in (TOPIC, first["text"], second["text"], *selection["refs"], preview["stamp"]):
        assert secret not in json.dumps(task)


def test_recipient_preview_omits_url_secrets_and_command_arguments(local, selection):  # noqa: F811
    config = home() / "agents.json"
    settings = dict(name="Reader", address="https://x:PRIVATE@example.org:9443/model?token=PRIVATE",
                    model="chosen", key="PRIVATE_ENV")
    config.write_text(json.dumps(dict(reader=settings)))
    args = dict(selection, agent="reader")
    packet = api.preview_research_run(**args)
    assert packet["recipient"] == dict(name="Reader", origin="https://example.org:9443",
                                       kind="server", model="chosen", profile=None)
    assert "PRIVATE" not in json.dumps(packet)
    config.write_text(json.dumps(dict(reader=dict(name="Reader", command=["PRIVATE/path", "PRIVATE_ARG"]))))
    with pytest.raises(Problem, match="changed"):
        api.start_research_run(**consent(args, packet))
    program = api.preview_research_run(**args)
    assert program["recipient"]["kind"] == "program" and "PRIVATE" not in json.dumps(program)
    assert not local.begin.called and not local.provider.called


def test_reopening_checks_saved_citations_and_keeps_damaged_history_deletable(local, selection):  # noqa: F811
    preview = start(selection)
    local.perform(read("P1"), read("P2"), finish(*preview["snapshot"]["passages"]))
    key = dict(id=preview["id"], run="research")
    row = api.agent_run_status(**key)
    row["result"]["findings"][0]["evidence"][0]["quote"] = "Corrupted quote"
    with Store(None, "research").transaction(writing=True) as db:
        db.execute("UPDATE runs SET body=? WHERE id=?", (json.dumps(row), row["id"]))
    for checked in (api.agent_run_status(**key), api.latest_agent_run("research"),
                    api.start_research_run(**consent(selection, preview))):
        assert checked["state"] == "failed" and checked["result"] is None
        assert "Corrupted quote" not in json.dumps(checked)
    assert api.list_research_runs()[0]["state"] == api.agent_memory("research")[0]["state"] == "failed"
    assert api.delete_agent_run(**key) == {"deleted": True}
    assert not api.list_research_runs() and local.provider.call_count == 3
