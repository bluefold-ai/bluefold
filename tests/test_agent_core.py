"""Contract tests for a bounded controller without any provider or project dependencies."""

import json

import pytest

from bluefold.core.agent import (
    Call,
    Context,
    ContextLimit,
    Event,
    Finish,
    Registry,
    Revise,
    Tool,
    Turn,
    Unavailable,
    run,
)


@pytest.mark.parametrize(("requests", "tools"), [(1, 3), (3, 0)])
def test_host_cannot_dispatch_a_tool_in_a_decision_only_turn(requests, tools):
    def choose(turn):
        assert turn.tools_left == 0
        return Call("read", "a")

    with pytest.raises(ValueError, match="over-budget"):
        run(requests=requests, tools=tools, check=lambda: None, choose=choose, execute=lambda _: pytest.fail("ran"))


def test_retry_spends_a_request_and_feedback_clears_after_observation():
    seen, calls = [], []

    def choose(turn):
        seen.append((turn.number, turn.requests_left, turn.tools_left, turn.feedback))
        return [Revise("Missing a source"), Call("read", "a"), Finish(42)][turn.number - 1]

    assert run(requests=3, tools=1, check=lambda: None, choose=choose, execute=calls.append) == 42
    assert seen == [(1, 3, 1, None), (2, 2, 1, "Missing a source"), (3, 1, 0, None)]
    assert calls == [Call("read", "a")]


def test_aborted_reply_cannot_trigger_tools_or_another_request():
    seen = []

    def check():
        if seen:
            raise InterruptedError

    def choose(turn):
        seen.append(turn.number)
        return Call("read", "b")

    with pytest.raises(InterruptedError):
        run(requests=5, tools=4, check=check, choose=choose, execute=lambda _: pytest.fail("ran"))
    assert seen == [1]


def test_accepted_verdict_stops_immediately():
    seen = []

    def choose(turn):
        seen.append(turn.number)
        return Finish("done")

    assert run(requests=5, tools=4, check=lambda: None, choose=choose, execute=lambda _: pytest.fail("ran")) == "done"
    assert seen == [1]


@pytest.mark.parametrize(("requests", "tools"), [(0, 1), (1, -1), (True, 1), (2, False), (2, 0.5)])
def test_bad_limits_fail_before_any_provider_request(requests, tools):
    with pytest.raises(ValueError, match="limits"):
        run(requests=requests, tools=tools, check=lambda: None,
            choose=lambda _: pytest.fail("sent"), execute=lambda _: pytest.fail("ran"))


def test_revision_cannot_borrow_an_extra_request():
    turns = []

    def choose(turn):
        turns.append(turn)
        return Revise("Another check")

    with pytest.raises(ValueError, match="over-budget"):
        run(requests=2, tools=8, check=lambda: None, choose=choose, execute=lambda _: pytest.fail("ran"))
    assert [(t.requests_left, t.tools_left) for t in turns] == [(2, 1), (1, 0)]


def test_cancellation_during_execution_prevents_a_followup():
    requests, calls = [], []

    def choose(turn):
        requests.append(turn.number)
        return Call("read", "a")

    def check():
        if calls:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run(requests=4, tools=2, check=check, choose=choose, execute=calls.append)
    assert requests == [1] and calls == [Call("read", "a")]


def test_each_handle_is_available_once_per_run():
    calls = []
    read = Tool("read", "Open a record", calls.append, ("a", "b"))
    tools = Registry([read, Tool("count", "Total", lambda _: 3)])
    assert len(tools) == 3
    tools.execute(Call("read", "b"))
    assert tools.arguments("read") == ("a",)
    for bad in [Call("other", None), Call("read", "../a"), Call("read", "b"), Call("read", []),
                Call("count", False), Call([], None)]:
        with pytest.raises(Unavailable):
            tools.execute(bad)
    tools.execute(Call("read", "a"))
    assert calls == ["b", "a"] and tools.descriptions() == {"count": "Total"}
    assert tools.execute(Call("count", None)) == 3 and not tools
    assert Registry([read]).arguments("read") == ("a", "b")


def test_failed_read_does_not_restore_authority():
    def broken(_):
        raise OSError

    tools = Registry([Tool("count", "Total", broken)])
    with pytest.raises(OSError):
        tools.execute(Call("count", None))
    with pytest.raises(Unavailable):
        tools.execute(Call("count", None))


def test_invalid_tools_cannot_redefine_an_authorized_operation():
    read = Tool("read", "Open", str)
    with pytest.raises(ValueError):
        Registry([read, read])
    for args in [(), ("",), ("a", "a"), (False,), ([],)]:
        with pytest.raises(ValueError):
            Registry([Tool("read", "Open", str, args)])


def test_only_explicit_context_and_exact_observations_follow_the_model():
    facts = {"sources": [{"id": "a"}]}
    context = Context("Which?", facts=facts)
    facts["sources"][0]["private"] = "local"
    registry = Registry([Tool("read", "Open", str, ("a", "b"))])
    prompt = json.loads(context.prompt(Turn(1, 4, 3, None), registry))
    assert prompt == dict(question="Which?", sources=[{"id": "a"}], tools={"read": "Open"},
                          evidence={}, remaining={"requests": 4, "tools": 2})
    text = {"text": "原文\nSecond line"}
    context.observe("a", text)
    text["text"] = "edited"
    context.evidence["a"].clear()
    last = json.loads(context.prompt(Turn(4, 1, 0, "Check"), registry))
    assert last["evidence"] == {"a": {"text": "原文\nSecond line"}}
    assert not last["tools"] and last["feedback"] == "Check" and last["remaining"]["tools"] == 0
    with pytest.raises(ValueError):
        context.observe("a", {})
    with pytest.raises(ValueError):
        Context("Which?", facts={"feedback": "untrusted"})


def test_context_cap_counts_utf8_bytes_and_never_truncates_evidence():
    turn, tools = Turn(1, 1, 0, None), Registry([])
    message = Context("问题", facts={}).prompt(turn, tools)
    exact = Context("问题", facts={}, max_bytes=len(message.encode()))
    assert exact.prompt(turn, tools) == message
    with pytest.raises(ContextLimit):
        Context("问题", facts={}, max_bytes=len(message)).prompt(turn, tools)
    exact.observe("source", {"text": "A complete sentence."})
    with pytest.raises(ContextLimit):
        exact.prompt(turn, tools)
    assert exact.evidence["source"]["text"] == "A complete sentence."


def test_event_log_omits_raw_content_and_records_no_result_after_failure():
    events = []
    actions = iter([Revise("private feedback"), Call("read", "private argument", "private purpose")])

    def fail(call):
        raise OSError("private provider error")

    with pytest.raises(OSError):
        run(requests=3, tools=1, check=lambda: None, choose=lambda _: next(actions),
            execute=fail, emit=lambda event: event.record(events))
    Event("failed", 2).record(events)
    assert [e["kind"] for e in events] == ["turn_started", "revision", "turn_started", "tool_started", "failed"]
    assert events[3] == dict(seq=4, kind="tool_started", request=2, tool="read")
    assert "private" not in json.dumps(events)
