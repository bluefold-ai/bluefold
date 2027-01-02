"""Contract tests for a bounded controller without any provider or project dependencies."""

import pytest

from bluefold.core.agent import Call, Finish, Revise, run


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
