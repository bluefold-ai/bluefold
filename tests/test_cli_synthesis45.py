"""Replay structured proposal and swapped-order checks without local weights."""

import json

import pytest

from examples.improvement import cli_synthesis45 as s

PAIR = ("run", "watch")
STATE = ["My job has not started", "Training is in progress"]
GOAL = ["Start a new job", "Monitor a running job"]


def _record(axis="state", fields=STATE):
    return dict(
        digest=s._digest(s._payload(axis, PAIR)),
        answer=json.dumps(fields),
        inputTokens=128,
        computedTokens=64,
        outputTokens=45,
        seconds=1.0,
    )


@pytest.mark.parametrize("axis,fields", [("state", STATE), ("goal", GOAL)])
def test_slots_render_two_distinct_inputs(axis, fields):
    family = s._family(axis, PAIR, _record(axis, fields))
    assert set(family["fixed"]) == {"state", "goal", "object", "action"} - {axis}
    assert [c["label"] for c in family["choices"]] == list(PAIR)
    for choice in family["choices"]:
        row = {k: vals[0] for k, vals in family["fixed"].items()}
        row[axis] = choice["value"]
        text = family["template"].format(**row)
        assert text.count("Please") == text.count("so I can") == 1


def test_rejects_unsafe_or_ambiguous_slots():
    with pytest.raises(ValueError, match="slot"):
        s._family("state", PAIR, _record(fields=STATE[:-1] + ["{goal}"]))
    with pytest.raises(ValueError, match="record"):
        s._family("state", PAIR, _record() | dict(digest="different"))
    assert (
        s._family("state", PAIR, _record(fields=STATE[:-1] + ["open TensorBoard"]))
        is None
    )
    assert s._family("goal", PAIR, _record("goal", [GOAL[0], GOAL[0]])) is None


def test_swapped_vote_failure_rejects_entire_family(monkeypatch):
    monkeypatch.setattr(s, "_tasks", lambda _: [("state", PAIR)])

    class Judge:
        votes = iter("ABBB")

        def _call(self, system, text):
            return next(self.votes)

    assert s._audit([], [_record()], Judge()) == []


def test_cost_and_digest_checked_on_replay(tmp_path, monkeypatch):
    history = [("sample", "watch", "run")]
    monkeypatch.setattr(s, "_tasks", lambda _: [("state", PAIR)])
    monkeypatch.setattr(s.teacher, "_history", lambda _: history)
    answers = iter("ABBA")

    def response(self, payload):
        return dict(
            answer=next(answers),
            seconds=0.1,
            inputTokens=8,
            computedTokens=8,
            outputTokens=1,
        )

    monkeypatch.setattr(s.lm.Local, "_request", response)
    doc = s.audit(history, [_record()], object())
    assert s.verify(tmp_path, doc) == doc["families"]
    assert len(doc["audit"]) == 4
    doc["audit"][0]["seconds"] = 0
    with pytest.raises(ValueError, match="archive"):
        s.verify(tmp_path, doc)
