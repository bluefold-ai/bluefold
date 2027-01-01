"""Teacher generation only uses historical errors. Replay never needs a model."""

import json
from contextlib import nullcontext

import pytest

from examples.improvement import cli_teach44 as teach

_HISTORY = [
    ("Summarize local event logs", "log", "curves"),
    ("Inspect my external log data", "log", "curves"),
    ("Export metrics to a chart", "curves", "curves"),
    ("Launch a job", "run", "watch"),
]
_FIELDS = [
    "Distinguish existing logs from new event output.",
    "Which metrics are in these logs?",
    "Plot the training results on a chart.",
    "I have archived traces to inspect.",
    "Turn my measurements into an event file.",
    "Read events recorded after midnight.",
    "Write chart data from my last job.",
]


def test_requires_repeated_errors_and_selects_most_common_rival():
    extra = [("Get the saved transitions", "log", "run")]
    (lesson,) = teach._mine(_HISTORY + extra, teach._catalog())
    assert (lesson["target"], lesson["rival"], lesson["failures"]) == (
        "log",
        "curves",
        3,
    )
    assert lesson["data"]["typicalB"] == [_HISTORY[2][0]]
    assert lesson["data"]["otherA"] == [extra[0][0]]
    assert not teach._mine(_HISTORY[:1] * 2, teach._catalog())


@pytest.fixture
def measured(monkeypatch):
    # A pair must survive both orders. The last pair is ambiguous.
    votes = iter("ABABCBBABABA")

    def request(self, payload):
        if payload["n_predict"] == 1:
            answer = next(votes)
            assert _FIELDS[0] not in payload["prompt"]
        else:
            answer = json.dumps(_FIELDS)
            assert _HISTORY[0][0] in payload["prompt"]
            assert _HISTORY[-1][0] not in payload["prompt"]
        return dict(
            answer=answer,
            inputTokens=100,
            outputTokens=1,
            computedTokens=80,
            seconds=0.4,
        )

    monkeypatch.setattr(teach, "_history", lambda _: _HISTORY)
    monkeypatch.setattr(
        teach.review, "local_server", lambda *_: nullcontext((1, "unused"))
    )
    monkeypatch.setattr(teach.lm.Local, "_request", request)
    monkeypatch.setattr(
        teach, "training_cases", lambda **_: dict(training=[dict(input=_FIELDS[3])])
    )
    monkeypatch.setattr(teach.cli_ledger43, "panels", lambda: {})
    raw = teach.collect(None, None, None)
    data = teach.audit(None, None, None, raw)
    monkeypatch.setattr(teach.lm.Local, "_request", None)
    return json.loads(json.dumps(data))


def test_require_swapped_agreement_and_no_duplicate_in_either_half(measured):
    assert len(measured["audit"]) == 12
    assert teach.verify(None, measured) == [
        dict(input=_FIELDS[1], expected="log"),
        dict(input=_FIELDS[2], expected="curves"),
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "label",
        "source",
        "prompt",
        "truncated",
        "extra",
        "cost",
        "marker",
        "missing",
        "vote",
    ],
)
def test_replay_rejects_tampering(measured, fault):
    record = measured["generation"]["calls"][0]
    if fault == "label":
        measured["examples"][0]["expected"] = "run"
    elif fault == "source":
        record["lesson"]["target"] = "run"
    elif fault == "prompt":
        record["digest"] = "changed"
    elif fault == "truncated":
        record["answer"] = json.dumps(_FIELDS[1:])
    elif fault == "extra":
        measured["audit"].append(measured["audit"][0])
    elif fault == "cost":
        record["seconds"] = 0
    elif fault == "marker":
        record["answer"] = json.dumps([*_FIELDS[:-1], "<|im_start|>"])
    elif fault == "missing":
        measured["audit"].pop()
    elif fault == "vote":
        measured["audit"][6]["answer"] = "A"
    measured["digest"] = teach._digest(
        {k: v for k, v in measured.items() if k != "digest"}
    )
    with pytest.raises(ValueError):
        teach.verify(None, measured)
