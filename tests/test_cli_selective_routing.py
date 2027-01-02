"""Exercise the CLI routing adapter with no GPU or access to the final check."""

import pytest

from examples.improvement import cli_routing as study
from yoomi import routing


def test_fast_path_and_reranker_share_one_shortlist(monkeypatch):
    class Model:
        def scores(self, text):
            return {"a": 1, "b": 0, "c": 0, "d": 0}

    monkeypatch.setattr(study.research_text, "train", lambda *_: Model())
    monkeypatch.setattr(
        study.cli, "_catalog", lambda: lambda text: "d" if text == "route" else "a"
    )
    training = [dict(input=x, expected=x) for x in "abcd"]
    calls = []

    def score(query, docs):
        calls.append((query, docs))
        return [0, 0, 1, 2]

    fast, slow = study.predictors(training, lambda text: {"response": "a"}, score)
    policy = dict(
        schema="yoomi-rerank-gate-v1",
        signals=sorted(fast("test").signals),
        match="all",
        tests=[dict(signal="catalogAgrees", op="<=", threshold=0.5)],
    )
    predict = routing.bind(policy, fast, slow)
    assert predict("skip") == dict(response="a", called=False, cost=0)
    assert not calls
    assert predict("route") == dict(response="d", called=True, cost=4)
    assert len(calls) == 1 and len(calls[0][1]) == 4


def test_paired_timings_require_live_answer_and_cost_parity():
    row = dict(id="q", input="x", expected="a", fast="a", reranked="b", cost=3)
    for answer, cost in [("a", 3), ("b", 4)]:

        def wrong(text, a=answer, c=cost):
            return dict(called=True, response=a, cost=c)

        with pytest.raises(ValueError, match="changed"):
            study._measure([row], wrong, {"q": row})


def test_gain_evidence_excludes_each_command_example_exactly_once():
    rows = [dict(id=f"{k}{i}", expected=k) for i in range(6) for k in ("a", "b", "c")]
    held_ids = []
    for train, held in study.cli_gain.folds(rows):
        assert len(train) == 15 and len(held) == 3
        assert {r["expected"] for r in held} == {"a", "b", "c"}
        assert not any(r in train for r in held)
        held_ids.extend(r["id"] for r in held)
    assert sorted(held_ids) == sorted(r["id"] for r in rows)
    with pytest.raises(ValueError, match="six"):
        list(study.cli_gain.folds(rows[1:]))


def test_gain_signals_need_only_fast_predictions_and_training():
    training = [
        dict(input=text, expected=label)
        for text, label in [
            ("find an order", "orders"),
            ("check an order", "orders"),
            ("reset my password", "access"),
            ("change my password", "access"),
        ]
    ]
    base = study.text_trainer.train(training, {})
    signals = study.cli_gain.signals_for(training, base)
    query = "check an order"
    answer = base(query)["response"]
    agreed = signals(query, answer, [answer, "access"], answer, 0.5)
    other = signals(query, answer, ["access", answer], "access", 0.5)
    assert agreed["agreement"] == 2 and other["agreement"] == 0
    assert agreed["wordLead"] == other["wordLead"] > 0
    assert agreed["jointLead"] == 0.5 * agreed["wordLead"]
    assert other["jointLead"] == 0
    assert agreed["similarity"] == other["similarity"]


def test_live_check_matches_calls_even_when_both_labels_are_equal():
    row = dict(id="x", input="q", expected="a", fast="a", reranked="a", cost=3)
    with pytest.raises(ValueError, match="Live call"):
        study._measure(
            [row],
            lambda _: dict(response="a", called=False, cost=0),
            {"x": row},
            decisions={"x": {"call": True}},
        )


def test_cli_scores_proposed_change_against_fast_answer_in_one_call():
    choices = ["old", "second", "winner"]
    documents = {label: label for label in choices}
    calls = []

    def score(query, docs):
        calls.append(docs)
        return [1.5, 2.0, 2.125]

    answer, advantage = study.cli._winner("query", choices, documents, score)
    assert calls == [choices]
    assert answer == "winner" and advantage == 0.625
    assert study.cli._winner("query", choices, documents, lambda *_: [2, 2, 0]) == (
        "old",
        0,
    )


def test_live_verification_rejects_a_mismatch_even_when_call_and_cost_match():
    row = dict(
        id="q",
        input="query",
        expected="a",
        fast="a",
        reranked="b",
        cost=3,
        advantage=0.25,
    )
    rejected = dict(response="a", called=True, cost=3, verification="rejected")
    reading, _ = study._measure([row], lambda _: rejected, {"q": row}, threshold=0.5)
    assert reading["calls"] == 1 and reading["pairs"] == 3
    with pytest.raises(ValueError, match="verification"):
        study._measure([row], lambda _: rejected, {"q": row}, threshold=0.25)


@pytest.mark.parametrize("top,runner_up,lead", [(0, 0, 0), (3, 2, 0.2), (1, -1, 1)])
def test_confidence_uses_the_ridge_gap_before_reranking(
    monkeypatch, top, runner_up, lead
):
    class Ridge:
        def scores(self, text):
            return {"a": top, "b": runner_up, "c": -2}

    monkeypatch.setattr(study.research_text, "train", lambda *_: Ridge())
    monkeypatch.setattr(study.cli, "_catalog", lambda: lambda _: "b")
    monkeypatch.setattr(
        study.cli_gain,
        "signals_for",
        lambda *_: lambda *args: {"agreement": int(args[1] == args[2][0])},
    )
    training = [dict(input=x, expected=x) for x in "abc"]
    fast, _ = study.predictors(
        training, lambda _: {"response": "c"}, pytest.fail, gain=True, reliability=True
    )
    # Even under disagreement the margin measures ridge ambiguity. Agreement
    # remains a distinct signal, and no proposed answer or score is needed.
    quick = fast("different")
    assert quick.confidence == lead and quick.signals == {"agreement": 0}
    _, rows = study._measure(
        [dict(id="q", input="different", expected="a")],
        lambda _: (quick, routing.Reranked("a", 7)),
        record_candidates=True,
    )
    assert rows[0]["confidence"] == lead and rows[0]["advantage"] == 7
    assert rows[0]["candidates"] == ["c", "a", "b"]


def test_cli_reliability_requires_gain_before_training():
    with pytest.raises(ValueError, match="gain"):
        study.study(pytest.fail, reliability=True)


def test_recall_records_two_lists_with_the_live_catalog_and_scores_each_once(
    monkeypatch,
):
    class Ridge:
        def scores(self, _):
            return dict(a=5, b=4, c=3, d=2, e=1, f=0, g=-1)

    monkeypatch.setattr(study.research_text, "train", lambda *_: Ridge())
    monkeypatch.setattr(study.cli, "_catalog", lambda: lambda _: "d")
    calls = []

    def score(_, docs):
        calls.append([doc.splitlines()[0] for doc in docs])
        return list(range(len(docs)))

    fast, slow = study.predictors(
        [dict(input=x, expected=x) for x in "abcdefg"],
        lambda _: {"response": "g"},
        score,
        verify=True,
        recall=True,
    )
    quick = fast("query")
    assert not calls
    assert quick.context == ["g", "a", "b", "d"]
    assert quick.expansion == routing.Expansion(6, ["g", "a", "b", "d", "c", "e"])
    timing, [pair] = study._record(
        [dict(id="q", input="query", expected="e")], fast, slow, True, False
    )
    assert len(calls) == 2 and calls[1][:4] == calls[0]
    assert pair["reranked"] == "d" and pair["required"] is False
    assert pair["candidates"] == quick.context and timing["pairs"] == 4
    assert pair["expanded"] == dict(
        candidates=quick.expansion.context, cost=6, reranked="e", advantage=5
    )
    result = dict(
        called=True, response="e", cost=6, verification="accepted", expanded=True
    )
    decisions = {"q": {"call": True, "expand": True}}
    measurement, _ = study._measure(
        [pair], lambda _: result, {"q": pair}, threshold=4, decisions=decisions
    )
    assert measurement["pairs"] == 6 and measurement["calls"] == 1
    decisions["q"]["expand"] = False
    with pytest.raises(ValueError, match="shortlist"):
        study._measure(
            [pair], lambda _: result, {"q": pair}, threshold=4, decisions=decisions
        )
