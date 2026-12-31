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
