"""Development-only bottleneck probes and the follow-up research boundary."""

import json

import pytest

from bluefold import api, home_stream, papers
from bluefold.engine import Problem
from yoomi import classifier_diagnosis as diagnosis
from yoomi.generalization import cross_validate
from yoomi.research_planner import plan

from .test_local_classifier import suite


def examples():
    return [
        dict(
            id=f"{source}-{label}",
            prompt=f"{label} {source}",
            expected=label,
            response="miss" if source == "a" and label == "rail" else label,
        )
        for source in "abcd"
        for label in ("rail", "bus")
    ]


def group(case):
    return case.split("-")[0]


def first_word(prompt):
    return prompt.split()[0]


def miss(_):
    return lambda prompt: "miss"


def test_probes_share_selection_folds_and_have_disjoint_halves():
    rows = examples()
    seed = (("train ticket", "rail"), ("bus ticket", "bus"))
    fits = []

    def record(pairs):
        tested = []
        fits.append((pairs, tested))

        def predict(prompt):
            tested.append(prompt)
            return first_word(prompt)

        return predict

    result = diagnosis.diagnose(rows, group, record, record, seed=seed)
    selection = cross_validate(rows, group, dict(words=lambda pairs: first_word))
    assert len(fits) == 16
    assert [f["total"] for f in result["folds"]] == selection["sizes"] == [2] * 4
    for slot in range(4):
        held = [
            r["prompt"] for r in rows if selection["groups"][group(r["id"])] == slot
        ]
        train = tuple(
            (r["prompt"], r["expected"]) for r in rows if r["prompt"] not in held
        )
        seen = []
        for pairs, tested in fits[slot * 4 : slot * 4 + 4]:
            assert tested == held
            assert pairs[: len(seed)] == seed
            seen.append(pairs[len(seed) :])
        a, b, reference, alternative = seen
        assert reference == alternative == train
        assert len(a) == len(b) == 3
        assert set(a).isdisjoint(b) and set(a + b) == set(train)
    assert result["cases"][0]["support"] == 4


def test_reject_leakage_and_bad_predictions_before_making_recommendations():
    rows = examples()
    with pytest.raises(Problem, match="seed"):
        diagnosis.diagnose(rows, group, miss, miss, seed=[("Rail A!", "bus")])
    with pytest.raises(Problem, match="separate"):
        diagnosis.diagnose(rows[:-2], group, miss, miss)
    with pytest.raises(Problem, match="distinct"):
        diagnosis.diagnose(rows + [dict(rows[0], prompt="Rail A!")], group, miss, miss)
    with pytest.raises(Problem, match="short prediction"):
        diagnosis.diagnose(
            rows, group, miss, lambda pairs: lambda prompt: "invalid label"
        )


def test_data_and_feature_gains_need_consistency_across_folds():
    def needs_data(pairs):
        return first_word if len(pairs) == 6 else miss(pairs)

    data = diagnosis.diagnose(examples(), group, needs_data, needs_data)
    assert data["focus"] == "coverage" and data["probes"]["dataWins"] == 4
    assert data["cases"][0]["probes"] == dict(
        halfA=False, halfB=False, reference=True, alternative=True
    )
    features = diagnosis.diagnose(examples(), group, miss, lambda pairs: first_word)
    assert (
        features["focus"] == "representation" and features["probes"]["featureWins"] == 4
    )

    def two_folds(pairs):
        return lambda prompt: first_word(prompt) if prompt[-1] in "ab" else "miss"

    mixed = diagnosis.diagnose(examples(), group, miss, two_folds)
    assert mixed["probes"]["alternative"] == 4 and mixed["probes"]["featureWins"] == 2
    assert mixed["focus"] == "inconclusive"


def test_near_matches_must_come_from_training_and_do_not_relabel():
    rows = examples()
    rows[0]["prompt"] = "show my old red ticket"
    rows[1]["prompt"] = (
        "show my red old ticket"  # perfect token overlap in the test fold
    )
    rows[3]["prompt"] = "show my old red ticket now"
    result = diagnosis.diagnose(rows, group, miss, miss)
    assert result["focus"] == "ambiguity" and result["ambiguous"] == 1
    (case,) = result["cases"]
    assert case["nearest"] == "b-bus" and case["overlap"] == 0.833
    assert case["expected"] == rows[0]["expected"] == "rail"
    assert "ticket" not in json.dumps(result)
    rows[0].update(prompt="unique request", expected="rare")
    sparse = diagnosis.diagnose(rows, group, miss, miss)
    assert sparse["focus"] == "coverage" and sparse["sparse"] == 1
    assert sparse["cases"][0]["support"] == 0


def test_only_blocked_desktop_training_probes_development(place, monkeypatch):
    suite(place)
    original = diagnosis.diagnose
    calls = []

    def inspect(rows, *args, **kwargs):
        calls.append([r["id"] for r in rows])
        return original(rows, *args, **kwargs)

    monkeypatch.setattr(diagnosis, "diagnose", inspect)
    run = api.train_agent_classifier
    success = run(place, "dev", "test", max_ms=100)
    assert success["decision"] == "review" and "bottleneck" not in success and not calls
    frames = []
    with home_stream.window(frames.append):
        blocked = run(place, "dev", "reversed", max_ms=100)
        exhausted = run(place, "dev", "test", trials=1, max_ms=0.000001)
    assert blocked["decision"] == "blocked" and exhausted["decision"] == "keep_baseline"
    result = blocked["bottleneck"]
    assert result == exhausted["bottleneck"]
    assert calls == [list("abcdef")] * 2
    assert [c["id"] for c in result["cases"]] == ["b"]
    for prompt in ("train ticket", "train stop"):
        assert prompt not in json.dumps([frames, result])
    prior = dict(
        blocked, bottleneck=dict(focus="coverage", next="PRIVATE", cases=["PRIVATE"])
    )
    research = run(place, "dev", "reversed", research=True, previous=prior, max_ms=100)
    assert "coverage" in research["research"]["plan"]["signals"]
    assert "PRIVATE" not in json.dumps(research)
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("focus", "first"), [("coverage", "char_ngrams"), ("ambiguity", "word_ngrams")]
)
def test_diagnostic_category_can_rank_but_cannot_supply_search_material(
    monkeypatch, focus, first
):
    queries = []

    def search(query):
        queries.append(query)
        return []

    monkeypatch.setattr(papers, "search", search)
    source = dict(
        title="Paired methods",
        url="https://example.org/methods",
        abstract="Word n-grams and character n-grams for text classification.",
    )
    prior = dict(decision="keep_baseline", history=[dict(lost=0)])
    baseline = plan([prior], [source])
    detail = dict(focus=focus, queries=["PRIVATE"], cases=[dict(prompt="PRIVATE")])
    result = plan([dict(prior, bottleneck=detail)], [source], public=True)
    assert queries == baseline["queries"]
    assert "PRIVATE" not in json.dumps(result)
    assert result["proposals"][0]["method"] == first
    assert focus in result["proposals"][0]["addresses"]
    assert plan([dict(prior, bottleneck=dict(focus="PRIVATE"))], [source]) == baseline


def test_category_alone_cannot_authorize_a_search(monkeypatch):
    monkeypatch.setattr(
        papers, "search", lambda query: pytest.fail("unexpected lookup")
    )
    for decision in ("blocked", "keep_baseline", "review"):
        prior = dict(decision=decision, bottleneck=dict(focus="coverage"))
        assert plan([prior], public=True)["status"] == "stopped"
