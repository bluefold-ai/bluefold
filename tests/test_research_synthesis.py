"""Offline proposal and experiment checks on tiny numerical views."""

import hashlib
import json

import pytest

from bluefold.engine import Problem
from yoomi import research_synthesis as study


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected lookup or experiment")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(study.research_ideas.papers, "search", unexpected)
    monkeypatch.setattr(study.research_ideas, "_library", unexpected)
    monkeypatch.setattr(study.paper_sources, "_read", unexpected)


@pytest.fixture
def stalled():
    return dict(
        action="escalate",
        uncovered=["PRIVATE-case"],
        limitsMissed=[],
        layers=["model"],
        evidence=dict(absent=["PRIVATE-case"], ranking=[]),
        total=8,
        correct=7,
        ceiling=7,
        staleRounds=4,
    )


def recipe(**changes):
    spec = dict(
        weights=[1, 0, 0, 0], agree=[], scope="all", hypothesis="Check prototypes."
    )
    return {**spec, **changes}


def row(gap=0.75, nearest=1.0, called=True):
    return [0, [[0, gap], [0, nearest], [1, 0], [0, 1]], [0], called]


def test_no_program_when_improving_or_resource_bound(stalled):
    for action in ("continue", "stop"):
        result = study.discover(dict(stalled, action=action), public=True)
        assert result == dict(status=action, proposals=[], sources=[])
    for change in (dict(uncovered=[]), dict(limitsMissed=["p95Ms"])):
        diagnosis = dict(stalled, layers=["systems"], **change)
        evidence = study.discover(diagnosis)
        assert evidence["status"] == "plan_only"
        assert evidence["proposals"][0]["method"] == "profile"
        assert study.design(diagnosis, evidence, generate=unexpected) == []


def test_only_fixed_search_terms_leave_host(monkeypatch, stalled):
    queries, repos = [], []

    def search(query):
        queries.append(query)
        return [
            dict(
                title="Sentence encoders for intent detection",
                abstract="Sentence encoders for classification. PRIVATE abstract.",
                url="https://example.org/encoder",
            )
        ]

    def repository(url):
        repos.append(url)
        return json.dumps(
            dict(items=[dict(full_name="FlagOpen/FlagEmbedding", archived=False)])
        )

    monkeypatch.setattr(study.research_ideas.papers, "search", search)
    monkeypatch.setattr(study.paper_sources, "_read", repository)
    result = study.discover(stalled, public=True)
    assert queries == ["sentence encoders intent", "hybrid retrieval"]
    assert repos == [
        "https://api.github.com/search/repositories?q=FlagEmbedding+in:name+org:FlagOpen&per_page=1"
    ]
    assert result["status"] == "design"
    assert {s["origin"] for s in result["sources"]} == {"bundled", "public", "github"}
    assert "PRIVATE" not in json.dumps(result)


def test_failed_lookup_preserves_offline_evidence(monkeypatch, stalled):
    def unavailable(_):
        raise OSError("PRIVATE server")

    bundled = study.discover(stalled)
    monkeypatch.setattr(study.research_ideas.papers, "search", unavailable)
    monkeypatch.setattr(study.paper_sources, "_read", unavailable)
    result = study.discover(stalled, public=True)
    assert result["sources"] == bundled["sources"]
    assert len(result["warnings"]) == 2
    assert "PRIVATE" not in json.dumps(result)


def test_label_descriptions_use_bounded_batches_and_exact_keys():
    catalog = {str(i): f"help {i}" for i in range(11)}
    examples = {k: ["a", "b", "c", "EXCLUDED"] for k in catalog}
    batches = []

    def generate(prompt):
        batch = json.loads(prompt.splitlines()[-1])
        assert all(v == [catalog[k], "a", "b", "c"] for k, v in batch.items())
        batches.append(len(batch))
        return "```json\n" + json.dumps({k: f"intent {k}" for k in batch}) + "\n```"

    result = study.describe(catalog, examples, generate)
    assert batches == [10, 1]
    assert result == {k: f"intent {k}" for k in catalog}
    for response in (
        '{"wrong":"description"}',
        '{"x":" "}',
        '{"x":false}',
        "x" * 16001,
    ):
        with pytest.raises(Problem):
            study.describe({"x": "help"}, {"x": []}, lambda _, r=response: r)


def test_planner_can_only_propose_bounded_numeric_recipes(stalled):
    evidence = study.discover(stalled)
    proposed = recipe(weights=[2, 3, 4, 1], agree=[3, 1], scope="missing")

    def generate(prompt):
        assert "PRIVATE" not in prompt
        context = json.loads(prompt.splitlines()[-1])
        assert context["failures"] == {"absent": 1, "ranking": 0}
        return json.dumps(
            [
                proposed,
                dict(proposed, agree=[1, 3]),
                recipe(source="untrusted"),
                recipe(weights=[True, 0, 0, 0]),
                recipe(agree=[0, 0]),
                recipe(scope="exec(...)"),
            ]
        )

    ideas = study.design(stalled, evidence, generate=generate, budget=10)
    assert len(ideas) == 10
    assert [i["origin"] for i in ideas] == ["control"] * 4 + ["planner"] + [
        "composition"
    ] * 5
    assert ideas[4]["recipe"] == dict(proposed, agree=[1, 3])
    assert ideas[5]["recipe"]["scope"] == "missing"
    assert evidence["planner"] == dict(proposed=6, invalid=4)
    assert len(study.design(stalled, evidence, budget=2, generate=unexpected)) == 2
    for budget in (0, True, 33):
        with pytest.raises(Problem):
            study.design(stalled, evidence, budget=budget)
    for draft in ("source code", "[]", "{}"):
        with pytest.raises(Problem):
            study.design(stalled, evidence, generate=lambda _, d=draft: d)


def test_fit_protects_passes_before_breaking_ties_by_separation(monkeypatch):
    rows = [row(), row(0.25, 0.125)]
    offers = iter(([[1, 0.75], [1, 0.25]], [[1, 1.0], [1, 0.125]]))

    def worker(code, packet):
        assert packet == {"rows": rows}
        assert "PRIVATE" not in code
        return {"offers": next(offers)}

    monkeypatch.setattr(study.research_worker, "_run", worker)
    designs = [
        dict(recipe=recipe(hypothesis="PRIVATE text")),
        dict(recipe=recipe(weights=[0, 1, 0, 0])),
    ]
    report = study.fit(designs, rows, [1, 0])
    assert report["decision"] == "needs_validation" and report["selected"] == 1
    assert report["baseline"] == 1
    first, best = report["trials"]
    assert first["floor"] == 0.5 and best["floor"] == 0.5625
    assert best["rawLosses"] == best["rawFixes"] == 1
    assert best["fixed"] == [0] and best["regressed"] == []
    assert best["sha256"] == hashlib.sha256(best["source"].encode()).hexdigest()
    monkeypatch.setattr(study.research_worker, "_run", unexpected)
    saved = dict(best, source="raise RuntimeError()")
    assert [study.predict(saved, r) for r in rows] == [1, 0]
    assert study.predict(saved, row(nearest=best["floor"])) == 0
    for invalid in (dict(best, eligible=False), dict(best, floor=float("nan"))):
        with pytest.raises(Problem):
            study.predict(invalid, rows[0])


def test_equal_gain_and_loss_margin_cannot_qualify(monkeypatch):
    monkeypatch.setattr(
        study.research_worker, "_run", lambda *_: {"offers": [[1, 0.75]] * 2}
    )
    result = study.fit([dict(recipe=recipe())], [row(), row()], [0, 1])
    assert result["selected"] is None and result["decision"] == "keep_baseline"
    assert result["trials"][0]["fixed"] == []


def test_bad_data_or_recipe_stops_before_worker(monkeypatch):
    monkeypatch.setattr(study.research_worker, "_run", unexpected)
    with pytest.raises(Problem):
        study.fit([dict(recipe=recipe(), source="untrusted")], [row()], [1])
    for invalid in (
        recipe(weights=[0] * 4),
        recipe(weights=[10, 0, 0, 0]),
        recipe(weights=["1", 0, 0, 0]),
        recipe(agree=[4]),
        recipe(scope="all or True"),
        recipe(code="ignored"),
    ):
        with pytest.raises(Problem):
            study.fit([dict(recipe=invalid)], [row()], [1])
    for sample, answer in (
        (None, 1),
        (row()[:3], 1),
        (row(float("nan")), 1),
        (row(1.1), 1),
        (row(called=1), 1),
        (row(), True),
        (row(), 2),
        ([0, [[0, 1]] * 3, [0], False], 1),
        ([0, [[0, 1]] * 3 + [[1]], [0], False], 1),
        ([0, row()[1], [1], False], 1),
    ):
        with pytest.raises(Problem):
            study.fit([dict(recipe=recipe())], [sample], [answer])


@pytest.mark.parametrize(
    "returned",
    [
        {},
        dict(offers=[[0, 0.0]], mask=[False]),
        # bool and int compare equal in Python but must not cross this boundary.
        dict(offers=[[True, 0.75]], mask=[1]),
    ],
)
def test_worker_disagreement_stops_selection(monkeypatch, returned):
    monkeypatch.setattr(study.research_worker, "_run", lambda *_: returned)
    with pytest.raises(Problem, match="differ"):
        study.fit([dict(recipe=recipe())], [row()], [1])
    with pytest.raises(Problem, match="differ"):
        study.refine([[0, 0, 1, False]], [0], {"alternate": [1]}, [1])


def test_refinement_preserves_passes_and_prefers_fewer_switches(monkeypatch):
    signals = [[0, 0, 1, False], [0, 0, 1, True], [0, 1, 1, False], [0, 1, 0, False]]
    masks = iter(["1111", "1101", "1011", "1001", "1000"])

    def worker(code, packet):
        assert packet == dict(signals=signals)
        assert "alternative" not in code
        return {"mask": [i == "1" for i in next(masks)]}

    monkeypatch.setattr(study.research_worker, "_run", worker)
    report = study.refine(signals, [0] * 4, {"alternative": [1, 1, 1, 0]}, [1, 0, 0, 0])
    assert report["trials"][0]["regressed"] == [1, 2]
    assert not report["trials"][0]["eligible"]
    winner = report["trials"][report["selected"]]
    assert winner["rule"] == "unsupported-challenge" and winner["switched"] == 1
    assert winner["fixed"] == [0] and winner["regressed"] == []


def test_misaligned_ranker_predictions_rejected(monkeypatch):
    monkeypatch.setattr(study.research_worker, "_run", unexpected)
    for signals, alternatives in (
        ([[0, 0, 1, 1]], {"a": [1]}),
        ([[0, 0, -1, True]], {"a": [1]}),
        ([[0, 0, 1, True]], {"a": []}),
        ([[0, 0, 1, True]], {"a": [True]}),
        ([[0, 0, 1, True]], {}),
    ):
        with pytest.raises(Problem):
            study.refine(signals, [0], alternatives, [1])


@pytest.mark.skipif(not study.research_worker.supported(), reason="macOS sandbox")
def test_generated_code_matches_interpreter_on_three_fractional_views():
    sample = [0, [[0, 0.1], [0, 0.2], [0, 0.3], [0, 0.1]], [0], True]
    proposals = [
        dict(recipe=recipe(scope=s, weights=[1, 1, 1, 0], agree=[0, 1]))
        for s in ("all", "missing", "bypass", "reviewed")
    ]
    result = study.fit(proposals, [sample], [1])
    assert [t["fixed"] for t in result["trials"]] == [[0], [0], [], [0]]
    assert result["selected"] == 0
