"""Local research recommendations and links to the current project's cases."""

import json
from collections import OrderedDict

import pytest

from bluefold import agents, api, blogs, paper_sources, papers, reading
from bluefold.engine import Problem
from bluefold.engine.files import home, write_json

from .test_agent_run import BAD, OK
from .test_reading_list import PAPER, post
from .test_research_questions import passage
from .test_studies import FIRST, paper, unexpected
from .test_traces import ref


@pytest.fixture(autouse=True)
def offline(place, monkeypatch):
    monkeypatch.setattr(papers, "_recent", OrderedDict())
    monkeypatch.setattr(agents, "ask", unexpected)
    monkeypatch.setattr(blogs, "_get", unexpected)
    monkeypatch.setattr(paper_sources, "_read", unexpected)


@pytest.fixture
def feed(monkeypatch):
    posts = [dict(post(n), title=title, topics=[]) for n, title in enumerate(
        ["Thermal battery design", "Thermal battery lifespan", "Reduce the retry count"], 1)]
    monkeypatch.setattr(blogs, "fetch", lambda: (posts, []))
    monkeypatch.setattr(paper_sources, "daily", lambda: [(PAPER, 3)])
    rows = api.refresh_reading_list()
    return {r["title"]: r["id"] for r in rows["papers"] + rows["posts"]}


def test_recommendations_follow_each_question_and_its_evidence(feed):
    question = api.save_research_question("Scaling laws for models")
    id = question["id"]
    initial = api.research_recommendations(id)
    assert set(initial) == {PAPER["id"]}
    assert initial[PAPER["id"]]["title"] == question["topic"]
    assert initial[PAPER["id"]]["vote"] == 0
    assert initial[PAPER["id"]]["score"] > 0
    retry_query = api.save_research_question("How can I reduce the retry count?")
    assert set(api.research_recommendations(retry_query["id"])) == {feed["Reduce the retry count"]}

    # A question can acquire a second area of interest through a quotation alone.
    anchor = papers._preview(dict(paper(FIRST), title="Storage cost", abstract="Thermal battery design."))
    clip = api.add_research_excerpt(id, passage(anchor))["excerpts"][0]
    papers._recent.clear()
    recommendations = api.research_recommendations(id)
    assert recommendations[feed["Thermal battery design"]]["title"] == anchor["title"]
    assert recommendations[feed["Thermal battery lifespan"]]["score"] > 0
    assert set(api.research_recommendations(retry_query["id"])) == {feed["Reduce the retry count"]}
    api.remove_research_excerpt(id, clip["id"])
    assert api.research_recommendations(id) == initial


def test_useful_exclude_and_undo_are_local_to_one_question(feed):
    a, b = [api.save_research_question("Thermal regulation for scaling models")["id"] for _ in range(2)]
    source, peer = feed["Thermal battery design"], feed["Thermal battery lifespan"]
    initial = api.research_recommendations(a)
    api.rate_research_source(a, source, 1)
    voted = api.research_recommendations(a)
    assert voted[source]["vote"] == 1 and voted[source]["score"] > initial[source]["score"]
    assert voted[peer]["score"] > initial[peer]["score"]
    api.rate_research_source(a, source, -1)
    excluded = api.research_recommendations(a)
    assert excluded[source]["vote"] == -1
    assert excluded.get(peer, {"score": 0})["score"] < initial[peer]["score"]
    assert api.research_recommendations(b) == initial
    assert not api.reading_view()["dismissed"] and not api.saved_posts()
    api.rate_research_source(a, source, 0)
    assert api.research_recommendations(a) == initial

    # The source can age out while a reader is reviewing it. Undo still works.
    api.rate_research_source(a, source, 1)
    kept = reading._kept()
    write_json(reading._list(), dict(kept, posts=[r for r in kept["posts"] if r["title"] != "Thermal battery design"]))
    assert api.research_recommendations(a)[peer]["title"] == "Thermal battery design"
    with pytest.raises(Problem, match="no longer"):
        api.rate_research_source(a, source, -1)
    api.rate_research_source(a, source, 0)
    assert api.research_recommendations(a) == api.research_recommendations(b)


def test_ratings_validation_and_question_removal(feed):
    id = api.save_research_question("Any paper?")["id"]
    for vote in (True, False, None, 2, -2, "1", 1.0):
        with pytest.raises(Problem):
            api.rate_research_source(id, PAPER["id"], vote)
    with pytest.raises(Problem):
        api.rate_research_source(id, [], 1)
    with pytest.raises(Problem):
        api.rate_research_source("0" * 32, PAPER["id"], 1)
    api.rate_research_source(id, PAPER["id"], 1)
    assert api.research_recommendations(id)[PAPER["id"]]["vote"] == 1
    api.remove_research_question(id)
    with pytest.raises(Problem):
        api.research_recommendations(id)
    with papers._store() as db:
        assert not db.execute("SELECT 1 FROM reading_feedback").fetchone()


def test_linked_case_is_project_scoped_and_tracks_revisions(place):
    a, b = place / "first", place / "second"
    question = api.save_research_question("How can we reduce false positives?")
    id = question["id"]
    assert api.research_cases(a, id) == [] and not a.exists()
    run = api.import_agent_run(a, "base", [dict(BAD, id="PRIVATE-1"), OK])
    base = api.trace(a, run["focus"])
    api.import_agent_run(b, "base", [BAD, OK])
    api.import_agent_run(a, "other", [dict(BAD, id="T3", response=BAD["expected"])])
    for _ in range(2):
        api.link_research_case(a, id, **ref(base))
    row, = api.research_cases(a, id)
    assert row == dict(**ref(base), name="PRIVATE-1", version="base", outcome="fail", example=False,
                       use="regression", plan=None, count=2, protected=["T2"])
    assert api.research_cases(b, id) == []
    assert api.research_question(id) == question
    store = (home() / "research.sqlite3").read_bytes()
    assert base["id"].encode() not in store and b"PRIVATE-1" not in store
    assert BAD["prompt"] not in json.dumps(row)
    with pytest.raises(Problem, match="no longer"):
        api.link_research_case(b, id, **ref(base))

    plan = api.plan_trace_change(a, **ref(base), kind="prompt", note="Check receipts.")
    with pytest.raises(Problem, match="changed"):
        api.link_research_case(a, id, **ref(base), linked=False)
    assert api.research_cases(a, id) == [dict(row, revision=plan["revision"], plan="prompt")]
    api.link_research_case(a, id, **ref(plan), linked=False)
    assert api.research_cases(a, id) == [] and api.trace(a, plan["id"])["changeKind"] == "prompt"
    api.link_research_case(a, id, **ref(plan))
    api.remove_trace(a, **ref(plan))
    assert api.research_cases(a, id) == [] and api.research_question(id) == question


def test_external_verdict_controls_failures_and_protected_passes(place):
    question = api.save_research_question("Do retries preserve correct outputs?")["id"]
    run = api.import_agent_run(place, "base", [dict(OK, verdict="fail"), dict(OK, id="T3", prompt="Another task"),
                                               dict(OK, id="T4", prompt="Unknown check", verdict="unknown")])
    base = api.trace(place, run["focus"])
    assert base["outcome"] == "pass" and base["verdict"] == "fail"
    api.link_research_case(place, question, **ref(base))
    row, = api.research_cases(place, question)
    assert row["outcome"] == "fail"
    assert row["count"] == 3 and row["protected"] == ["T3"]


def test_link_validation_and_deleted_question_leave_trace_alone(place):
    question = api.save_research_question("Investigate this failure")["id"]
    source = api.import_agent_run(place, "base", [BAD])["focus"]
    trace = api.trace(place, source)
    for patch in ({"revision": True}, {"id": []}, {"linked": 0}, {"revision": 7}):
        with pytest.raises(Problem):
            api.link_research_case(place, question, **dict(ref(trace), **patch))
    assert api.research_cases(place, question) == []
    api.link_research_case(place, question, **ref(trace))
    api.remove_research_question(question)
    with pytest.raises(Problem):
        api.research_cases(place, question)
    with pytest.raises(Problem):
        api.link_research_case(place, question, **ref(trace))
    assert api.trace(place, source) == trace
