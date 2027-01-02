"""A local reading method can seed an actual project plan, but never send a request."""

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import agents, api, blogs, paper_sources, papers
from bluefold.api import preview_reading_experiment as preview
from bluefold.api import save_reading_experiment as save
from bluefold.engine import Problem
from bluefold.engine.files import home

from .test_agent_run import BAD, OK
from .test_reading_list import post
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
def failure(place):
    run = api.import_agent_run(place, "v1", [BAD, OK])
    return api.trace(place, run["focus"])


def clip(quote="PUBLIC_METHOD checks for a receipt."):
    return passage(papers._preview(dict(paper(FIRST), abstract=quote)), offset=0, context="PRIVATE_CONTEXT")


def proposal(project, source, excerpt):
    draft = preview(project, **ref(source), excerpt=excerpt)
    return dict(**ref(source), excerpt=excerpt, **{k: draft[k] for k in ("stamp", "kind", "note", "target", "metric", "threshold")})


def test_passage_history_matches_the_occurrence_and_keeps_context_out(place, failure):
    excerpt = clip()
    assert api.reading_method_history(place, excerpt) == []
    saved = save(place, **proposal(place, failure, excerpt))
    again = dict(excerpt, quote=excerpt["quote"].replace(" ", "\n"), context="changed context")
    link, = api.reading_method_history(place, again)
    assert link["route"] == ["cycle", "verify", saved["id"]]
    assert "PUBLIC_METHOD" not in json.dumps(link) and "PRIVATE_CONTEXT" not in json.dumps(link)
    assert api.reading_method_history(place, dict(excerpt, offset=2)) == []
    assert api.reading_method_history(place / "other", excerpt) == []
    with pytest.raises(Problem):
        api.reading_method_history(place, dict(excerpt, title="Another source"))


def test_private_change_runs_through_normal_verification_and_history(place, failure):
    excerpt = clip()
    request = proposal(place, failure, excerpt)
    assert request["kind"] == "prompt" and "receipt" in request["note"]
    assert request["threshold"] == 100
    assert api.trace(place, failure["id"]) == failure
    plan = save(place, **request)
    assert not (home() / "research.sqlite3").exists()
    assert plan["changeReading"] == dict(stamp=request["stamp"], version="v1", count=2, protected=["T2"],
                                         passes=1, excerpt=dict(excerpt, context=""))
    assert "PRIVATE_CONTEXT" not in json.dumps(plan)
    row, = api.project_experiments(place)
    assert row["kind"] == "plan" and "Research linked" in row["subtitle"]
    assert "PUBLIC_METHOD" not in json.dumps(row)
    papers._recent.clear()
    edited = api.plan_trace_change(place, **ref(plan), kind="prompt", note="Check the receipt.", target="Pass both.", threshold=100)
    assert api.trace(place, failure["id"])["changeReading"] == plan["changeReading"]
    msg = api.prompt_preview(place, **ref(edited))["message"]
    assert "Check the receipt." in msg and "T2" not in msg and "PUBLIC_METHOD" not in msg
    assert api.traces(place / "other") == []
    candidate = api.import_agent_run(place, "v2", [dict(BAD, response=BAD["expected"]), OK])
    case = next(t for t in api.traces(place) if t["version"] == candidate["version"] and t["name"] == BAD["id"])
    score = api.agent_scorecard(place, "v1", "v2", plan_id=plan["id"])
    assert score["goal"]["status"] == "met" and score["fixed"] == 1
    assert "PUBLIC_METHOD" not in json.dumps([score, api.traces(place), api.project_experiments(place)])
    decision = api.record_iteration(place, **ref(edited), candidate_id=case["id"], candidate_revision=case["revision"],
                                    decision="keep", note="Confirmed.", stamp=score["stamp"])
    assert decision["reading"] == {k: v for k, v in plan["changeReading"].items() if k != "protected"}
    assert api.iterations(place) == [decision] and not api.iterations(place / "other")
    assert "changeReading" not in api.trace(place, failure["id"])
    assert "PUBLIC_METHOD" not in json.dumps([api.project_experiments(place), api.traces(place, include_decisions=True)])


@pytest.mark.parametrize("remove", [True, False])
def test_changing_the_saved_baseline_invalidates_the_goal(place, failure, remove):
    plan = save(place, **proposal(place, failure, clip()))
    other = next(row for row in api.traces(place) if row["id"] != failure["id"])
    candidate = [dict(BAD, response=BAD["expected"])]
    if remove:
        api.remove_trace(place, **ref(other))
    else:
        api.label_trace(place, **ref(other), use="regression", prompt="Revised", expected="OK", actual="OK")
        candidate.append(dict(OK, prompt="Revised", expected="OK", response="OK"))
    api.import_agent_run(place, "v2", candidate)
    card = api.agent_scorecard(place, "v1", "v2", plan_id=plan["id"])
    assert not card["excluded"] and card["after"]["pass"] == len(candidate)
    assert card["goal"]["status"] == "incomplete" and card["goal"]["reason"] == "stale"
    assert any("saved baseline changed" in reason for reason in card["evidence"]["reasons"])


def test_improving_a_different_failure_cannot_meet_the_reading_goal(place):
    api.import_agent_run(place, "v1", [BAD, dict(BAD, id="T3"), OK])
    failure = next(row for row in api.traces(place) if row["name"] == BAD["id"])
    plan = save(place, **proposal(place, failure, clip()))
    api.import_agent_run(place, "v2", [BAD, dict(BAD, id="T3", response=BAD["expected"]), OK])
    score = api.agent_scorecard(place, "v1", "v2", plan_id=plan["id"])
    goal = score["goal"]
    assert goal["value"] >= goal["threshold"] and score["fixed"] == 1 and not score["regressed"]
    assert goal["status"] == "missed" and goal["reason"] == "unresolved"
    assert "The selected case still fails." in score["evidence"]["reasons"]


@pytest.mark.parametrize(("text", "kind"), [
    ("Check the status before retrying.", "tools"),
    ("Rerank retrieved passages.", "context"),
    ("Use self-consistency voting.", "workflow"),
    ("Require verification first.", "prompt"),
    ("Only accept valid receipts.", "prompt"),
    ("Use NVFP4 for routed experts.", "model"),
])
def test_local_starters_use_selected_method_without_copying_the_quote(place, failure, text, kind):
    draft = preview(place, **ref(failure), excerpt=clip(text + " PRIVATE"))
    assert draft["methodMatched"] and draft["kind"] == kind
    assert "PRIVATE" not in json.dumps(draft)
    assert BAD["prompt"] not in draft["note"] and OK["prompt"] not in draft["note"]


def test_feed_without_library_and_non_regression_plan(place, failure, monkeypatch):
    monkeypatch.setattr(blogs, "fetch", lambda: ([dict(post(), summary="A new idea.")], []))
    monkeypatch.setattr(paper_sources, "daily", lambda: [])
    excerpt = passage(api.refresh_reading_list()["posts"][0])
    case = api.label_trace(place, **ref(failure), prompt="Private", expected="Yes", actual="No", use="none")
    draft = preview(place, **ref(case), excerpt=excerpt)
    assert not draft["methodMatched"] and draft["count"] == draft["passes"] == 1
    assert draft["threshold"] is None and "regression" in draft["target"]
    plan = save(place, **proposal(place, case, excerpt))
    assert plan["use"] == "none" and plan["changeReading"]["excerpt"] == excerpt
    assert not (home() / "research.sqlite3").exists()
    removed = api.plan_trace_change(place, **ref(plan), kind="", note="")
    assert "changeReading" not in removed


def test_independent_checks_and_scope(place):
    run = api.import_agent_run(place, "base", [dict(OK, verdict="fail"), dict(OK, id="x", verdict="unknown"),
                                               dict(OK, id="y")])
    api.import_agent_run(place, "other", [OK])
    failed = api.trace(place, run["focus"])
    draft = preview(place, **ref(failed), excerpt=clip())
    assert draft["count"] == 3 and draft["protected"] == ["y"]
    assert 100 / 3 < draft["threshold"] <= 200 / 3
    for row in api.traces(place):
        if row["id"] != failed["id"]:
            with pytest.raises(Problem, match="failed case"):
                preview(place, **ref(row), excerpt=clip())


def test_save_requires_unchanged_suite_source_selection_and_editable_fields(place, failure):
    request = proposal(place, failure, clip())
    for change in [dict(kind=""), dict(note=""), dict(target=""), dict(threshold=200), dict(metric="other"),
                   dict(excerpt=clip("Different.")), dict(excerpt=dict(request["excerpt"], offset=1)),
                   dict(revision=0), dict(stamp=None)]:
        with pytest.raises(Problem):
            save(place, **dict(request, **change))
    papers._recent.clear()
    with pytest.raises(Problem, match="source changed"):
        save(place, **request)
    clip()
    sibling = next(t for t in api.traces(place) if t["id"] != failure["id"])
    api.remove_trace(place, **ref(sibling))
    with pytest.raises(Problem, match="baseline changed"):
        save(place, **request)
    assert api.trace(place, failure["id"]) == failure


def test_deleted_pdf_blocks_save_even_while_abstract_remains_available(place, failure):
    item = papers._preview(paper(FIRST))
    api.save_papers([item["ref"]])
    papers.keep(papers.pdf(FIRST), b"local PDF")
    excerpt = passage(item, mode="pdf", page=3, quote="Check each result against a receipt.")
    request = proposal(place, failure, excerpt)
    papers.pdf(FIRST).unlink()
    with pytest.raises(Problem, match="source changed"):
        save(place, **request)
    assert "changeKind" not in api.trace(place, failure["id"])


def test_cannot_replace_a_competing_plan(place, failure):
    request = proposal(place, failure, clip())

    def attempt(index):
        try:
            return save(place, **dict(request, note=f"Change {index}"))
        except Problem:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        plan, = filter(None, pool.map(attempt, (1, 2)))
    with pytest.raises(Problem, match="already has a plan"):
        preview(place, **ref(plan), excerpt=clip())
    assert api.trace(place, plan["id"]) == plan
