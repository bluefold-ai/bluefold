"""Review exactly the current, local evidence without exporting private inputs."""

import json

import pytest

from bluefold import api, paper_sources, papers, reading
from bluefold.engine import Problem, tasks
from bluefold.engine.project import Project
from bluefold.team_evidence import resolve, team_evidence

from .test_benchmarks import SECRET, config, finished, server, start, suite  # noqa: F401 - loopback fixtures
from .test_paper_library import ABSTRACT, FIRST, record
from .test_posts import post
from .test_project_experiments import run_record
from .test_reading_experiments import clip
from .test_reading_inference import baseline, proposal  # noqa: F401 - loopback draft
from .test_reading_outcomes import benchmark, measure  # noqa: F401 - synthetic benchmark fixture
from .test_team import desk, pytestmark  # noqa: F401 - POSIX Git fixtures
from .test_traces import STREAM, label, ref
from .test_training_comparison import ONE, TWO, finish


def refs(*cards):
    return [dict(id=card["id"], stamp=card["stamp"]) for card in cards]


def lookup(place, identity, area="agent"):
    card, = team_evidence(place, area, identity)
    assert card["id"] == identity
    assert set(card) == {"id", "stamp", "kind", "title", "detail", "context", "route", "updatedAt"}
    assert card == resolve(place, area, refs(card))[0]
    return card


def private(place, value):
    text = json.dumps(value)
    assert "PRIVATE" not in text and str(place) not in text


def test_empty_and_reject_unreviewed_sources(place, monkeypatch):
    monkeypatch.setattr(tasks, "begin", lambda *a, **kw: pytest.fail("must not dispatch"))
    before = set(place.iterdir())
    assert team_evidence(place, "agent") == []
    assert resolve(place, "agent", []) == resolve(place, "agent", None) == []
    assert set(place.iterdir()) == before
    assert not (place / "home/research.sqlite3").exists()
    for invalid in ({}, [None], [dict(id="x")], [dict(id="x", stamp="forged", context="invented")],
                    [dict(id="x", stamp="value")] * 2, [dict(id=str(i), stamp="value") for i in range(5)]):
        with pytest.raises(Problem):
            resolve(place, "agent", invalid)
    for args in (("unknown", ""), ("agent", []), ("training", "x" * 181)):
        with pytest.raises(Problem):
            team_evidence(place, *args)


def test_public_library_text_is_bounded_and_scoped(place, monkeypatch):
    paper = papers._preview(record(FIRST))
    papers.save([paper["ref"]])
    saved, = api.paper_library()
    api.update_paper(FIRST, saved["revision"], "PRIVATE note", True)
    article = dict(post(1), id="e" * 32, summary="A/B comparisons " * 160)
    monkeypatch.setattr(reading, "_find", lambda key: article)
    api.save_post(article["id"])
    monkeypatch.setattr(paper_sources, "lookup", lambda *a: pytest.fail("no network"))
    selected = lookup(place, "paper:" + FIRST)
    blog = lookup(place, "post:" + article["id"])
    assert ABSTRACT in selected["context"] and selected["route"] == ["research", "paper", FIRST]
    assert blog["route"] == ["research", "post", article["id"]] and len(blog["context"]) < 1200
    assert team_evidence(place, "agent", "sELecTION  repeated") == [selected]
    assert team_evidence(place, "agent", "PRIVATE") == []
    other = place / "unrelated"
    other.mkdir()
    with pytest.raises(Problem, match="changed"):
        resolve(other, "agent", refs(selected))
    private(place, [selected, blog])
    api.remove_paper(FIRST, api.paper_library()[0]["revision"])
    with pytest.raises(Problem, match="changed"):
        resolve(place, "agent", refs(selected, blog))


def test_secret_like_metadata_is_not_offered(place):
    row = papers._preview(dict(record(FIRST), abstract="Turn on API_KEY=PRIVATE_VALUE"))
    papers.save([row["ref"]])
    assert team_evidence(place, "inference") == []


def test_trace_failure_then_edit_and_delete(place):
    raw = api.import_trace(place, STREAM, "PRIVATE identifier", "PRIVATE version")
    card = lookup(place, "trace:" + raw["id"])
    assert "Unverified" in card["title"] and "Input tokens 12" in card["context"]
    trace = label(place, raw, "PRIVATE prompt", "PRIVATE expected", "PRIVATE actual")
    with pytest.raises(Problem, match="changed"):
        resolve(place, "agent", refs(card))
    failed = lookup(place, card["id"])
    assert "Failed" in failed["title"] and "1 tool error" in failed["context"]
    assert "1 failed" in failed["context"] and failed["route"] == ["eval", raw["id"]]
    private(place, [card, failed])
    api.remove_trace(place, **ref(trace))
    with pytest.raises(Problem, match="changed"):
        resolve(place, "agent", refs(failed))


def test_mixed_tools_have_real_metrics_and_current_routes(place):
    api.example_traces(place)
    source = api.diagnosis_groups(place, "1.7", example=True)[0]["cases"][0]
    trace = api.plan_trace_change(place, **source, kind="tools", note="PRIVATE_plan")
    comparison = api.inference_preview(place, "1.7", "1.8")
    saved = api.save_inference_comparison(place, "1.7", "1.8", comparison["stamp"])
    run = run_record(place)
    history = (place / "history.jsonl").read_bytes()
    cards = team_evidence(place, "inference")
    current = cards[0]
    assert current["id"] == "inference:" + saved["id"]
    assert current["route"] == ["inference", saved["id"]]
    assert "1 regressed" in current["context"] and "6/8" in current["context"] and "7/8" in current["context"]
    assert "P95 (ms) 2750" in current["context"] and "Sample" in current["context"]
    assert {card["kind"] for card in cards} == {"agent", "inference", "training"}
    private(place, cards)
    training, = team_evidence(place, "inference", "model")
    assert training["route"] == ["runs", run] and "7/8 matched" in training["context"]
    assert resolve(place, "inference", refs(training, current)) == [training, current]
    assert history == (place / "history.jsonl").read_bytes()
    plan = next(c for c in cards if c["id"].startswith("plan:"))
    assert "Baseline" in plan["context"] and "regression suite" in plan["context"]
    assert resolve(place, "inference", refs(plan)) == [plan]
    item = next(i for i in api.project_experiments(place) if i["id"] == plan["id"])
    api.organize_experiment(place, plan["id"], item["stamp"], "archive")
    with pytest.raises(Problem, match="changed"):
        resolve(place, "inference", refs(plan))
    api.remove_trace(place, **ref(trace))
    with pytest.raises(Problem, match="changed"):
        resolve(place, "inference", refs(current))


def test_rebuild_linked_practice_evidence_without_test_access(place, new, monkeypatch):
    new("--system", "PRIVATE_instruction")
    project = Project(place)
    finish(project, ONE)
    excerpt = clip("PRIVATE early stopping")
    preview = api.preview_reading_training(place, ONE, 5, excerpt)
    api.draft_reading_training(place, ONE, 5, excerpt, preview["stamp"], True)
    finish(project, TWO, (0, 1, 2), step=5)
    monkeypatch.setattr(Project, "test", lambda *_: pytest.fail("must not open held-out tests"))
    card = lookup(place, "run:" + TWO, "training")
    assert "Practice passes 2/30 → 3/30" in card["context"]
    assert "Steps 10 → 5" in card["context"] and "on fresh questions" in card["context"]
    private(place, card)
    result = api.training_comparison(place, TWO, ONE)
    review = api.record_training_review(place, TWO, result["stamp"], "advance", "PRIVATE notes", ONE)
    decision = lookup(place, "training-review:" + review["id"], "training")
    assert "1 fixed" in decision["context"]
    private(place, decision)


def test_regrade_benchmark_and_reject_a_changed_measurement(place, benchmark):  # noqa: F811
    measure(place, benchmark)
    card = lookup(place, benchmark, "inference")
    assert card["route"] == ["benchmark", benchmark]
    assert "Throughput 50 → 66.67 requests/s" in card["context"]
    assert "P95 latency 20 → 15 ms" in card["context"]
    private(place, card)
    measure(place, benchmark, candidate=29)
    with pytest.raises(Problem, match="changed"):
        resolve(place, "inference", refs(card))
    changed = lookup(place, benchmark, "inference")
    assert "2 regressed" in changed["context"]
    private(place, changed)


def test_local_concurrency_sweep_reports_real_loads_and_never_replays_requests(place, config, server):  # noqa: F811
    suite(place)
    config.update(version="suite", optimization=dict(levels=[1, 4], goal="throughput", minPassRate=50))
    completed = finished(place, start(place, config), "done")
    count = len(server.calls)
    card = lookup(place, completed["id"], "inference")
    assert card["title"] == "Concurrency sweep"
    assert "Concurrency 1 " in card["context"] and "Concurrency 4 " in card["context"]
    assert "Requests/s" in card["context"] and "USD per pass" in card["context"]
    assert SECRET not in str(card) and "127.0.0.1" not in str(card)
    assert count > 0 and len(server.calls) == count
    private(place, card)


def test_approved_context_flows_to_worker_and_stale_start_is_blocked(desk):  # noqa: F811
    raw = api.import_trace(desk.project, STREAM, "PRIVATE identifier", "PRIVATE version")
    card = lookup(desk.project, "trace:" + raw["id"])
    desk.request["evidence"] = refs(card)
    desk.request["workers"] = desk.request["workers"][:1]
    preview = api.team_preview(**desk.request)
    assert preview["briefing"] == [{k: card[k] for k in ("title", "kind", "context")}]
    desk.start()
    desk.run()
    assert desk.calls[0]["prompt"]["briefing"] == preview["briefing"]
    private(desk.project, desk.calls[0]["prompt"])
    assert raw["id"] not in json.dumps(desk.calls[0]["prompt"])
    api.remove_trace(desk.project, **ref(raw))
    with pytest.raises(Problem, match="changed"):
        api.start_team(**desk.request, stamp=preview["stamp"], approved=True)
    assert len(desk.jobs) == 1


def test_research_draft_is_never_presented_as_a_finished_benchmark(place, server, proposal):  # noqa: F811
    key = api.save_reading_inference(place, **proposal, approved=True)["id"]
    card = lookup(place, key, "inference")
    assert card["route"] == ["benchmark", key]
    assert "Concurrency 2 → 4" in card["context"] and "No results yet" in card["context"]
    assert not server.calls and "PUBLIC_METHOD" not in str(card)
    private(place, card)


def test_search_and_resolution_can_reach_a_case_beyond_the_result_limit(place):
    keys = ["trace:" + api.import_trace(place, STREAM, f"PRIVATE case {i}", "PRIVATE version")["id"] for i in range(26)]
    cards = team_evidence(place, "agent")
    assert len(cards) == 24 and len(team_evidence(place, "training")) == 12
    missing = next(key for key in keys if key not in {card["id"] for card in cards})
    selected = lookup(place, missing)
    assert selected["id"] == missing
    with pytest.raises(Problem, match="changed"):
        resolve(place, "training", refs(selected))
