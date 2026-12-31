import json
from datetime import date, timedelta

import pytest

from bluefold.engine import Problem
from yoomi import applicability, improvement, transfer
from yoomi.experiment import Case, History, run
from yoomi.improvement import Goal, Measurement

CONTEXT = {"task": "ticket-routing", "language": "en", "size": "small"}
GOAL = Goal(target=100)
OPTIONS = dict(project="target-1", protocol="exact-v1", goal=GOAL, context=CONTEXT)
TODAY = date(2026, 12, 31)


@pytest.fixture(autouse=True)
def today(monkeypatch):
    monkeypatch.setattr(applicability, "today", lambda: TODAY)


def score(passes, prefix="dev"):
    return Measurement({f"{prefix}-{n}": n < passes for n in range(3)})


def record(name, passes=3, *, age=0, context=CONTEXT, method="prior", goal=GOAL):
    report = improvement.optimize(score(1), {method: lambda: score(passes)}, goal=goal)
    return transfer.summarize(
        report,
        project=name,
        protocol="exact-v1",
        context=context,
        recorded_on=TODAY - timedelta(days=age) if context is not None else None,
    )


def preview(*sources, **overrides):
    return transfer.plan(["fresh", "prior"], sources=sources, **(OPTIONS | overrides))


def test_only_similar_recent_independent_projects_with_shared_methods_count():
    older = record("old", age=91)
    partial = record(
        "partial", context={"language": "en", "task": "ticket-routing"}, age=90
    )
    rows = [
        record("ok"),
        partial,
        partial,
        record("other", context={"task": "ticket-routing", "unknown": "not shared"}),
        older,
        record("ahead", age=-1),
        record("legacy", context=None),
        record("different", goal=Goal(target=90)),
        record("new", method="other"),
        record("target-1"),
    ]
    order = preview(*rows)
    audit = order["applicability"]
    assert audit["decision"] == "reuse" and audit["recommended"] == ["prior"]
    assert order["transfer"] == ["prior", "fresh"]
    assert order["evidence"]["prior"]["projects"] == 2
    assert [s["reason"] for s in audit["sources"]] == [
        "eligible",
        "eligible",
        "dissimilar",
        "too_old",
        "future_date",
        "missing_context",
        "different_protocol_or_goal",
        "no_shared_methods",
        "same_project",
    ]
    _, near, far, *_ = audit["sources"]
    assert near == dict(
        similarity=2 / 3, matched=["language", "task"], ageDays=90, reason="eligible"
    )
    assert far["similarity"] == 1 / 4  # unmatched source and target keys both count
    assert "not shared" not in json.dumps(order)
    for opt in [{"max_age_days": 89}, {"min_similarity": 0.7}, {"min_projects": 3}]:
        assert preview(*rows, **opt)["transfer"] == order["cold"]
    assert preview(*rows, protocol="v2")["transfer"] == order["cold"]


def test_sparse_conflicting_and_partial_evidence_preserve_local_exploration():
    a, b, c = [record(p) for p in "abc"]
    no, partial = record("loss", 0), record("miss", 2)
    for rows, reason in [
        ([], "no_history"),
        ([a, a], "insufficient_support"),
        ([no, record("loss2", 1)], "poor_track_record"),
        ([no, a, b], "conflicting_results"),
        ([partial, a, b], "conflicting_results"),
        ([a, b, record("target-1", 2)], "local_failure"),
    ]:
        order = preview(*rows)
        assert order["applicability"]["decision"] == "explore"
        assert order["applicability"]["reason"] == reason
        assert order["transfer"] == order["cold"]
    assert preview(a, b, c, no)["evidence"]["prior"]["agreement"] == 0.75
    assert preview(a, b, c, no)["transfer"][0] == "prior"
    assert preview(a, b, c, no, min_agreement=0.8)["transfer"][0] == "fresh"
    assert preview(a, b, partial)["evidence"]["prior"]["projects"] == 2
    with pytest.raises(Problem, match="single summary"):
        preview(a, record("a", age=1))


def test_weighted_votes_prefer_closer_projects_even_under_relaxed_thresholds():
    weak = [record(name, context={"size": "small"}) for name in "abc"]
    exact = [record(name, method="fresh") for name in "xy"]
    plan = preview(*weak, *exact, min_similarity=0.3)
    assert plan["applicability"]["recommended"] == ["fresh", "prior"]
    plan = preview(*weak, record("loss", 0), min_similarity=0.3)
    assert not plan["applicability"]["recommended"]  # weighted net is zero


def test_v3_ignores_unknown_evidence_and_never_leaks_into_v2(tmp_path):
    path = tmp_path / "sub" / "memory.json"
    assert not preview(memory=path)["applicability"]["sources"]
    assert not path.parent.exists()
    transfer.optimize(score(1), {"prior": lambda: score(3)}, memory=path, **OPTIONS)
    data = json.loads(path.read_text())
    row = data["records"][0]
    assert row["schema"] == data["schema"] == "yoomi-transfer-v3"
    assert row["recordedOn"] == TODAY.isoformat()
    for secret in (
        "ticket-routing",
        "language",
        "target-1",
        "exact-v1",
        "prior",
        "dev-",
        "validation",
    ):
        assert secret not in path.read_text()
    assert preview(context=None, project="other", memory=path)["transfer"][0] == "fresh"
    assert preview(record("v2", context=None), min_projects=1)["transfer"][0] == "fresh"
    for change in (
        {"context": CONTEXT},
        {"context": {}},
        {"recordedOn": "2026-13-01"},
        {"private": "field"},
    ):
        with pytest.raises(Problem):
            preview(row | change)
    with pytest.raises(Problem):
        preview(record("a"), context=None, max_age_days=0)


@pytest.mark.parametrize(
    "args",
    [
        dict(context={}),
        dict(context={"task": 0}),
        dict(context={"": "a"}),
        dict(context={str(i): "large" for i in range(33)}),
        dict(min_agreement=0.5),
        dict(min_agreement=True),
        dict(min_similarity=0),
        dict(min_similarity=float("nan")),
        dict(min_similarity=1.1),
        dict(max_age_days=-1),
        dict(max_age_days=False),
    ],
)
def test_invalid_policy_is_rejected_before_evaluation(args):
    with pytest.raises(Problem):
        transfer.optimize(
            score(1), {"prior": lambda: pytest.fail()}, **(OPTIONS | args)
        )


def test_development_target_miss_redirects_remaining_trials_only():
    sources = [
        record("a"),
        record("b"),
        record("c", method="related"),
        record("d", method="related"),
    ]
    checks = []

    def validate(name):
        checks.append(name)
        return score(1, "held"), score(2, "held")

    result = transfer.optimize(
        score(1),
        {
            "related": lambda: pytest.fail(),
            "fresh": lambda: score(3),
            "prior": lambda: score(2),
        },
        validate=validate,
        budget=2,
        sources=[*sources, record("e")],
        **OPTIONS,
    )
    assert result["plan"]["transfer"] == ["prior", "related", "fresh"]
    assert result["history"][0]["accepted"]
    assert result["fallback"] == dict(
        method="prior",
        reasons=["Development target missed"],
        remaining=["fresh", "related"],
    )
    assert checks == ["fresh"] and result["decision"] == "blocked"
    assert len(result["history"]) == 2 and result["stop"] == "goal"


@pytest.mark.parametrize("proposal", ["new", None])
def test_planner_sees_failed_prior_before_another_recommendation(tmp_path, proposal):
    memory = tmp_path / "history.json"
    inputs = dict(CONTEXT)
    target = History("target", "checks", memory, context=inputs)
    inputs.clear()
    dev = [Case("sensitive-1", "secret prompt", True)]
    checks = []

    def propose(state):
        assert state["remaining"] == 1
        assert state["history"][0]["reasons"] and "held" not in json.dumps(state)
        return (proposal, lambda: lambda _: True) if proposal else None

    def validation():
        checks.append(True)
        return [Case("held", "private", True)]

    methods = {"prior": lambda: lambda _: True, "related": lambda: lambda _: True}
    for project in ("a", "b"):
        run(
            lambda _: False,
            methods,
            development=dev,
            history=History(project, "checks", memory, context=CONTEXT),
        )
    plan = target.plan(methods)
    assert plan["applicability"]["recommended"] == ["prior", "related"]
    methods["prior"] = lambda: lambda _: False
    report = run(
        lambda _: False,
        methods,
        development=dev,
        history=target,
        budget=2,
        propose=propose,
        validation=validation,
    )
    assert report["plan"] == plan and report["fallback"]["method"] == "prior"
    assert report["selected"] == (proposal or "related")
    assert report["decision"] == "review" and checks == [True]
    assert target.plan(methods)["evidence"]["prior"]["reason"] == "local_failure"
    for secret in ("sensitive", "secret", "private", "held"):
        assert secret not in memory.read_text()


def test_validation_cannot_trigger_fallback_or_control_future_votes(tmp_path):
    rows = [record("a"), record("b")]
    path = tmp_path / "memory.json"
    result = transfer.optimize(
        score(1),
        {"new": lambda: pytest.fail(), "prior": lambda: score(3)},
        sources=rows,
        memory=path,
        validate=lambda name: (score(1, "held"), score(0, "held")),
        **OPTIONS,
    )
    assert result["decision"] == "blocked" and "fallback" not in result
    assert (
        preview(*rows, memory=path, project="other")["evidence"]["prior"]["accepted"]
        == 3
    )
    assert preview(*rows, memory=path)["applicability"]["decision"] == "reuse"


def test_paired_runner_freezes_the_same_applicability_plan_before_any_jobs():
    calls = []

    def measure(split, methods):
        calls.append((split, methods))
        return score(1, split), {
            m: score(3 if m == "prior" else 0, split) for m in methods
        }

    sources = [record("a"), record("b")]
    paired = transfer.compare_one(
        measure, ["fresh", "prior"], sources=sources, **OPTIONS
    )
    assert paired["plan"] == preview(*sources)
    assert paired["cold"]["decision"] == "keep_baseline"
    assert paired["transfer"]["decision"] == "review"
    assert calls == [
        ("development", ("fresh", "prior")),
        ("validation", ("prior",)),
    ]
    calls.clear()
    paired = transfer.compare_one(
        measure, ["fresh", "prior"], sources=sources, min_projects=3, **OPTIONS
    )
    assert paired["plan"]["applicability"]["decision"] == "explore"
    assert calls == [("development", ("fresh",))]
