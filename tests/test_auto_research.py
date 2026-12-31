"""Synthetic development and holdout checks for research escalation."""

import json

import pytest

from bluefold import papers
from bluefold.engine import Problem
from yoomi import auto_research, experiment
from yoomi.experiment import Case
from yoomi.improvement import Goal, Measurement, Search

DEV = [Case(f"d{i}", i, True) for i in range(5)]


def unexpected(*args, **kwargs):
    pytest.fail("Unplanned builder, search or validation")


def score(*passes, latency=10):
    return Measurement({row.id: row.input in passes for row in DEV}, {"p95Ms": latency})


def policy(*passes):
    return lambda n: n in passes


def prior(*, goal=None, validation=None):
    # The winning development policy gained d1. A later trial lost it despite
    # a better aggregate score. All research must start with d1 protected.
    return experiment.run(
        policy(0),
        {"gain": lambda: policy(0, 1), "trade": lambda: policy(0, 2, 3)},
        development=DEV,
        validation=validation,
        goal=goal or Goal(),
    )


def test_plateau_counts_consecutive_rejections_and_distinct_recoverable_misses():
    search = Search(score(0), goal=Goal())
    search.consider("trade", score(2, 3))
    search.consider("gain", score(0, 1))
    search.consider("tie", score(0, 1))
    pending = auto_research.diagnose(search.feedback(), patience=2)
    assert pending["status"] == "continue" and pending["staleTrials"] == 1
    assert (
        auto_research.diagnose(search.feedback(), exhausted=True)["status"]
        == "research"
    )
    search.consider("lost-gain", score(0, 2, 3))
    result = auto_research.diagnose(search.feedback(), patience=2)
    assert result["status"] == "research" and result["staleTrials"] == 2
    assert (
        result["unresolved"] == 3
        and result["recoverable"] == 2
        and result["uncovered"] == 1
    )
    assert result["layers"][0] == "inference"
    assert "systems" not in result["layers"]


def test_original_baseline_can_cover_an_allowed_regression():
    search = Search(score(0), goal=Goal(max_regressions=1))
    search.consider("shift", score(1, 2, 3))
    result = auto_research.diagnose(search.feedback(), exhausted=True)
    assert result["unresolved"] == 2 and result["recoverable"] == 1


@pytest.mark.parametrize("trial_ms,binding", [(10, False), (11, True)])
def test_only_binding_resource_limit_triggers_profiling(trial_ms, binding):
    search = Search(score(0), goal=Goal(max_increase_pct={"p95Ms": 0}))
    search.consider("stall", score(0, latency=trial_ms))
    result = auto_research.diagnose(search.feedback(), patience=1)
    assert result["status"] == "research"
    assert ("systems" in result["layers"]) is binding
    assert result["layers"][0] == ("inference" if binding else "representation")


def test_all_passes_can_still_have_an_unmet_resource_objective():
    perfect = score(*range(5))
    for goal in [Goal("p95Ms", "minimize", target=5), Goal(maximums={"p95Ms": 5})]:
        result = auto_research.diagnose(
            Search(perfect, goal=goal).feedback(), exhausted=True
        )
        assert result["status"] == "research" and "systems" in result["layers"]
    assert (
        auto_research.diagnose(Search(perfect, goal=Goal()).feedback(), exhausted=True)[
            "status"
        ]
        == "stop"
    )


def test_plan_only_queries_at_plateau_and_never_uses_holdout_results(monkeypatch):
    monkeypatch.setattr(papers, "search", unexpected)
    ready = prior(validation=lambda: [Case("PRIVATE-id", "PRIVATE-input", True)])
    assert ready["validation"] and ready["stop"] == "exhausted"
    waiting = Search(score(0), goal=Goal()).feedback()
    met = Search(score(0), goal=Goal(target=20)).feedback()
    assert not auto_research.plan(ready, enabled=False, public=True)["proposals"]
    assert not auto_research.plan(waiting, public=True)["proposals"]
    assert not auto_research.plan(met, public=True, exhausted=True)["proposals"]

    sent = []
    monkeypatch.setattr(papers, "search", lambda q: sent.append(q) or [])
    result = auto_research.plan(ready, public=True)
    assert result["proposals"] and result["queries"] == sent
    assert "PRIVATE" not in json.dumps(result)
    assert result == auto_research.plan(prior(), public=True)


def test_build_only_allowed_untried_methods_in_budget_and_check_once():
    events = []

    def build(name, *passes):
        def train():
            events.append(name)
            return policy(*passes)

        return train

    def held_out():
        events.append("check")
        return [Case("v", 10, True)]

    previous = prior()
    report = auto_research.run(
        policy(0, 1),
        {
            "unregistered": unexpected,
            "profile": unexpected,
            "encoder": unexpected,
            "tfidf": build("trade", 0, 2, 3, 4),
            "ridge": build("winner", 0, 1, 2, 3),
            "selective": unexpected,
        },
        previous=previous,
        tried=["encoder"],
        development=DEV,
        budget=2,
        validation=held_out,
    )
    assert events == ["trade", "winner", "check"]
    assert report["goal"] == previous["goal"] and report["baseline"]["correct"] == 2
    trade, winner = report["history"]
    assert not trade["accepted"] and trade["lost"] == ["d1"]
    assert winner["accepted"] and report["selected"] == "ridge"
    assert report["decision"] == "blocked"
    assert {p["trial"] for p in report["research"]["proposals"] if "trial" in p} == {
        "ridge",
        "tfidf",
    }


def test_no_holdout_when_trial_hits_target_but_violates_speed_limit():
    options = dict(
        development=DEV,
        check=lambda output, expected: output[0] == expected,
        metrics=lambda rows: {"p95Ms": max(r[1] for r in rows)},
    )

    def timed(n):
        return (n == 0, 10)

    previous = experiment.run(
        timed,
        {"tie": lambda: timed},
        goal=Goal(target=100, maximums={"p95Ms": 10}),
        **options,
    )
    report = auto_research.run(
        timed,
        {"ridge": lambda: lambda n: (True, 11)},
        previous=previous,
        validation=unexpected,
        **options,
    )
    assert report["selected"] is None and report["decision"] == "keep_baseline"
    assert report["history"][0]["metrics"]["correct"] == len(DEV)
    assert report["history"][0]["reasons"]


def test_can_resume_native_search_feedback_without_required_case_metric():
    search = Search(score(0), goal=Goal())
    search.consider("tie", score(0))
    report = auto_research.run(
        policy(0),
        {"tfidf": lambda: policy(0, 1)},
        previous=search.feedback(),
        development=DEV,
        patience=1,
    )
    assert report["selected"] == "tfidf" and report["decision"] == "needs_validation"


@pytest.mark.parametrize(
    "baseline,rows",
    [
        (policy(0, 2), DEV),  # same score, different failed IDs
        (policy(*range(5)), DEV),  # hits target before the first proposal
        (policy(0, 1), [*DEV[:-1], Case("d4", 40, True)]),  # same outcomes, new input
    ],
)
def test_changed_development_anchor_stops_before_any_trial(baseline, rows):
    with pytest.raises(Problem) as exc:
        auto_research.run(
            baseline,
            {"tfidf": unexpected},
            previous=prior(goal=Goal(target=100)),
            development=rows,
            validation=unexpected,
        )
    assert exc.value.code == "changed"


@pytest.mark.parametrize("case", [Case("old", 20, True), Case("new", 10, True)])
def test_previous_holdout_id_or_input_must_not_be_reused(case):
    previous = prior(validation=lambda: [Case("old", 10, True)])
    assert previous["validation"]
    with pytest.raises(Problem):
        auto_research.run(
            policy(0, 1),
            {"ridge": lambda: policy(0, 1, 2, 10, 20)},
            previous=previous,
            development=DEV,
            validation=lambda: [case],
        )


def test_prior_holdout_does_not_block_a_disjoint_independent_check():
    previous = prior(validation=lambda: [Case("old", 10, True)])
    report = auto_research.run(
        policy(0, 1),
        {"ridge": lambda: policy(0, 1, 2, 20)},
        previous=json.loads(json.dumps(previous)),
        development=DEV,
        validation=lambda: [Case("new", 20, True)],
    )
    assert report["decision"] == "review"


def test_unchecked_round_preserves_older_holdout_exclusions():
    previous = prior(validation=lambda: [Case("old", 10, True)])
    middle = auto_research.run(
        policy(0, 1),
        {"ridge": lambda: policy(0, 1, 2)},
        previous=previous,
        development=DEV,
    )
    assert middle["selected"] == "ridge" and middle["validation"] is None
    with pytest.raises(Problem):
        auto_research.run(
            policy(0, 1, 2),
            {"ridge": unexpected, "tfidf": lambda: policy(0, 1, 2, 3, 10)},
            previous=middle,
            development=DEV,
            validation=lambda: [Case("renamed", 10, True)],
        )


def test_legacy_report_cannot_prove_a_holdout_is_new():
    previous = prior(validation=lambda: [Case("old", 10, True)])
    previous.pop("splits", None)
    with pytest.raises(Problem):
        auto_research.run(
            policy(0, 1),
            {"ridge": lambda: policy(0, 1, 2, 20)},
            previous=previous,
            development=DEV,
            validation=lambda: [Case("new", 20, True)],
        )


def test_mismatched_development_selection_rejected_before_lookup(monkeypatch):
    monkeypatch.setattr(papers, "search", unexpected)
    previous = prior()
    previous["selected"] = "trade"
    with pytest.raises(Problem):
        auto_research.plan(previous, public=True)


@pytest.mark.parametrize("bad", [0, True, -1, 0.5])
def test_invalid_patience_does_not_start_research(bad):
    with pytest.raises(Problem):
        auto_research.plan(prior(), patience=bad)


def test_metric_items_is_not_a_latency_measurement():
    initial = Measurement({"a": True, "b": False}, {"items": 1})
    search = Search(initial, goal=Goal("items", target=2))
    result = auto_research.diagnose(search.feedback(), exhausted=True)
    assert result["status"] == "research" and "systems" not in result["layers"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"splits": None},
        {"splits": {"validation": ["invalid"]}},
        {"research": None},
    ],
)
def test_invalid_prior_metadata_rejected_before_execution(invalid):
    previous = prior()
    previous.update(invalid)
    with pytest.raises(Problem):
        auto_research.run(
            policy(0, 1),
            {"ridge": unexpected},
            previous=previous,
            development=DEV,
            validation=unexpected,
        )
