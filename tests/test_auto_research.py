"""Synthetic development and holdout checks for research escalation."""

import json

import pytest

from bluefold import papers
from bluefold.engine import Problem
from yoomi import auto_research, experiment
from yoomi.experiment import Case, Study
from yoomi.improvement import Goal, Measurement, Search

DEV = [Case(f"d{i}", i, True) for i in range(5)]


def unexpected(*args, **kwargs):
    pytest.fail("Unplanned builder, search or validation")


def score(*passes, latency=10):
    return Measurement({row.id: row.input in passes for row in DEV}, {"p95Ms": latency})


def policy(*passes):
    return lambda n: n in passes


def prior(*, goal=None, validation=None, study=None):
    # The winning development policy gained d1. A later trial lost it despite
    # a better aggregate score. All research must start with d1 protected.
    return experiment.run(
        policy(0),
        {"gain": lambda: policy(0, 1), "trade": lambda: policy(0, 2, 3)},
        development=DEV,
        validation=validation,
        study=study,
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


def test_screened_trials_trigger_research_without_fabricating_full_results():
    cases = [Case(f"d{i}", i, True) for i in range(48)]
    baseline = policy(*range(1, 48))
    previous = experiment.run(
        baseline,
        {name: lambda: baseline for name in ("a", "b", "c")},
        development=cases,
        budget=3,
        study=Study(),
    )
    assert previous["stop"] == "budget" and not previous["history"]
    result = auto_research.diagnose(previous)
    assert result["status"] == "research" and result["staleTrials"] == 3
    assert result["recoverable"] == 0 and "pilot" in result["reason"].lower()
    report = auto_research.run(
        baseline,
        {"tfidf": lambda: policy(*range(48))},
        previous=previous,
        development=cases,
    )
    assert report["selected"] == "tfidf"


def test_pilot_streak_resets_at_selection_for_both_feedback_and_report():
    def propose(feedback):
        result = auto_research.diagnose(feedback, patience=3)
        assert result["status"] == "continue" and result["staleTrials"] == 2
        assert auto_research.diagnose(feedback, patience=2)["status"] == "research"

    report = experiment.run(
        policy(1, 2, 3),
        {
            "early": lambda: policy(1, 2, 3),
            "gain": lambda: policy(0, 1, 2, 3),
            "lost": lambda: policy(1, 2, 3),
            "tie": lambda: policy(0, 1, 2, 3),
        },
        development=DEV,
        propose=propose,
        study=Study(pilot_size=4),
    )
    assert [row["name"] for row in report["history"]] == ["gain", "tie"]
    assert auto_research.diagnose(report)["staleTrials"] == 2
    report["study"]["trials"][1]["expanded"] = False
    with pytest.raises(Problem):
        auto_research.plan(report)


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


@pytest.mark.parametrize("case", [Case("old", 20, True), Case("new", 10, True)])
def test_regression_and_independent_checks_cannot_swap_roles(case):
    previous = prior(study=Study(regression=lambda: [Case("old", 10, False)]))
    with pytest.raises(Problem, match="validation cases"):
        auto_research.run(
            policy(0, 1),
            {"ridge": lambda: policy(0, 1, 2, 10, 20)},
            previous=previous,
            development=DEV,
            validation=lambda: [case],
        )
    with pytest.raises(Problem, match="regression cases"):
        auto_research.run(
            policy(0, 1),
            {"ridge": lambda: policy(0, 1, 2, 10, 20)},
            previous=prior(validation=lambda: [Case("old", 10, True)]),
            development=DEV,
            study=Study(regression=lambda: [case]),
            validation=unexpected,
        )


def test_repeated_regression_can_veto_a_pilot_and_stays_excluded_in_later_rounds():
    study = Study(pilot_size=2, regression=lambda: [Case("known", 10, False)])
    previous = prior(study=study)
    report = auto_research.run(
        policy(0, 1),
        {"ridge": lambda: policy(0, 1, 2, 10)},
        previous=previous,
        development=DEV,
        study=study,
        validation=unexpected,
    )
    assert report["decision"] == "blocked"
    assert report["study"]["pilotSize"] == 2
    assert report["study"]["verification"]["lost"] == 1
    assert report["splits"]["regression"] == previous["splits"]["regression"]
    middle = auto_research.run(
        policy(0, 1),
        {"ridge": lambda: policy(0, 1, 2)},
        previous=previous,
        development=DEV,
    )
    assert middle["splits"]["regression"] == previous["splits"]["regression"]
    with pytest.raises(Problem, match="validation cases"):
        auto_research.run(
            policy(0, 1, 2),
            {"tfidf": lambda: policy(0, 1, 2, 3, 10)},
            previous=middle,
            development=DEV,
            validation=lambda: [Case("new", 10, True)],
        )


@pytest.mark.parametrize("fingerprints", [None, [], ["wrong"], "a" * 64])
def test_regression_metadata_must_preserve_prior_checks(fingerprints):
    previous = prior(study=Study(regression=lambda: [Case("known", 10, False)]))
    previous["splits"]["regression"] = fingerprints
    with pytest.raises(Problem, match="fingerprints"):
        auto_research.run(
            unexpected, {"ridge": unexpected}, previous=previous, development=DEV
        )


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


def test_fixed_builder_options_rejected_before_public_lookup(monkeypatch):
    monkeypatch.setattr(papers, "search", unexpected)
    with pytest.raises(Problem, match="fixed builders"):
        auto_research.run(
            unexpected,
            {"ridge": unexpected},
            previous=prior(),
            development=DEV,
            public=True,
            study=Study(work_budget=1),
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


def test_meter_includes_one_discovery_and_charges_previous_stalls(monkeypatch):
    from yoomi import research_ideas

    total = 0
    original = research_ideas.discover

    def measure(*args, **kwargs):
        nonlocal total
        total += 7
        return original(*args, **kwargs)

    monkeypatch.setattr(research_ideas, "discover", measure)
    spec = Study(cost_meter=lambda: total, cost_unit="credits")
    earlier = prior(study=spec)
    assert total == 7 and earlier["study"]["efficiency"]["validatedImprovements"] == 0
    report = auto_research.run(
        policy(0, 1),
        {"ridge": lambda: policy(0, 1, 2, 20)},
        previous=earlier,
        development=DEV,
        validation=lambda: [Case("new", 20, True)],
        study=spec,
    )
    summary = report["study"]
    assert summary["hypotheses"] == report["research"]["proposals"]
    assert summary["efficiency"]["cost"] == 7
    assert summary["cumulative"]["runs"] == 2
    assert summary["cumulative"]["validatedImprovements"] == 1
    assert summary["cumulative"]["costPerImprovement"] == total == 14


def test_cost_includes_loading_lazy_development_cases_and_screening_a_research_trial():
    total = 0

    def load():
        nonlocal total
        total += 10
        yield from (Case(f"d{i}", i, True, required=i == 0) for i in range(50))

    settings = Study(cost_meter=lambda: total, cost_unit="credits", pilot_size=4)
    baseline = policy(*range(0, 50, 2))
    first = experiment.run(
        baseline, {"same": lambda: baseline}, development=load(), study=settings
    )
    second = auto_research.run(
        baseline,
        {"tfidf": lambda: policy()},
        previous=first,
        development=load(),
        study=settings,
        budget=3,
    )
    assert second["study"]["cumulative"]["cost"] == total == 20
    assert second["study"]["trials"][0]["checked"] == 4


@pytest.mark.parametrize("repair", [False, True])
def test_research_cannot_reset_protection_to_a_vetoed_development_winner(repair):
    study = Study(
        regression=lambda: [Case("previous", 10, True), Case("other", 11, True)]
    )
    seed = policy(0, 1, 11)
    first = experiment.run(
        policy(0, 10, 11),
        {"mixed": lambda: seed},
        development=DEV,
        study=study,
        validation=unexpected,
    )
    assert first["decision"] == "blocked"
    winner = policy(0, 1, 2, 11, 20, *([10] if repair else []))
    second = auto_research.run(
        seed,
        {"tfidf": lambda: winner},
        previous=json.loads(json.dumps(first)),
        development=DEV,
        study=study,
        validation=(lambda: [Case("v", 20, True)]) if repair else unexpected,
    )
    assert second["decision"] == ("review" if repair else "blocked")
    assert second["study"]["verification"]["lost"] == int(not repair)
    assert second["study"]["cumulative"]["validatedImprovements"] == int(repair)
    assert second["splits"]["regressionAnchor"] == first["splits"]["regressionAnchor"]


@pytest.mark.parametrize(
    "new",
    [
        None,
        Case("old", 10, False),
        Case("old", 10, True, required=True),
        Case("alt", 11, True),
    ],
)
def test_cannot_omit_relabel_or_swap_historical_checks_before_validation(new):
    previous = prior(study=Study(regression=lambda: [Case("old", 10, True)]))
    with pytest.raises(Problem, match="regression"):
        auto_research.run(
            policy(0, 1),
            {"ridge": lambda: policy(0, 1, 2, 10, 11)},
            previous=previous,
            development=DEV,
            validation=unexpected,
            study=Study(regression=(lambda: [new]) if new else None),
        )


def test_missing_goal_is_reported_before_research():
    with pytest.raises(Problem, match="feedback"):
        auto_research.run(unexpected, {}, previous={}, development=DEV, study=Study())
