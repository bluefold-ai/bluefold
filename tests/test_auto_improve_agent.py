import json
from pathlib import Path

import pytest

from bluefold.engine import Problem
from yoomi import api
from yoomi.auto_improve import compile_policy, run

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


def case(name, prompt, answer, actual=None, **extra):
    return dict(
        id=name, prompt=prompt, expected=answer, response=actual or answer, **extra
    )


@pytest.fixture
def tickets(place):
    rows = [
        case("a", "Replace torn luggage", "claims"),
        case("b", "Missing luggage report", "claims"),
        case("c", "Confirm departure", "schedule"),
        case("d", "Damaged luggage", "claims", "schedule"),
    ]
    api.import_agent_run(place, "main", rows)
    return rows


def test_local_diagnosis_and_no_side_effects(place, tickets):
    original = api.traces(place)
    diagnosis = api.agent_failure_analysis(place, "main")
    (group,) = diagnosis["groups"]
    assert group["code"] == "label_confusion" and group["cases"] == ["d"]
    assert group["support"] == 2 and group["controls"] == 1
    report = api.auto_improve_agent(place, "main", stamp=diagnosis["stamp"])
    assert report["development"]["fixed"] == ["d"] and report["decision"] == "validate"
    assert api.traces(place) == original
    apply = compile_policy(report["policy"])
    assert apply("What about my luggage?", "schedule") == "claims"
    assert apply("What about my luggage?", "other") == "other"
    assert apply("Check departure", "schedule") == "schedule"
    assert api.auto_improve_agent(place, "main", goal=75)["decision"] == "keep_baseline"
    with pytest.raises(Problem, match="Baseline changed"):
        api.auto_improve_agent(place, "main", stamp="stale")
    for invalid in [0, 33, False, 1.5]:
        with pytest.raises(Problem):
            api.auto_improve_agent(place, "main", trials=invalid)


def test_validation_never_selects_policy_or_hides_regressions(place, tickets):
    expected = api.auto_improve_agent(place, "main")["policy"]
    api.import_agent_run(
        place, "blind", [case("e", "Luggage collection times", "schedule")]
    )
    report = api.auto_improve_agent(place, "main", validation="blind")
    assert report["decision"] == "blocked" and report["policy"] == expected
    assert report["validation"]["regressed"] == ["e"]
    for i, row in enumerate(
        [case("a", "Other", "claims"), case("new", "Damaged LUGGAGE!!", "claims")]
    ):
        api.import_agent_run(place, str(i), [row])
        with pytest.raises(Problem, match="separate"):
            api.auto_improve_agent(place, "main", validation=str(i))


def test_insufficient_support_and_runtime_evidence(place):
    api.import_agent_run(place, "few", [case("1", "Please send", "mail", "hold")])
    plan = api.auto_improve_agent(place, "few")
    assert (
        plan["diagnosis"][0]["code"] == "sparse_label" and plan["stop"] == "no_evidence"
    )
    for i, flags in enumerate(
        [dict(capped=True), dict(verdict="fail"), dict(simulated=True)]
    ):
        api.import_agent_run(
            place, str(i), [case("a", "Send this", "mail", "hold", **flags)]
        )
        assert api.auto_improve_agent(place, str(i))["decision"] == "unsupported"
    assert api.agent_failure_analysis(place, "0")["groups"][0]["code"] == "truncated"


def test_workflow_diagnosis(place):
    api.example_traces(place)
    assert any(
        g["code"] == "reply_after_error"
        for g in api.agent_failure_analysis(place, "1.7")["groups"]
    )


def test_conflicting_rules_abstain():
    rules = [
        dict(source="route", target=t, term=w, kind="word")
        for t, w in [("car", "road"), ("rail", "train")]
    ]
    apply = compile_policy(dict(schema=1, rules=rules))
    assert apply("train and road", "route") == "route"
    with pytest.raises(Problem):
        compile_policy(dict(schema=1, rules=[dict(rules[0], kind="python")]))


def test_live_runner_rejects_overlap_and_drift(place, tickets):
    with pytest.raises(Problem, match="Provide only"):
        run(place, "main", lambda _: pytest.fail("called agent"), tickets)
    with pytest.raises(Problem, match="distinct"):
        run(
            place,
            "main",
            lambda _: pytest.fail("called agent"),
            [{k: tickets[0][k] for k in ("id", "prompt", "expected")}],
        )
    with pytest.raises(Problem, match="Baseline changed"):
        run(
            place,
            "main",
            lambda _: "changed",
            [dict(id="v", prompt="A separate case", expected="claims")],
        )


def test_live_runner_uses_prompts_only(place, tickets):
    seen = []

    def agent(q):
        seen.append(q)
        return (
            "claims"
            if q in {"Replace torn luggage", "Missing luggage report"}
            else "schedule"
        )

    report = run(
        place,
        "main",
        agent,
        [dict(id="v", prompt="Broken luggage", expected="claims")],
        rounds=2,
    )
    assert report["live"]["dev"]["fixed"] == ["d"]
    assert report["live"]["fresh"]["fixed"] == ["v"]
    assert report["live"]["fresh"]["status"] == "passed"
    assert len(seen) == 4 * 4 + 6
    assert all(isinstance(q, str) for q in seen)


def test_cli_study_without_mlx(place, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import auto_run

    api.import_agent_run(place, "review-528", auto_run.baseline())
    recorded = json.loads((auto_run.DATA / "report.json").read_text())
    replay = api.auto_improve_agent(place, "review-528")
    for k in ("before", "policy", "history", "development", "diagnosis"):
        assert replay[k] == recorded[k]
    assert replay["development"]["correct"] == 528
    assert [t["accepted"] for t in replay["history"]] == [False, True, False, True]
    assert api.auto_improve_agent(place, "review-528", trials=1)["stop"] == "budget"
    answers = json.loads((auto_run.DATA / "answers.json").read_text())
    pairs = auto_run.checked(auto_run.DATA / "fresh.json", auto_run.FRESH)
    validation = [
        case(f"AUTO-{i:02d}", q, y, a)
        for i, ((q, y), a) in enumerate(zip(pairs, answers, strict=True), 1)
    ]
    api.import_agent_run(place, "independent", validation)
    result = api.auto_improve_agent(place, "review-528", validation="independent")
    assert result["decision"] == recorded["decision"] == "blocked"
    assert result["validation"]["failed"] == recorded["live"]["fresh"]["remaining"]
    assert result["validation"]["correct"] == 69
