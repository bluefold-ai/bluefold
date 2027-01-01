"""Paired agent checks and per-request resource budgets."""

import copy
import json

import pytest

from bluefold import api
from bluefold.agent_metrics import summarize
from bluefold.engine import Problem


def pair(name, before, after):
    change = "unknown" if "unknown" in (before["outcome"], after["outcome"]) else "same"
    return dict(name=name, before=before, after=after, change=change)


def test_refund_sample_keeps_execution_and_answer_scores_separate(place):
    api.example_traces(place)
    rows = api.compare_traces(place, "1.7", "1.8")
    saved = copy.deepcopy(rows)
    report = summarize(rows, deadline_ms=2000)
    assert (report["cases"], report["excluded"], report["fixed"], report["regressed"], report["unchanged"], report["unknown"]) == (8, 0, 2, 1, 5, 0)
    for side, count in (("before", 6), ("after", 7)):
        metrics = report[side]
        assert metrics["pass"] == count and metrics["withinBudget"] == 4
        assert metrics["elapsedCount"] == metrics["tokenCount"] == 8
        assert metrics["totalTokens"] == 5828 and metrics["tokensPerPass"] == 5828 / count
        assert metrics["p95Ms"] == 2750 and metrics["externalChecks"] == 0
        assert metrics["costCount"] == 0 and metrics["totalCostUsd"] is metrics["costPerPass"] is None
        assert summarize(rows, deadline_ms=2750)[side]["withinBudget"] == count
        assert summarize(rows, budget_usd=0)[side]["budgetUnknown"] == count
    assert report["rows"][-1] == dict(name="RF-018", change="fixed", before=dict(outcome="fail", budget="fail"),
                                      after=dict(outcome="pass", budget="fail"))
    assert rows == saved


def test_scorecard_preserves_original_labels_and_links_checks_to_cases(place):
    api.example_traces(place)
    stamp = api.regression_suite(place, "1.7")["stamp"]
    answers = [
        dict(id="RF-011", response="settled", verdict="fail", durationMs=0, costUsd=0),
        dict(id="RF-012", response="settled", verdict="pass", durationMs=10.5, costUsd=0.25),
        dict(id="RF-013", response="PRIVATE", costUsd=0.25),
    ]
    api.score_traces(place, "1.7", "next", stamp, answers)
    report = api.agent_scorecard(place, "1.7", "next", deadline_ms=10.5, budget_usd=0.25)
    assert report["cases"] == 3 and report["excluded"] == 5
    assert report["after"]["costPerPass"] == 0.5 and report["after"]["withinBudget"] == 1
    assert "PRIVATE" not in json.dumps(report)
    first, second, _, *missing = report["rows"]
    assert first["change"] == "unknown" and first["gradeChange"] == "regressed"
    assert first["evidenceReason"] == "check_unknown" and first["after"]["outcome"] == "pass"
    assert first["after"]["checked"] == first["after"]["budget"] == "fail"
    assert second["after"]["checked"] == second["after"]["budget"] == "pass"
    assert all(row["change"] == "missing" and row["after"] is None for row in missing)
    assert api.compare_traces(place, "1.7", "next")[0]["change"] == "same"
    with pytest.raises(Problem):
        api.agent_scorecard(place, "1.7", "next", require_checks="false")


def test_external_evidence_changes_paired_outcomes_and_missing_answers_still_cost():
    def scored(outcome, verdict):
        return dict(outcome=outcome, verdict=verdict, costUsd=0.25, inputTokens=3, outputTokens=1,
                    answerOnly=True, actual="PRIVATE", check=dict(id="task@1", fingerprint="same-rule"))

    rows = [
        pair("a", scored("pass", "pass"), scored("pass", "fail")),
        pair("b", scored("pass", "fail"), scored("pass", "pass")),
        pair("c", scored("pass", "unknown"), scored("pass", "pass")),
        pair("d", scored("unknown", "fail"), scored("unknown", "pass")),
        pair("e", scored("fail", "unknown"), scored("fail", "pass")),
        dict(name="missing", before=None, after=scored("pass", "pass"), change="missing"),
        dict(name="changed", before=scored("pass", "pass"), after=scored("fail", "fail"), change="changed"),
    ]
    report = summarize(rows)
    assert report["cases"] == 5 and report["excluded"] == 2
    assert [r["change"] for r in report["rows"]] == ["regressed", "fixed", "unknown", "unknown", "same"]
    assert report["unknown"] == 2
    assert "PRIVATE" not in json.dumps(report)
    assert report["before"] == {
        "pass": 1, "fail": 3, "unverified": 1, "withinBudget": 1, "budgetUnknown": 1,
        "externalChecks": 3, "elapsedCount": 0, "p95Ms": None, "tokenCount": 5, "costCount": 5,
        "totalCostUsd": 1.25, "costPerPass": 1.25, "totalTokens": 20, "tokensPerPass": 20,
    }
    assert report["after"]["tokensPerPass"] == 10 and report["after"]["costPerPass"] == 0.625


def test_require_checks_does_not_turn_proven_failures_into_unknown():
    rows = [pair("a", dict(outcome="pass"), dict(outcome="pass", verdict=None)),
            pair("b", dict(outcome="fail"), dict(outcome="pass", verdict="pass"))]
    assert summarize(rows)["before"]["pass"] == 1
    report = summarize(rows, require_checks=True)
    assert report["before"]["unverified"] == report["after"]["unverified"] == 1
    assert report["before"]["fail"] == report["after"]["pass"] == 1
    assert report["fixed"] == 0 and report["rows"][1]["gradeChange"] == "fixed"
    assert report["before"]["externalChecks"] == 0 and report["after"]["externalChecks"] == 1


def test_missing_measurements_are_not_free_and_a_known_overrun_is_decisive():
    traces = [dict(outcome="pass", durationMs=0, costUsd=0, inputTokens=0, outputTokens=0),
              dict(outcome="pass", durationMs=0, costUsd=None, inputTokens=10),
              dict(outcome="pass", durationMs=None, costUsd=0.25),
              dict(outcome="unknown", durationMs=0.1),
              dict(outcome="fail")]
    report = summarize([pair(str(i), t, t) for i, t in enumerate(traces)], deadline_ms=0, budget_usd=0)
    assert [r["before"]["budget"] for r in report["rows"]] == ["pass", "unknown", "fail", "fail", "fail"]
    side = report["before"]
    assert side["withinBudget"] == side["budgetUnknown"] == 1
    assert side["elapsedCount"] == 3 and side["p95Ms"] == 0.1
    assert side["tokenCount"] == 1 and side["costCount"] == 2
    assert side["tokensPerPass"] is side["totalTokens"] is side["costPerPass"] is side["totalCostUsd"] is None


def test_empty_sample_zero_resources_and_no_passes():
    empty = summarize([])["before"]
    assert empty["p95Ms"] is empty["totalTokens"] is empty["totalCostUsd"] is None
    free = dict(outcome="pass", costUsd=0, inputTokens=0, outputTokens=0)
    rows = [pair(str(i), free, dict(free, outcome="fail", durationMs=i)) for i in range(1, 21)]
    result = summarize(rows)
    assert result["before"]["costPerPass"] == result["before"]["tokensPerPass"] == 0
    assert result["after"]["totalCostUsd"] == result["after"]["totalTokens"] == 0
    assert result["after"]["costPerPass"] is result["after"]["tokensPerPass"] is None
    assert result["after"]["p95Ms"] == 19


@pytest.mark.parametrize("bad", [True, False, "0", [], -0.1, float("nan"), float("inf"), 2**53, 10**400])
def test_invalid_caps(bad):
    for key in ("deadline_ms", "budget_usd"):
        with pytest.raises(Problem):
            summarize([], **{key: bad})


# Issue #12. The task 7 rows compare two grades of one episode, not two agents.
# Source: ankitgoelcmu/faultline-agent@2a16d6e, reproduce/paper1-replay/results/full/episodes.jsonl
# Each airline state has one database hash and no user database. Check metadata is synthetic.
@pytest.mark.parametrize(
    ("schedule", "live_grade", "live_hash", "replay_hash"),
    [
        ("uniform", "pass", "0087f8266f0f2fc2091ee4fabd9c137ed8b6c8751df09ec4f650756e4ae0ccf7",
         "f1cd9c1b189ff04ae1dc27fa7d250f201b1dc09bf883fb933c24d8b31a8ac731"),
        ("bursty", "fail", "415f67078b7b11e9dd50c842fd6bf871a0942d8b50556d44978de08670e50424",
         "f7ace87c361f7297b3185bfac1467450a029836d511175ce1857d665557124e9"),
    ],
)
def test_task_7_replay_divergence_is_not_an_agent_change(schedule, live_grade, live_hash, replay_hash):
    check = dict(name="Final database state", id="db-state@1", fingerprint="airline-7-gold-v1")
    live = dict(outcome="pass", verdict=live_grade, check=check, state=dict(source="live", fingerprint=live_hash))
    replay = dict(outcome="pass", verdict="fail", check=check, state=dict(source="replay", fingerprint=replay_hash))
    report = summarize([pair(f"airline-7-idempotent-{schedule}-1", live, replay)], require_checks=True)

    row, = report["rows"]
    assert (row["before"]["outcome"], row["after"]["outcome"]) == (live_grade, "fail")
    assert report["fixed"] == report["regressed"] == report["unchanged"] == 0
    assert row["change"] == "unknown"
    assert row["stateComparison"] == "different"
    assert row["checkComparison"] == "same"


def test_passing_a_weaker_save_check_is_not_a_fix():
    # Candidate B keeps the answer, state and check label, but only checks the reply format.
    check = dict(name="Save item", id="save@1", fingerprint="read-back-item")
    before = dict(outcome="pass", actual='{"status":"saved"}', verdict="fail", check=check,
                  state=dict(source="live", fingerprint="empty-store"))
    after = dict(before, verdict="pass", check=dict(check, fingerprint="reply-format"))
    report = summarize([pair("save-1", before, after)], require_checks=True)

    row, = report["rows"]
    assert (row["before"]["outcome"], row["after"]["outcome"]) == ("fail", "pass")
    assert report["fixed"] == 0
    assert row["change"] == "unknown"
    assert row["stateComparison"] == "same"
    assert row["checkComparison"] == "changed"
