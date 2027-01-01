import json
from statistics import mean

import pytest

from examples.improvement import refund_env, serving, transfer55


def test_replays_use_whole_policies_only_and_never_deploy(monkeypatch):
    calls = []
    original = transfer55.optimization.run

    def watch(*args, **options):
        calls.append((options["objective"], options["limit"], set(options["cached"])))
        return original(*args, **options)

    monkeypatch.setattr(transfer55.optimization, "run", watch)
    report = transfer55.run()
    assert report == json.loads(json.dumps(report, allow_nan=False))
    assert report["evidence"] == "historical_replay" and not report["deployed"]
    assert calls == [
        ("quality", 0, {"guarded", "read-back", "resilient", "verified"}),
        ("cost", 0, {"cache-16", "cache-32"}),
    ]
    assert all(
        report[k]["development"]["selectiveTrials"] == 0 for k in ("refund", "serving")
    )


def test_refund_reports_extra_tool_use_and_critical_vetoes():
    refund = transfer55.run()["refund"]
    assert refund["selected"] == "verified"
    assert refund["costUnit"] == "tool calls"
    dev = refund["development"]
    assert dev["budget"] == 18 * refund_env.MAX_CALLS
    assert dev["scores"]["same-key"]["critical"] == 1
    assert dev["scores"]["same-key"]["blocked"]
    assert dev["scores"]["baseline"]["correct"] == 7
    assert dev["scores"]["verified"]["correct"] == 17
    assert dev["scores"]["verified"]["cost"] == 51
    held = refund["holdout"]
    assert held["decision"] == "improved"
    assert held["groupGain"] == 13 and held["cases"] == 14
    assert held["scores"]["baseline"]["cost"] == 18
    assert held["scores"]["verified"]["cost"] == 50
    assert held["scores"]["verified"]["critical"] == 0


def test_refund_only_checks_winner_and_never_retunes_after_critical(monkeypatch):
    evaluate = refund_env.evaluate
    held = []

    def inject_failure(policy, split):
        cases = evaluate(policy, split)
        if split == "holdout":
            held.append(policy)
            if policy != refund_env.BASELINE:
                cases[0].update(critical=True, passed=False)
        return cases

    monkeypatch.setattr(refund_env, "evaluate", inject_failure)
    report = transfer55.run()["refund"]
    assert held == [refund_env.BASELINE, report["policies"]["verified"]]
    assert report["holdout"]["decision"] == "blocked"


def test_cache_counts_one_build_per_standalone_batch_and_preserves_outputs():
    replay = transfer55.run()["serving"]
    data = json.loads((serving.HERE / "results.json").read_text(encoding="utf-8"))
    assert replay["selected"] == "cache-32"
    assert replay["validation"]["decision"] == "improved"
    for split in ("development", "validation"):
        result = replay[split]["scores"]
        for name, score in result.items():
            assert score["correct"] == score["sameTokens"] == 24
            warm = sum(mean(row[name]["ms"]) for row in data[split])
            assert score["cost"] == pytest.approx(
                warm + data["cacheBuildMs"].get(name, 0)
            )
            assert score["p95WarmMs"] <= result["fresh"]["p95WarmMs"]
        assert result["cache-32"]["cost"] < result["fresh"]["cost"]


@pytest.mark.parametrize("failure", ["tokens", "answer", "tail"])
def test_cache_vetoes_changed_outputs_and_slow_tail(failure):
    data = json.loads((serving.HERE / "results.json").read_text(encoding="utf-8"))
    arm = data["development"][0]["cache-32"]
    if failure == "tokens":
        arm["tokens"][0] += 1
    elif failure == "answer":
        arm["answer"] = "invalid"
    else:
        for row in data["development"][:2]:
            row["cache-32"]["ms"] = [60] * serving.ROUNDS
    arms, checks = transfer55._batch(data, "development", serving.CANDIDATES)
    dev = transfer55._choose(arms, "fresh", checks, budget=1000, objective="cost")
    assert dev["scores"]["cache-32"]["blocked"]
    assert dev["selected"] == "cache-16"
