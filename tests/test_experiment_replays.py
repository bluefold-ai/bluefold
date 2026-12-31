"""Exercise the public predictor API on saved measurements without a model."""

import json
from math import ceil
from statistics import median

import pytest

from examples.improvement import assistant
from examples.transfer import serving
from yoomi.experiment import Case, Goal, run


def replay(name, development, validation, readings, goal, metrics):
    before, after = {}, {}

    def load(rows):
        # The predictors can look up only the current split's recorded outputs.
        before.clear()
        after.clear()
        for row in rows:
            prompt = row["prompt"]
            before[prompt], after[prompt] = readings(row)
            yield Case(row.get("id", prompt), prompt, row["expected"])

    return run(
        before.__getitem__,
        {name: lambda: after.__getitem__},
        development=load(development),
        validation=lambda: load(validation()),
        check=lambda output, expected: output["answer"] == expected,
        metrics=metrics,
        goal=goal,
        budget=1,
    )


def assert_same_report(actual, original):
    # Check the new split metadata separately from the original scoring record.
    splits = actual.pop("splits")
    assert len(splits["development"]) == 64
    assert (
        len(set(splits["validation"])) == 2 * original["validation"]["metrics"]["total"]
    )
    assert all(len(key) == 64 for key in splits["validation"])
    # The predictor API also summarizes progress and counts required failures.
    assert actual.pop("progress")["metric"] == original["goal"]["metric"]
    for section in (
        actual["goal"]["maximums"],
        actual["baseline"],
        actual["history"][0]["metrics"],
        actual["validation"]["baseline"],
        actual["validation"]["metrics"],
    ):
        assert section.pop("requiredFailures") == 0
    assert actual == original


def test_desktop_replay_reproduces_the_entire_cli_decision():
    from yoomi import api

    report = api.run_goal_experiment(
        data=json.dumps(assistant.desktop_cases()),
        goal={"target": 100, "maxIncreasePct": {"calls": 0}},
        budget=1,
    )
    research = report.pop("research")
    assert research["diagnosis"]["status"] == "stop"
    assert not research["enabled"] and not research["proposals"]
    assert_same_report(report, assistant.assistant())


def test_cli_search_still_blocked_on_reserved_questions():
    data = json.loads(assistant.DATA.read_text(encoding="utf-8"))
    report = replay(
        "revised-search",
        data["known"],
        lambda: data["fresh"],
        lambda row: (
            dict(answer=row["before"], called=row["beforeCall"]),
            dict(answer=row["after"], called=row["afterCall"]),
        ),
        Goal(target=100, max_increase_pct={"calls": 0}),
        lambda outputs: {"calls": sum(o["called"] for o in outputs)},
    )
    assert report["decision"] == "blocked"
    assert_same_report(report, assistant.assistant())


def bookings(data, name):
    def readings(row):
        fresh, cached = row["fresh"], row[name]
        return (
            dict(fresh, build=0, identical=True),
            dict(
                cached,
                build=data["cacheBuildMs"][name],
                identical=cached["tokens"] == fresh["tokens"],
            ),
        )

    def metrics(outputs):
        samples = sorted(ms for o in outputs for ms in o["ms"])
        return dict(
            medianTtftMs=median(samples),
            p95TtftMs=samples[ceil(0.95 * len(samples)) - 1],
            sameTokens=sum(o["identical"] for o in outputs),
            cacheBuildMs=outputs[0]["build"],
        )

    return replay(
        name,
        data["development"],
        lambda: data["validation"],
        readings,
        serving.catalog.GOAL,
        metrics,
    )


@pytest.fixture
def recording():
    return json.loads((serving.HERE / "results.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("arm", ["cold", "transfer"])
def test_booking_cache_reproduces_paired_timings_and_token_parity(recording, arm):
    report = bookings(recording, recording["report"]["plan"][arm][0])
    assert report["decision"] == "review"
    assert_same_report(report, recording["report"][arm])


@pytest.mark.parametrize(
    "field,metric", [("answer", "accuracy"), ("tokens", "sameTokens")]
)
def test_cache_mismatch_stops_before_validation(recording, field, metric):
    del recording["validation"]
    name = recording["report"]["plan"]["transfer"][0]
    reply = recording["development"][0][name]
    reply[field] = reply[field][::-1]
    report = bookings(recording, name)
    assert report["decision"] == "keep_baseline" and report["validation"] is None
    assert f"{metric} below minimum" in report["history"][0]["reasons"]
