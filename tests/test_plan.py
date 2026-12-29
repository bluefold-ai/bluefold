import json
import re

import pytest

from bluefold import api, plan
from bluefold.engine import Problem

from .conftest import write
from .test_improve import done


def row(run="run-0001", ended="done", right=20, rows=30, **settings):
    s = {**dict(epochs=1.0, maxSteps=100, batch=4, learningRate=2e-4, loraR=16, loraAlpha=32, maxLength=1024, seed=42), **settings}
    return dict(run=run, endedBy=ended, reason="It stopped", settings=s, answers=dict(practice=dict(rows=rows, matches=right)) if right is not None else None)


def changes(last, top, checks, follows=False):
    return [c for _, base, c in plan.ideas(last, top, checks, follows) if base]


def test_the_order_follows_the_numbers():
    top = row()
    up, down, double, half = dict(learningRate=6e-4), dict(learningRate=6.7e-5), dict(loraR=32, loraAlpha=64), dict(loraR=8, loraAlpha=16)
    # It had not risen at the end, whether it still fell or not: longer first.
    for end in (1.5, 1.99, 2.0, 2.03):
        assert changes(top, top, [[0, 3.0], [50, 2.0], [100, end]]) == [dict(maxSteps=200), up, down, double, half]
    assert changes(top, top, [[0, 3.0], [50, 2.0], [100, 1.5]], follows=True)[0] == dict(epochs=2.0)
    # Lowest in the middle: end there.
    assert changes(top, top, [[0, 3.0], [50, 1.0], [100, 1.5]]) == [dict(maxSteps=50), up, down, double, dict(maxSteps=200), half]
    # It was never better than before training, or nothing was measured.
    for checks in ([[0, 3.0], [50, 4.0], [100, 5.0]], []):
        assert changes(top, top, checks) == [up, down, double, dict(maxSteps=200), half]
    assert dict(loraR=0, loraAlpha=1) not in changes(top, row(loraR=1, loraAlpha=2), [])


def test_the_last_step_alone_says_nothing():
    """The last check can come one step after the one before it, as in this real run of 78 steps. Twice as long made it right."""
    top = row()
    assert changes(top, top, [[0, 6.35], [63, 0.1658], [70, 0.172], [77, 0.158], [78, 0.168]])[0] == dict(maxSteps=200)
    assert changes(top, top, [[0, 6.35], [63, 0.1658], [70, 0.158], [77, 0.165], [78, 0.168]])[0] == dict(maxSteps=70)  # higher at both checks of the end
    assert changes(top, top, [[0, 6.35], [70, 0.158], [77, 0.157], [78, 0.168]])[0] == dict(maxSteps=200)


def test_nothing_left_to_show():
    top = row(right=30)
    (reason, base, change), = plan.ideas(top, top, [], False)
    assert base is change is None and reason == "run-0001 already gets every practice question right, so these questions cannot show anything better."


@pytest.mark.parametrize("ended, change", [("out_of_memory", dict(batch=2)), ("not_a_number", dict(learningRate=5e-5)), ("time_limit", dict(maxSteps=50)), ("tool_failed", None)])
def test_a_first_run_that_did_not_finish(ended, change):
    last = row(ended=ended, right=None)
    found = list(plan.ideas(last, None, [], False))
    assert [c for _, base, c in found if base] == ([change] if change else [])
    assert found[-1] == ("run-0001 did not finish, and other settings will not change that: It stopped", None, None)


@pytest.mark.parametrize("by_rows", [True, False], ids=["by its rows", "by its steps"])
def test_a_whole_improvement_without_an_agent(new, place, by_rows):
    # A third of the practice questions stays wrong in the stand-in, so the practice loss decides. It falls with every step.
    write(place / "practice.jsonl", [{"prompt": f"practice question {i}", "response": "yes" if i % 3 else "maybe"} for i in range(30)])
    new("--epochs", 1) if by_rows else new()
    task = done(api.improve(".", "run-0001", runs=2, minutes=5))
    assert task["state"] == "done", task
    session = api.improvements(".")[0]
    assert (session["agent"], session["agentName"], session["best"]) == ("fixed", "Fixed plan", "run-0003")
    assert [r["changed"] for r in session["rounds"]] == ([{"epochs": 2.0}, {"epochs": 4.0}] if by_rows else [{"maxSteps": 20}, {"maxSteps": 40}]) and [r["settings"]["maxSteps"] for r in api.runs(".")] == [10, 20, 40]
    assert "had not risen" in session["rounds"][0]["reason"] and "The runs are used up. run-0003 did best, with 20 of 30 practice answers right." in session["sentence"]
    assert api.sent_to_agent(".", session["id"], 1)["sent"] == "Nothing was sent. The fixed plan is part of Loopomi."
    # The same runs give the same plan, and what was tried is not tried again.
    task = done(api.improve(".", "run-0003", runs=1))
    assert api.runs(".")[-1]["settings"]["maxSteps"] == 80 and task["state"] == "done"


def test_it_stops_when_everything_is_right(new):
    new()
    task = done(api.improve(".", "run-0001", runs=5))
    assert task["result"]["runs"] == [] and re.match(r"run-0001 already gets every practice question right.* run-0001 did best", task["result"]["sentence"])


def test_it_reads_no_goal(new):
    new()
    for more in (dict(goal="Short answers"), dict(examples=3), dict(model="x")):
        with pytest.raises(Problem, match="The fixed plan reads no goal"):
            api.improve(".", "run-0001", **more)
    assert json.dumps(api.test_agent("fixed"))
