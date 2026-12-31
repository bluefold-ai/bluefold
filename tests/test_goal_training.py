"""Real background training, the project trainer boundary and the validation gate."""

import json
import time
from pathlib import Path

import pytest

from bluefold import api, platforms, projects, server
from bluefold.engine import Problem, tasks
from bluefold.engine.files import home
from yoomi import experiment, text_trainer

custom = pytest.mark.skipif(
    platforms.WINDOWS, reason="Project Python trainers use WSL on Windows."
)


def setup(**changes):
    request = api.goal_training_example()
    request.pop("starter")
    request["data"] = json.dumps(json.loads(request["data"]) | changes)
    return request


def trainer(place, source=None, **changes):
    folder = projects.remember(place / "work")["folder"]
    path = Path(folder) / "trainer.py"
    path.write_text(source or api.goal_training_example()["starter"], encoding="utf-8")
    return dict(setup(**changes), project=folder, trainer="trainer.py")


def start(args):
    plan = api.preview_goal_training(**args)
    return api.start_goal_training(
        **args, stamp=plan["stamp"], approved=bool(args.get("trainer"))
    )


def complete(args, state="done"):
    row = api.task(start(args)["id"], wait=15)
    assert row["state"] == state, row
    if state != "done":
        return row
    return row, api.goal_training_result(row["id"], project=args.get("project"))


def test_desktop_fit_propose_validate_and_reload_an_actual_model():
    assert {
        "goal_training_example",
        "preview_goal_training",
        "start_goal_training",
        "goal_training_result",
        "goal_training_runs",
        "goal_training_model",
    } <= server.CALLS
    preview = api.preview_goal_training(**setup())
    assert preview["training"] == 4 and "baseline" not in preview
    assert api.goal_training_runs() == []
    task, report = complete(setup())
    assert task["result"]["hasModel"] and task["done"] == 2 and task["total"] == 4
    assert api.goal_training_runs() == [task]
    assert report["training"]["dynamic"] and report["example"]
    first, generated = report["training"]["trials"]
    assert not first["generated"] and generated["generated"] and generated["reason"]
    assert generated["name"] == report["selected"] == "char-3-512"
    assert report["decision"] == "review" and report["stop"] == "goal"
    assert (
        report["baseline"]["correct"] == 3
        and report["history"][-1]["metrics"]["correct"] == 4
    )
    assert report["validation"]["metrics"]["correct"] == 2
    model = api.goal_training_model(task["id"])
    assert model["config"] == generated["config"]
    loaded = text_trainer.load_model(model)
    assert loaded("track more parcels")["response"] == "shipping"
    assert loaded("invoice payments")["response"] == "billing"
    assert not (home() / "goal-training-history.json").exists()
    assert not (tasks.place(task["id"]) / "request.json").exists()
    for private in ("find card payment", "missing parcels", "get parcel status"):
        assert private not in json.dumps([task, report, model])


def test_static_only_budget_required_validation_and_model_gating():
    for request, stop in [
        (dict(setup(), dynamic=False), "exhausted"),
        (dict(setup(), budget=1), "budget"),
    ]:
        task, report = complete(request)
        assert report["stop"] == stop and len(report["history"]) == 1
        assert report["decision"] == "keep_baseline" and report["validation"] is None
        assert not task["result"]["hasModel"]
    task, report = complete(setup(candidates=[], validation=[]))
    assert (
        report["decision"] == "needs_validation"
        and report["training"]["trials"][0]["generated"]
    )
    assert len(report["history"]) == 1
    with pytest.raises(Problem):
        api.goal_training_model(task["id"])
    held = [
        {"id": "x", "input": "lost parcels", "expected": "billing", "required": True}
    ]
    task, report = complete(setup(validation=held))
    assert report["decision"] == "blocked" and report["progress"]["validation"][
        "requiredFailed"
    ] == ["x"]
    assert len(report["history"]) == 2
    assert not (tasks.place(task["id"]) / "model.json").exists()


def test_early_stop_never_builds_challengers_or_uses_validation():
    task, report = complete(dict(setup(), goal={"target": 75}))
    assert not report["history"] and not report["validation"] and task["done"] == 0
    assert report["decision"] == "keep_baseline" and report["stop"] == "goal"


def test_training_history_requires_same_configuration_profile_and_scope(place):
    a, b, c = [projects.remember(place / p)["folder"] for p in "abc"]
    methods = json.loads(setup()["data"])["candidates"]
    methods.append({"name": "fragments", "config": {"unit": "char", "ngram": 3}})
    args = dict(setup(example=False, candidates=methods), history=True, dynamic=False)
    for p in [a, b]:
        complete(dict(args, project=p))
    plan = api.preview_goal_training(**args, project=c)
    assert plan["plan"]["transfer"] == ["fragments", "word-2-512"]
    task, report = complete(dict(args, project=c, budget=1))
    assert report["decision"] == "review" and report["plan"] == plan["plan"]
    assert api.goal_training_runs(a)[0]["id"] != task["id"]
    for fn in (api.goal_training_model, api.goal_training_result):
        for bad in (a, None):
            with pytest.raises(Problem):
                fn(task["id"], bad)
        with pytest.raises(Problem):
            fn("../other", c)
    methods[-1]["config"]["ngram"] = 4
    changed = api.preview_goal_training(
        **setup(example=False, candidates=methods), project=c, history=True
    )
    assert changed["plan"]["applicability"]["decision"] == "explore"
    memory = (home() / "goal-training-history.json").read_text()
    assert all(s not in memory for s in (a, "invoice", "fragments", "v1", "features"))


@pytest.mark.parametrize(
    "change",
    [
        dict(training=[]),
        dict(development=[]),
        dict(executable="bad"),
        dict(trainer="run.py"),
        dict(baseline={"maxFeatures": False}),
        dict(candidates=[{"name": "other", "config": {}}]),
        dict(candidates=[{"name": "baseline", "config": {"ngram": 2}}]),
        dict(candidates=[{"name": "x", "config": {"unit": "word"}, "command": []}]),
        dict(
            validation=[
                dict(id="x", input="find card payment", expected="another label")
            ]
        ),
        dict(
            development=[
                dict(id="t1", input="another question", expected="another label")
            ]
        ),
        dict(metrics={"ms": "max"}),
        dict(metrics={"features": "eval"}),
    ],
)
def test_invalid_data_cannot_start_a_job(change):
    with pytest.raises(Problem):
        api.preview_goal_training(**setup(**change))
    assert api.goal_training_runs() == []


@pytest.mark.parametrize(
    "opts",
    [
        dict(timeout=0),
        dict(timeout=True),
        dict(budget=0),
        dict(dynamic=1),
        dict(history=True),
        dict(trainer="anything.py"),
        dict(goal={"maximums": {"requiredFailures": 1}}),
        dict(goal={"metric": "speed"}),
        dict(timeout=86401),
        dict(project="../outside"),
    ],
)
def test_invalid_setup_is_rejected(opts):
    with pytest.raises(Problem):
        api.preview_goal_training(**(setup() | opts))


@custom
def test_review_is_required_and_approval_is_bound_to_source_data_goal_and_budget(place):
    marker = place / "preview-should-not-import"
    args = trainer(
        place,
        f'open({str(marker)!r},"w").close()\n' + api.goal_training_example()["starter"],
    )
    preview = api.preview_goal_training(**args)
    assert preview["trainer"]["canPropose"] and preview["trainer"]["canExport"]
    assert not marker.exists()
    for approval in (False, 1, "yes"):
        with pytest.raises(Problem, match="approve"):
            api.start_goal_training(**args, stamp=preview["stamp"], approved=approval)
    for edit in (
        {"budget": 1},
        {"dynamic": False},
        {"goal": {}},
        {"timeout": 1},
        {"data": setup(validation=[])["data"]},
    ):
        with pytest.raises(Problem, match="changed"):
            api.start_goal_training(
                **(args | edit), stamp=preview["stamp"], approved=True
            )
    Path(args["project"], "trainer.py").write_text(
        preview["trainer"]["source"] + "\n# edited"
    )
    with pytest.raises(Problem, match="changed"):
        api.start_goal_training(**args, stamp=preview["stamp"], approved=True)
    assert not marker.exists() and not api.goal_training_runs(args["project"])
    assert complete(args)[1]["decision"] == "review"
    assert marker.exists()


@custom
def test_live_custom_trainer_receives_only_allowed_inputs_and_never_refits_winner(
    place,
):
    source = """
built = []
def train(training, config):
    assert training == [{"id":"train","input":3,"expected":6}]
    scale = config["scale"]
    assert scale not in built
    built.append(scale)
    def predict(x):
        assert type(x) is int
        return {"response": scale*x, "work":scale}
    predict.scale = scale
    return predict

def propose(feedback):
    assert set(feedback["configs"]) == {"baseline","triple"}
    assert feedback["remaining"] == 3 and feedback["failed"] == ["dev"]
    assert feedback["history"][0]["name"] == "triple"
    assert "hidden" not in str(feedback)
    return {"name":"double", "config":{"scale":2}, "reason":"Use the slope from the training pair."}

def export_model(predictor):
    return {"scale":predictor.scale, "built":built}
"""
    args = trainer(
        place,
        source,
        training=[dict(id="train", input=3, expected=6)],
        development=[dict(id="dev", input=4, expected=8)],
        validation=[dict(id="hidden", input=8, expected=16)],
        metrics={"work": "max"},
        baseline=dict(scale=1),
        candidates=[dict(name="triple", config=dict(scale=3))],
    )
    task, report = complete(args)
    assert report["decision"] == "review"
    assert api.goal_training_model(task["id"], args["project"]) == {
        "scale": 2,
        "built": [1, 3, 2],
    }
    assert [row["name"] for row in report["history"]] == ["triple", "double"]


@custom
def test_static_adapter_without_hooks_and_invalid_proposals(place):
    source = 'def train(training, config):\n    return lambda x: {"response":"billing", "features":1}\n'
    args = trainer(place, source)
    with pytest.raises(Problem, match="propose"):
        api.preview_goal_training(**args)
    assert complete(dict(args, dynamic=False))[1]["decision"] == "keep_baseline"
    args = trainer(
        place,
        source
        + """
def propose(feedback):
    return {"name":"repeat","reason":"same","config":feedback["configs"]["baseline"]}
""",
    )
    assert "different model" in complete(args, "failed")["reason"]


@custom
def test_timeout_and_explicit_cancellation_interrupt_python_training(place):
    marker = place / "running"
    args = trainer(
        place,
        f"""
import time
def train(training, config):
    open({str(marker)!r},"w").close()
    time.sleep(120)
""",
    )
    args["dynamic"] = False
    timed = complete(dict(args, timeout=1), "failed")
    assert timed["code"] == "too_long"
    marker.unlink(missing_ok=True)
    task = start(args)
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    stopped = api.cancel(task["id"])
    assert marker.exists() and stopped["state"] == "cancelled"
    assert not (tasks.place(task["id"]) / "model.json").exists()
    assert not (tasks.place(task["id"]) / "request.json").exists()


def test_observer_receives_only_isolated_development_decisions(tmp_path):
    cases = [experiment.Case("d", 2, 2)]
    log = []

    def observer(row):
        assert "validation" not in row
        log.append(row["name"])
        row.clear()

    history = experiment.History(
        "one", "v1", tmp_path / "local.json", context={"domain": "numbers"}
    )
    methods = {"copy": lambda: int}
    expected = history.plan(methods)
    result = experiment.run(
        lambda n: 0,
        methods,
        development=cases,
        on_trial=observer,
        history=history,
        expected_plan=expected,
    )
    assert log == ["copy"] and result["history"][0]["accepted"]
    with pytest.raises(Problem, match="plan changed"):
        experiment.run(
            lambda n: pytest.fail(),
            methods,
            development=cases,
            history=history,
            expected_plan=expected,
        )
    with pytest.raises(Problem):
        experiment.run(int, methods, development=cases, on_trial=42)


def test_cli_classifier_training_uses_no_recorded_predictions_and_preserves_all_passes():
    from examples.improvement.assistant import training_cases

    data = training_cases()
    assert [len(data[k]) for k in ("training", "development", "validation")] == [
        228,
        216,
        96,
    ]
    assert all(
        set(row) == {"id", "input", "expected"}
        for part in ("training", "development", "validation")
        for row in data[part]
    )
    args = dict(data=json.dumps(data), goal={}, budget=8, dynamic=True)
    _, short = complete(dict(args, budget=2))
    assert short["decision"] == "keep_baseline" and short["validation"] is None
    task, report = complete(args)
    assert report["baseline"]["correct"] == 155
    assert report["history"][:2] == short["history"]
    source, repair = report["history"][1:3]
    assert source["metrics"]["correct"] == 159 and not source["accepted"]
    assert len(source["fixed"]) == 10 and len(source["regressed"]) == 6
    assert report["selected"] == repair["name"] and repair["accepted"]
    assert repair["repair"] == dict(
        source=source["name"],
        retained=source["fixed"],
        recovered=source["regressed"],
        unresolved=[],
        dropped=[],
        introduced=[],
    )
    assert repair["metrics"]["correct"] == 165 and not repair["regressed"]
    assert report["decision"] == "review"
    assert report["validation"]["baseline"]["correct"] == 54
    assert report["validation"]["metrics"]["correct"] == 58
    assert not report["validation"]["regressed"]
    # The saved classifier must reproduce the exact development decisions.
    model = text_trainer.load_model(api.goal_training_model(task["id"]))
    missed = [
        r["id"]
        for r in data["development"]
        if model(r["input"])["response"] != r["expected"]
    ]
    assert missed == report["progress"]["development"]["failed"]


@custom
def test_custom_proposal_can_request_the_same_repair_guard(place):
    args = trainer(
        place,
        """
def train(training, config):
    return lambda x: {"response": x in config["labels"]}

def propose(feedback):
    assert len(feedback["history"]) == 1
    return dict(name="combined", repairOf="wider", config={"labels": ["a", "b", "c"]},
                reason="Combine both classifiers.")
""",
        baseline={"labels": ["a"]},
        candidates=[{"name": "wider", "config": {"labels": ["b", "c"]}}],
        metrics={},
        development=[dict(id=x, input=x, expected=True) for x in "abc"],
        validation=[],
    )
    _, report = complete(args)
    assert report["decision"] == "needs_validation"
    assert report["selected"] == "combined"
    assert report["history"][-1]["repair"]["recovered"] == ["a"]
    assert report["history"][-1]["repair"]["retained"] == ["b", "c"]


@custom
def test_export_failure_leaves_a_completed_report_and_no_model(place):
    starter = api.goal_training_example()["starter"]
    source = (
        starter.split("def export_model(")[0]
        + """def export_model(model):
    raise RuntimeError('export failure containing private data')
"""
    )
    args = trainer(place, source)
    task, report = complete(args)
    assert report["validation"]["accepted"] and report["decision"] == "review"
    assert report["training"]["exportWarning"] and not report["training"]["hasModel"]
    assert "private data" not in json.dumps(report)
    with pytest.raises(Problem):
        api.goal_training_model(task["id"], args["project"])
