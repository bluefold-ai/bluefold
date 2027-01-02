"""CPU controls for the common optimizer tournament and held-out evaluation."""

import itertools
from copy import deepcopy
from types import SimpleNamespace

import pytest

from bluefold.engine import Problem
from examples.improvement import policy_text as text
from examples.improvement import policy_trial as pt
from yoomi import policy_search as ps


def test_same_transform_for_queries_and_unseen_batches(monkeypatch):
    np = pytest.importorskip("numpy")
    train = [
        dict(input="v" + str(i), expected="a" if i % 2 == 0 else "b") for i in range(16)
    ]
    examples = {r["input"]: r["expected"] for r in train}
    examples.update({"test": "b", "next": "a", "label a": "a", "label b": "b"})

    def embed(folder, texts, cache):
        return np.array(
            [[1.0, 0.0] if examples[x] == "a" else [0.0, 1.0] for x in texts]
        ), {}

    monkeypatch.setattr(text, "embed", embed)
    predict, options, info = text.build(
        train, ["test", "next"] * 65, {"a": "label a", "b": "label b"}, None, None
    )
    assert info["classes"] == 2
    assert options["neighbors15"] == ["b", "a"] * 65
    for values in itertools.product(*text.SPACE.values()):
        assert predict(dict(zip(text.SPACE, values, strict=True))) == ["b", "a"] * 65
    with pytest.raises(Problem):
        predict(dict(text.BASELINE, description="unknown"))


def test_only_evaluator_observes_gold_labels():
    calls = []

    def predict(policy):
        calls.append(dict(policy))
        return ["n", "n"]

    rows = [dict(id="a", expected="n"), dict(id="b", expected="y")]
    seen = text.grader(rows, predict, {"description": ["n", "y"]})(text.BASELINE)
    assert calls == [text.BASELINE]
    assert [r["stage"] for r in seen] == ["passed", "description"]


def test_external_proposer_cannot_modify_history_or_repeat_an_evaluation():
    def submit(history):
        history[0].clear()
        return dict(a="on")

    args = (
        dict(a=("off", "on")),
        dict(a="off"),
        lambda p: [
            dict(id="x", passed=p["a"] == "on", stage="a", cost=1, critical=False)
        ],
    )
    options = dict(budget=ps.Budget(2, 1, 1, 10, 10), seed=3, method="external")
    report = ps.search(*args, **options, proposer=submit)
    assert report["selected"] == 1
    assert report["trials"][0]["policy"] == args[1]
    for bad in (None, lambda history: args[1], lambda history: dict(a="untrusted")):
        with pytest.raises(Problem):
            ps.search(*args, **options, proposer=bad)


def test_held_out_adapter_never_receives_search_callbacks(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    trace = []

    def task(name, args, *, final):
        trace.append(final)

        def grade(policy):
            return [
                dict(
                    id="X",
                    passed=policy["x"] == "yes",
                    critical=False,
                    cost=1,
                    stage="x",
                )
            ]

        return dict(x=("no", "yes")), dict(x="no"), grade, {}

    monkeypatch.setattr(pt, "_task", task)
    monkeypatch.setattr(pt, "METHODS", ("random", "yoomi"))
    monkeypatch.setattr(pt, "TASKS", ("trial",))
    monkeypatch.setattr(pt, "TRIALS", 2)
    monkeypatch.setattr(pt, "SEEDS", (101, 102))
    args = SimpleNamespace(folder=tmp_path)
    race = pt._race("trial", args)
    assert trace == [False]
    lock = pt._freeze(dict(trial=race))
    pt._save(tmp_path / "plan.json", dict(source=pt._sources()))
    pt._save(tmp_path / "frozen.json", lock)
    pt._save(tmp_path / "trial.json", race)
    args.digest = "wrong"
    with pytest.raises(ValueError, match="changed"):
        pt.assess(args)
    args.digest = pt._digest(tmp_path / "frozen.json")
    altered = deepcopy(race)
    altered["trials"]["random"][0]["evaluations"] = 42
    pt._save(tmp_path / "trial.json", altered)
    with pytest.raises(ValueError, match="changed"):
        pt.assess(args)
    assert trace == [False]
    pt._save(tmp_path / "trial.json", race)
    pt.assess(args)
    assert trace == [False, True]
    result = pt._read(tmp_path / "assessment.json")["trial"]
    assert result["methods"]["yoomi"]["protectedGains"] == 2
    assert result["vsYoomi"]["random"]["ties"] == 2
    with pytest.raises(FileExistsError):
        pt.assess(args)
    assert trace == [False, True]


def test_tpe_runs_the_same_number_of_distinct_trials():
    optuna = pytest.importorskip("optuna")
    space = pt.refund_env.SPACE
    limit = ps.Budget(16, 18, 5, 20, 20)
    result = ps.search(
        space,
        pt.refund_env.BASELINE,
        pt.refund_env.evaluate,
        budget=limit,
        method="external",
        proposer=pt._tpe(space, 123, limit),
        seed=123,
    )
    assert result["evaluations"] == 288
    assert len({tuple(sorted(r["policy"].items())) for r in result["trials"]}) == 16
    assert optuna.__version__
