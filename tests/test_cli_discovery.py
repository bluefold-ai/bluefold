"""Paired research safeguards. No accelerator, public search or real holdout required."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.improvement import cli_discovery as cli
from examples.improvement import local_writer
from yoomi import routing


def sample(i, **fields):
    return dict(
        dict(
            id=str(i),
            expected="a",
            baseline="a",
            response="a",
            required=False,
            fast="b",
            ranked="a",
            switched=False,
            pairs=0,
            fixedPairs=0,
            elapsedMs=1.0,
            baselineMs=1.0,
        ),
        **fields,
    )


def test_net_gain_cannot_hide_a_regression_or_a_failed_reference():
    rows = [
        sample(0, response="b"),
        sample(1, baseline="b"),
        sample(2, baseline="b"),
        sample(3, baseline="b", required=True, response="b"),
        sample(4, baseline="b", fast="a", response="b"),
    ]
    report = cli.summarize(rows)
    assert report["fixed"] == ["1", "2"]
    assert report["regressed"] == ["0"]
    assert report["requiredFailed"] == ["3", "4"]
    assert len(report["reasons"]) == 2


def test_each_split_includes_bypasses_in_nearest_rank_p95_and_counts_all_calls():
    rows = [
        sample(
            i,
            elapsedMs=400 if i == 0 else 120,
            pairs=5 if i < 10 else 0,
            fixedPairs=4 if i < 10 else 0,
        )
        for i in range(20)
    ]
    assert not cli.summarize(rows)["reasons"]
    rows[1]["elapsedMs"] = 121
    rows[10]["pairs"] = 1
    assert set(cli.summarize(rows)["reasons"]) == {
        "P95 limit exceeded",
        "Rerank call limit exceeded",
        "Candidate scoring budget exceeded",
    }
    rows[0]["baselineMs"] = float("nan")
    with pytest.raises(ValueError):
        cli.summarize(rows)


def test_reservation_binds_digest_label_counts_and_normalized_inputs(
    tmp_path, monkeypatch
):
    path = tmp_path / "reserved.json"
    items = [dict(id=str(i), input=f"read {i}!", expected="r") for i in range(3)]
    path.write_text(json.dumps(items))
    monkeypatch.setattr(cli, "_CHECK", path)
    monkeypatch.setattr(cli, "_DIGEST", hashlib.sha256(path.read_bytes()).hexdigest())
    assert cli._fresh([], ["r"]) == items
    with pytest.raises(ValueError, match="three"):
        cli._fresh([], ["other"])
    for prior in (dict(id="x", input="READ   1"), dict(id="1", input="other")):
        with pytest.raises(ValueError, match="Repeated"):
            cli._fresh([prior], ["r"])
    path.write_text("[]")
    with pytest.raises(ValueError, match="changed"):
        cli._fresh([], ["r"])


def test_local_writer_no_prompt_in_argv_and_fail_closed(tmp_path, monkeypatch):
    binary = tmp_path / "llama-completion"
    model = tmp_path / "model"
    binary.touch()
    model.touch()

    def run(args, **kwargs):
        assert "SENSITIVE" not in str(args) and b"SENSITIVE" in kwargs["input"]
        assert "--offline" in args and "leak" not in kwargs["env"]
        return SimpleNamespace(stdout=b'{"x":1} [end of text]')

    monkeypatch.setenv("leak", "hidden")
    monkeypatch.setattr(subprocess, "run", run)
    assert json.loads(local_writer.generate(binary, model, "SENSITIVE")) == {"x": 1}
    with pytest.raises(ValueError):
        local_writer.generate(binary, model, "<|im_start|>")
    with pytest.raises(RuntimeError):
        local_writer.generate(binary, Path("absent-file"), "SENSITIVE")


def test_pre_call_document_switch_has_one_scoring_dispatch_and_no_reference_access(
    monkeypatch,
):
    calls = []

    def bind(policy, fast, rerank):
        def predict(pair):
            inp = fast(pair)
            answer = rerank(pair, inp.variants["compact"])
            return dict(response=answer.response, called=True, cost=2)

        return predict

    monkeypatch.setattr(routing, "bind", bind)

    def quick(text):
        assert text == "unseen"
        return routing.Fast(
            "a",
            {"agreement": 0},
            variants={"compact": routing.Expansion(2, (["a", "b"], True))},
        )

    def review(method, text, labels):
        calls.append((method, text, labels))
        return [1, 2]

    def slow(*args):
        pytest.fail("No extra rerank")

    args = dict(
        reference=lambda t: dict(response="a", called=True, cost=2),
        quick=quick,
        slow=slow,
        policy={},
        features=lambda *_: [0, [[1, 0], [1, 0], [0, 1], [0, 1]], [0, 1], False],
        labels=["a", "b"],
        semantic=None,
        ranking=dict(rule="unsupported-challenge", method="intent"),
        score=review,
    )
    row = dict(id="x", input="unseen", expected="a", required=False)
    pair = cli._measure([row], **args)[0]
    assert (
        pair["switched"]
        and pair["response"] == "b"
        and calls == [("intent", "unseen", ["a", "b"])]
    )
    with pytest.raises(ValueError, match="no longer matches"):
        cli._measure([dict(row, live=dict(response="b", called=True, cost=2))], **args)


def test_cross_check_does_not_leak_or_retry(monkeypatch):
    events = []
    monkeypatch.setattr(cli.cli, "_ordinary", lambda _: (None, None))
    monkeypatch.setattr(cli.cli_joint, "predictors", lambda *_: (None, None))
    monkeypatch.setattr(routing, "bind", lambda *_: None)

    def load(*args):
        events.append("opened")
        return [sample("v")]

    monkeypatch.setattr(cli, "_fresh", load)
    monkeypatch.setattr(cli, "_measure", lambda rows, **args: rows)
    args = dict(
        data=dict(training=[]),
        records=dict(
            development=[sample("d", baseline="b")],
            regression=[sample("r")],
            validation=[sample("p")],
        ),
        scorer=None,
        features=None,
        labels=None,
        fit=dict(selected=0, trials=[dict(correct=1, fixed=[0])], baseline=0),
        refined=dict(selected=None),
        score=None,
        policy=None,
    )
    args["fit"]["trials"][0]["fixed"] = []
    with pytest.raises(ValueError, match="exact development"):
        cli.evaluate(**args, check=True)
    assert not events
    args["fit"]["trials"][0]["fixed"] = [0]
    a, _ = cli.evaluate(**args)
    assert a["decision"] == "needs_validation" and not events
    b, rows = cli.evaluate(**args, check=True)
    assert events == ["opened"] and [r["id"] for r in rows["regression"]] == ["r", "p"]
    assert b["decision"] == "blocked" and b["reasons"] == ["No independent improvement"]


def test_stopping_does_not_load_a_planner_or_search(monkeypatch):
    def no(*a, **kw):
        pytest.fail("Research after stop")

    monkeypatch.setattr(cli.synthesis, "_implementation", no)
    outcome = cli.auto_research.plan_experiments(
        dict(action="stop"), generate=no, public=True
    )
    assert not outcome["designs"]
    task = dict(
        action="escalate", uncovered=["x"], limitsMissed=[], evidence=dict(absent=["x"])
    )
    plan = cli.auto_research.plan_experiments(task, budget=5)
    assert plan["designs"][-1]["recipe"]["scope"] == "missing"
    assert plan["evidence"]["sources"]


def test_research_fixture_integrity():
    labels = sorted(cli._catalog())
    data = cli.training_cases(include_validation=False)
    older = cli.cli_joint.history(data)
    prior = cli.cli_joint._fresh(data["training"] + data["development"] + older)
    current = cli._fresh(data["training"] + data["development"] + older + prior, labels)
    assert len(current) == 114
