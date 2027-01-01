"""Offline controls for frozen CLI diagnostics. No archived weights or reserve needed."""

import json

import pytest

from examples.improvement import cli_benchmark as b
from examples.improvement import cli_benchmark_reader as reader
from yoomi import routing


def test_public_cases_cover_omissions_and_track_out_of_vocabulary_separately():
    data = b.training_cases(include_validation=False)
    labels = {r["expected"] for r in data["training"]}
    dev = reader._cases()
    b._balance(dev, labels, dict(direct=2, contrast=2))
    gaps = b._read(b._DATA / "unsupported.json")
    assert {r["expected"] for r in gaps} == b._catalog() - labels == {"auto-improve"}
    splits = dict(
        training=data["training"],
        old=data["development"],
        development=dev,
        gaps=gaps,
        original=b.cli_tasks.requests(),
        added=b.cli_workflows.requests(),
    )
    audit = b._audit(data, splits, None)
    assert audit["balanced"]["minSupport"] == 4
    assert audit["old"]["missingClasses"] == len(audit["formerlyMissing"]) == 14
    assert audit["balanced"]["developmentLabelMentions"] == 0
    assert audit["separation"]["nearPairs"] == 0
    assert audit["reserveDigest"] is None
    assert len(reader.requests()) == 195
    with pytest.raises(ValueError, match="count"):
        b._balance(dev[:-1], labels, dict(direct=2, contrast=2))


def test_optional_reserve_is_checked_and_never_exposed(tmp_path, monkeypatch):
    data = b.training_cases(include_validation=False)
    rows = [
        dict(
            id=f"secret{i}",
            input=f"classified {i}",
            expected=y,
            group=f"group{i}",
            kind=k,
        )
        for i, (y, k) in enumerate(
            (y, k)
            for y in sorted({r["expected"] for r in data["training"]})
            for k in ["direct", "contrast", "contextual"]
        )
    ]
    path = tmp_path / "private.json"
    b._save(path, rows)
    splits = dict(training=data["training"], development=reader._cases())
    with pytest.raises(ValueError, match="changed"):
        b._audit(data, splits, path)
    monkeypatch.setattr(b, "_RESERVE", b.hashlib.sha256(path.read_bytes()).hexdigest())
    report = b._audit(data, splits, path)
    assert "reserve" not in splits
    assert report["separation"]["splits"]["reserve"]["total"] == 114
    assert not any(x in json.dumps(report) for x in ("classified", "secret"))


def test_expansion_uses_same_floor_and_fast_answer_first():
    lists = []

    def quick(text):
        return routing.Fast("a", {}, context=(["a", "b"], True), cost=2)

    def slow(text, result):
        options, cached = result.context
        assert result.cost == len(options) and cached
        lists.append(options)
        return routing.Reranked(options[-1], 0.5 if len(options) == 2 else 0.6)

    policy = dict(variant=None, route=dict(threshold=0.6))
    result = b._probes("text", ["b", "c", "a"], quick, slow, policy)
    assert lists == [["a", "b"], ["a", "b", "c"]]
    assert result["compact"]["response"] == "a"
    assert result["wide"]["response"] == "c"
    lists.clear()
    b._probes("text", ["a", "b"], quick, slow, policy)
    assert len(lists) == 1


def test_attribution_assigns_each_miss_once_even_when_multiple_arms_succeed():
    rows, outputs = [], {}
    for i in range(7):
        key = str(i)
        rows.append(dict(id=key, expected="yes"))
        outputs[key] = dict(
            baseline=dict(response="yes" if i == 0 else "no"),
            candidate=dict(
                response="yes" if i == 6 else "no", specialist="yes" if i <= 1 else "no"
            ),
            compact=dict(response="yes" if i <= 2 else "no"),
            wide=dict(
                response="yes" if i <= 3 else "no",
                choices=["yes"] if i <= 4 else ["no"],
            ),
        )
    result = b._diagnose(rows, outputs)
    assert len(result["errors"]) == sum(result["errors"].values()) == 6
    assert sum(result["opportunities"].values()) == 6
    assert not b._diagnose(rows[-1:], outputs)["nextPilot"]


def test_pilot_rejects_an_overall_gain_with_one_lost_pass():
    cases = [dict(id=i, expected=v) for i, v in zip("abc", "yyn", strict=True)]
    results = [
        dict(id=i, baseline=dict(response="n"), candidate=dict(specialist="y"))
        for i in "abc"
    ]
    calls = [
        dict(id=i, proposal="y", advantage=1, verification="accepted") for i in "abc"
    ]
    report = b._review(cases, results, calls, 1)
    assert report["decision"] == "stop" and report["comparison"]["fixed"] == 2
    with pytest.raises(ValueError, match="every disagreement"):
        b._review(cases, results, calls[:-1], 1)
    with pytest.raises(ValueError, match="Inconsistent"):
        b._review(cases, results, calls, 2)


def test_reader_discards_external_overrides_and_exports_only_disagreements(monkeypatch):
    all_rows = reader.requests()
    ids = [r["id"] for r in all_rows]
    routes = [dict(id=k, baseline="watch", specialist="watch") for k in ids]
    routes[0]["specialist"] = "runs"
    assert reader.requests(routes) == all_rows[:1]
    assert all(set(r) == {"id", "input"} for r in all_rows)
    with pytest.raises(ValueError, match="Incomplete"):
        reader.requests(routes[:-1])
    wrong = [dict(id=k, prediction="runs") for k in ids]

    def verify(predict):
        assert predict(all_rows[0]["input"]) == "runs"
        assert predict(all_rows[-1]["input"]) == "watch"
        return {}

    monkeypatch.setattr(b.cli_tasks, "run", verify)
    monkeypatch.setattr(b.cli_workflows, "run", verify)
    for submission in (wrong, wrong[:1]):
        report = reader.evaluate(submission, routes)
        assert report["lookups"] == {"development": 1, "workflowSteps": 0}
    with pytest.raises(ValueError, match="requested"):
        reader.evaluate(wrong[1:], routes)
    with pytest.raises(ValueError, match="distinct"):
        reader.evaluate(wrong + wrong[:1])
