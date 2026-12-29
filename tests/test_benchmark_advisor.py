"""Approvals for serving advice stay local until an explicit request for the exact preview."""

import json

import pytest

from bluefold import (
    agents,
    api,
    benchmark_transport,
    benchmarks,
    diagnosis,
    platforms,
    traces,
)
from bluefold.engine import Problem, tasks

ADVICE = dict(observation="Two correct replies missed the budget at load four.",
              hypothesis="Overlapping requests may delay the first token.", alternative="Cache state may differ.",
              experiment="Test concurrency three on the same workload.",
              verification="Require no lost passes and P95 at or below 250 ms.", evidence=[3, 5])


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("No unapproved agent, model or benchmark calls")

    monkeypatch.setattr(platforms, "WINDOWS", False)
    monkeypatch.setattr(agents, "ask", refuse)
    monkeypatch.setattr(benchmark_transport, "open_target", refuse)
    monkeypatch.setattr(tasks, "begin", refuse)


def request(project="", id="example", settings=None, question="goodput"):
    if settings is None:
        settings = api.benchmark_example()["optimization"]["settings"]
    packet = api.benchmark_advisor_preview(project, id, settings, question)
    assert packet["rows"] == json.loads(packet["message"].split("\n\n")[-1])["rows"]
    return dict(project=project, id=id, settings=settings, question=question, stamp=packet["stamp"],
                preview=packet["message"], agent="selected", model="small", effort="low", approved=True)


def test_preview_replays_the_displayed_limits_and_sends_only_after_approval(monkeypatch, place):
    monkeypatch.setattr(traces, "store", lambda *args, **kwargs: pytest.fail("Example accessed a project"))
    args = request()
    facts = json.loads(args["preview"].split("\n\n")[-1])
    assert facts["simulated"] and facts["suggestedLoad"] == 3
    assert facts["rows"][2]["recommended"]
    assert facts["rows"][4]["latePasses"] == 2 and facts["rows"][4]["inBudgetPasses"] == 6
    assert facts["rows"][5]["lost"] == 1 and facts["rows"][5]["passed"] == 7
    assert all(x not in args["preview"] for x in ["RF-001", "refund", "settled", "Receipt", "BF16", "INT4"])
    settings = dict(args["settings"], levels=[1, 2, 3, 4], maxP95Ms=300)
    relaxed = json.loads(request(settings=settings, question="latency")["preview"].split("\n\n")[-1])
    assert len(relaxed["rows"]) == 8 and relaxed["rows"][6]["latePasses"] == 0 and relaxed["rows"][6]["recommended"]
    for change in [dict(approved=False), dict(approved=1), dict(stamp="old"), dict(preview="changed"),
                   dict(question="quality"), dict(question="PRIVATE"), dict(question=[]), dict(settings=settings),
                   dict(settings=dict(settings, labels="PRIVATE")), dict(settings=dict(settings, stream=False)),
                   dict(settings=dict(settings, levels=[1])), dict(project="changed"), dict(model="--flag")]:
        with pytest.raises(Problem):
            api.review_benchmark(**(args | change))

    def respond(agent, prompt, schema, *, model, effort, role, use, keep_out):
        assert (agent, model, effort, role, use) == ("selected", "small", "low", diagnosis.ROLE, "analysis")
        assert prompt == args["preview"] and set(schema["required"]) == set(ADVICE)
        assert place / "home" in keep_out and not schema["additionalProperties"]
        return dict(answer=ADVICE)

    monkeypatch.setattr(agents, "ask", respond)
    assert api.review_benchmark(**args) == ADVICE


def test_native_windows_cannot_send(monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    with pytest.raises(Problem) as exc:
        api.review_benchmark(**request())
    assert exc.value.code == "not_supported"


@pytest.mark.parametrize("patch", [
    dict(evidence=[]), dict(evidence=[0]), dict(evidence=[True]), dict(evidence=[7]), dict(evidence=[1, 1]),
    dict(evidence=[1, 2, 3, 4]), dict(experiment=" "), dict(hypothesis="x" * 901), dict(command="run"),
])
def test_rejects_unknown_rows_or_invalid_advice(monkeypatch, patch):
    monkeypatch.setattr(agents, "ask", lambda *args, **kwargs: dict(answer=ADVICE | patch))
    with pytest.raises(Problem) as exc:
        api.review_benchmark(**request())
    assert exc.value.code == "agent_reply"


def test_saved_sweep_omits_private_fields_and_binds_all_measurements(place, monkeypatch):
    # Write the example timings to the actual benchmark store without contacting a model.
    sample = api.benchmark_example()["optimization"]
    settings = sample["settings"]
    api.import_agent_run(place, "PRIVATE_suite", [
        dict(id=f"PRIVATE_{i}", prompt=f"PRIVATE_prompt_{i}", expected="PRIVATE_label", response="PRIVATE_prior")
        for i in range(8)
    ])
    target = dict(model="PRIVATE_model", host="PRIVATE_host")
    monkeypatch.setattr(benchmark_transport, "describe", lambda _: target)
    monkeypatch.setattr(tasks, "begin", lambda *args, **kwargs: None)
    side = dict(target={}, servingNote="PRIVATE_note", quantization="PRIVATE_label")
    config = dict(version="PRIVATE_suite", optimization=settings, before=side, after=side)
    key = api.run_benchmark(place, config, api.benchmark_preview(place, config)["stamp"], approved=True)["id"]
    with pytest.raises(Problem):
        request(place, key, settings)
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, key)
        sample["levels"][0]["summary"]["before"].update(p95TpotMs="PRIVATE_metric", gpu={"name": "PRIVATE_gpu"})
        benchmarks.update(db, dict(record, state="done", done=record["total"], optimization=sample))
        for slot, level in enumerate(settings["levels"]):
            for i in range(8):
                pair = api.benchmark_example(level=level, case=i)
                for name in ("before", "after"):
                    answer = dict(pair[name], response="PRIVATE_reply")
                    db.execute("INSERT INTO benchmark_answers VALUES(?,?,?,?,?)", (key, i, slot, name, json.dumps(answer)))
    approved = request(place, key, settings, "quality")
    assert all(text not in approved["preview"] for text in (key, str(place), "PRIVATE"))
    facts = json.loads(approved["preview"].split("\n\n")[-1])
    assert not facts["simulated"] and facts["rows"][0]["p95TpotMs"] is None
    assert facts["rows"][4]["latePasses"] == 2
    with monkeypatch.context() as patch:
        patch.setattr(agents, "ask", lambda *args, **kwargs: dict(answer=ADVICE))
        assert api.review_benchmark(**approved) == ADVICE
    with traces.store(place, writing=True) as db:
        record = benchmarks.get(db, key)
        record["optimization"]["levels"][0]["summary"]["before"]["p50Ms"] += 1
        benchmarks.update(db, record)
    # Even an omitted percentile must invalidate an approval for a different result.
    assert approved["preview"] == request(place, key, settings, "quality")["preview"]
    with pytest.raises(Problem, match="changed"):
        api.review_benchmark(**approved)
    row = api.traces(place)[0]
    api.label_trace(place, row["id"], row["revision"], "PRIVATE_edited", "changed", "different", "regression")
    with pytest.raises(Problem, match="unchanged cases"):
        request(place, key, settings)
