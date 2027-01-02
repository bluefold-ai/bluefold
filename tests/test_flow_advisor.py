"""A flow agent can select a known check, never run it or see unsent results."""

import json

import pytest

from bluefold import agents, api, diagnosis, platforms
from bluefold.engine import Problem, tasks

ROWS = [
    dict(label="Token 12 · Layer 9", metrics=dict(prefill=False, timeUs=164.509)),
    dict(label="Decode", metrics=dict(launches=42)),
]
CHECK = dict(id="compare_layers", label="Compare layer timings")
REQUEST = dict(source="recording", rows=ROWS, checks=[CHECK], question="What should I optimize first?")
ANSWER = dict(
    observation="Token 12 spends 164.509 µs in the selected launch.",
    hypothesis="An attention copy could dominate this layer.",
    alternative="A projection could be slower.",
    experiment="Vary one copy strategy at fixed batch size.",
    verification="Require matching output IDs and lower median time.",
    evidence=[1],
    check=CHECK["id"],
    reason="Check whether this repeats across layers.",
)
PRIOR = {k: ANSWER[k] for k in ("hypothesis", "experiment", "verification", "reason")}


@pytest.fixture(autouse=True)
def offline(monkeypatch, place):
    def refuse(*args, **kwargs):
        pytest.fail("Unexpected provider or task invocation")

    monkeypatch.setattr(platforms, "WINDOWS", False)
    monkeypatch.setattr(agents, "ask", refuse)
    monkeypatch.setattr(tasks, "begin", refuse)


def approve(**changes):
    data = REQUEST | changes
    packet = api.flow_agent_preview(**data)
    assert packet.keys() == {"message", "stamp"}
    return dict(
        **data,
        stamp=packet["stamp"],
        preview=packet["message"],
        agent="codex",
        model="selected",
        effort="medium",
        approved=True,
    )


def test_exact_approved_snapshot_only(place, monkeypatch):
    request = approve()
    facts = json.loads(request["preview"].split("\n\n")[-1])
    assert facts == REQUEST | dict(
        rows=[dict(row=n, **r) for n, r in enumerate(ROWS, 1)]
    )
    assert str(place) not in request["preview"]
    for change in [
        dict(approved=False),
        dict(approved=1),
        dict(stamp="stale"),
        dict(preview="changed"),
        dict(source="kernels"),
        dict(rows=ROWS[::-1]),
        dict(question="new question"),
        dict(rows=[ROWS[0] | dict(metrics=dict(timeUs=2)), ROWS[1]]),
        dict(checks=[]),
        dict(checks=[CHECK | dict(label="Another check")]),
        dict(prior=PRIOR),
        dict(model="--flag"),
    ]:
        with pytest.raises(Problem):
            api.review_flow(**(request | change))

    calls = []

    def respond(agent, prompt, schema, *, model, effort, role, use, keep_out):
        assert (agent, model, effort, role, use) == (
            "codex",
            "selected",
            "medium",
            diagnosis.ROLE,
            "analysis",
        )
        assert place / "home" in keep_out
        assert prompt == request["preview"]
        assert (
            not schema["additionalProperties"]
            and set(schema["required"]) == ANSWER.keys()
        )
        assert schema["properties"]["check"]["enum"] == [CHECK["id"], "done"]
        calls.append(agent)
        return dict(answer=ANSWER)

    monkeypatch.setattr(agents, "ask", respond)
    assert api.review_flow(**request) == ANSWER
    assert calls == ["codex"]


def test_second_opinion_must_cite_checked_rows_and_cannot_request_more(monkeypatch):
    new = [
        dict(label="Layer 1", metrics=dict(timeUs=150)),
        dict(label="Layer 8", metrics=dict(timeUs=200)),
    ]
    request = approve(prior=PRIOR, checked=2, checks=[], rows=new + ROWS)
    assert json.loads(request["preview"].split("\n\n")[-1])["prior"] == PRIOR
    for change in (
        dict(prior=PRIOR | dict(reason="Changed")),
        dict(checked=1),
        dict(checked=0),
    ):
        with pytest.raises(Problem, match="changed"):
            api.review_flow(**(request | change))
    for response in (ANSWER, ANSWER | dict(check="done", evidence=[3, 4])):
        monkeypatch.setattr(
            agents, "ask", lambda *a, reply=response, **kw: dict(answer=reply)
        )
        with pytest.raises(Problem) as exc:
            api.review_flow(**request)
        assert exc.value.code == "agent_reply"

    conclusion = ANSWER | dict(check="done", evidence=[2, 4])

    def verify(agent, prompt, schema, **kwargs):
        assert agent == "claude" and schema["properties"]["check"]["enum"] == ["done"]
        assert prompt == request["preview"]
        return dict(answer=conclusion)

    monkeypatch.setattr(agents, "ask", verify)
    assert api.review_flow(**(request | dict(agent="claude"))) == conclusion


def test_question_only_followup_can_select_another_check(monkeypatch):
    request = approve(prior=PRIOR, question="What about cache traffic?")
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: dict(answer=ANSWER))
    assert api.review_flow(**request)["check"] == CHECK["id"]
    assert "simulated" in approve(source="example")["preview"].lower()


@pytest.mark.parametrize(
    "changes",
    [
        dict(source="unknown"),
        dict(source=[]),
        dict(question=" "),
        dict(question="x" * 601),
        dict(rows=[]),
        dict(rows=ROWS * 9),
        dict(rows=[ROWS[0] | dict(launch="PRIVATE")]),
        dict(rows=[dict(label="PRIVATE\x00", metrics={"count": 1})]),
        dict(rows=[dict(label="long" * 28, metrics={"count": 1})]),
        dict(checks=[CHECK] * 2),
        dict(checks=[CHECK | dict(rows=ROWS)]),
        dict(checks=[dict(id=k, label=k) for k in "abcde"]),
        dict(checks=[CHECK | dict(id="done")]),
        dict(checks=[CHECK | dict(id="../PRIVATE")]),
        dict(checked=1, checks=[]),
        dict(checked=1, prior=PRIOR),
        dict(checked=True),
        dict(checked=3, checks=[], prior=PRIOR),
        dict(prior=PRIOR | dict(prompt="PRIVATE")),
        dict(prior=PRIOR | dict(reason=None)),
    ],
)
def test_reject_invalid_snapshot_without_disclosing_input(changes):
    with pytest.raises(Problem) as exc:
        approve(**changes)
    assert "PRIVATE" not in str(exc.value)


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        dict(note="PRIVATE"),
        dict(a=float("nan")),
        dict(a=float("inf")),
        dict(a=None),
        dict(a=[]),
        dict(a={}),
        {"a" * 49: 1},
        {"bad-key": 1},
        {f"m{n}": n for n in range(17)},
    ],
)
def test_reject_invalid_measurements(metrics):
    with pytest.raises(Problem):
        approve(rows=[dict(label="Layer", metrics=metrics)])


@pytest.mark.parametrize(
    "patch",
    [
        dict(check="run_shell"),
        dict(check=[]),
        dict(evidence=[]),
        dict(evidence=[0]),
        dict(evidence=[True]),
        dict(evidence=[3]),
        dict(evidence=[1, 1]),
        dict(evidence=[1, 2, 3, 4]),
        dict(experiment=" "),
        dict(hypothesis="x" * 901),
        dict(reason=None),
        dict(command="run"),
    ],
)
def test_reject_unoffered_checks_invalid_advice_and_false_citations(monkeypatch, patch):
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: dict(answer=ANSWER | patch))
    with pytest.raises(Problem) as exc:
        api.review_flow(**approve())
    assert exc.value.code == "agent_reply"


def test_native_windows_cannot_send(monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    with pytest.raises(Problem) as exc:
        api.review_flow(**approve())
    assert exc.value.code == "not_supported"


TRAINING = dict(
    source="training",
    rows=[
        dict(
            label="Validation",
            metrics=dict(step=90, trainLoss=0.70, validationLoss=1.12),
        )
    ],
    checks=[dict(id="validation_trend", label="Compare aligned steps")],
    question="How can I improve validation quality?",
)
OBSERVATION = dict(
    observation="At step 90, validation loss was 1.12.",
    hypothesis="The model may be overfitting.",
    alternative="Validation may be noisy.",
    experiment="Compare a shorter run with the original run.",
    verification="Compare the same practice questions and require no regressions.",
    evidence=[1],
    check="validation_trend",
    reason="Check validation loss at earlier steps.",
)


@pytest.mark.parametrize("source", ["training", "training_example"])
def test_training_analysis_without_trial_options(monkeypatch, source):
    request = approve(**(TRAINING | dict(source=source)))
    prompt = request["preview"]
    assert "Kernel durations" not in prompt
    assert "validation" in prompt and "throughput" in prompt
    assert "same practice cases" in prompt and "held-out final test" in prompt
    assert ("Simulated post-training" in prompt) == (source == "training_example")
    assert "settings" not in json.loads(prompt.split("\n\n")[-1])

    def respond(agent, message, schema, **kwargs):
        assert schema["properties"].keys() == OBSERVATION.keys()
        return dict(answer=OBSERVATION)

    monkeypatch.setattr(agents, "ask", respond)
    assert api.review_flow(**request) == OBSERVATION


def test_editable_settings_are_explicit_and_bound_to_approval(monkeypatch):
    settings = dict(maxSteps=120, learningRate=0.0002)
    request = approve(**TRAINING, settings=settings)
    assert json.loads(request["preview"].split("\n\n")[-1])["settings"] == settings
    for change in (
        None,
        dict(maxSteps=120),
        dict(settings, maxSteps=60),
        dict(settings, batch=4),
    ):
        with pytest.raises(Problem, match="changed"):
            api.review_flow(**(request | dict(settings=change)))
    with pytest.raises(Problem, match="approve"):
        api.review_flow(**(request | dict(approved=False)))

    def respond(agent, message, schema, **kwargs):
        assert message == request["preview"]
        assert schema["properties"]["setting"]["enum"] == [
            "maxSteps",
            "learningRate",
            "none",
        ]
        assert schema["properties"]["value"] == dict(type="number")
        return dict(answer=dict(OBSERVATION, setting="none", value=0))

    monkeypatch.setattr(agents, "ask", respond)
    first = api.review_flow(**request)
    assert first == dict(OBSERVATION, setting="none", value=0)

    # A second agent can revise the proposal after seeing the selected check.
    checked = dict(
        label="Validation", metrics=dict(step=60, trainLoss=0.91, validationLoss=1.07)
    )
    review = approve(
        **(
            TRAINING
            | dict(
                settings=settings,
                prior={k: first[k] for k in PRIOR},
                rows=[checked, *TRAINING["rows"]],
                checked=1,
                checks=[],
            )
        )
    )
    answer = dict(OBSERVATION, check="done", setting="maxSteps", value=60.0)
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: dict(answer=answer))
    result = api.review_flow(**(review | dict(agent="claude")))
    assert result == answer and type(result["value"]) is int
    answer["evidence"] = [2]
    with pytest.raises(Problem, match="new local check"):
        api.review_flow(**review)


@pytest.mark.parametrize(
    "settings",
    [
        [],
        False,
        dict(path="PRIVATE"),
        dict(seed=42),
        dict(batch=0),
        dict(batch=4097),
        dict(maxSteps=1.5),
        dict(maxSteps=10000001),
        dict(batch=None),
        dict(learningRate=True),
        dict(learningRate=float("inf")),
        dict(learningRate=10**400),
    ],
)
def test_invalid_trial_settings_rejected_before_preview(settings):
    with pytest.raises(Problem) as exc:
        approve(**TRAINING, settings=settings)
    assert "PRIVATE" not in str(exc.value)


@pytest.mark.parametrize("source", ["recording", "training_example"])
def test_only_a_training_run_can_offer_settings(source):
    with pytest.raises(Problem):
        approve(source=source, settings=dict(batch=4))


@pytest.mark.parametrize(
    "patch",
    [
        {},
        dict(setting="none", value=1),
        dict(setting="none", value=False),
        dict(setting=[], value=0),
        dict(setting="learningRate", value=0),
        dict(setting="learningRate", value=float("nan")),
        dict(setting="batch", value=True),
        dict(setting="batch", value=4097),
        dict(setting="batch", value=4.0),
        dict(setting="batch", value=2.5),
        dict(setting="maxSteps", value=60),
        dict(setting="batch", value=2, command="run"),
    ],
)
def test_training_rejects_missing_unoffered_or_invalid_trial_proposals(
    monkeypatch, patch
):
    request = approve(**TRAINING, settings=dict(batch=4, learningRate=0.0002))
    monkeypatch.setattr(
        agents, "ask", lambda *a, **kw: dict(answer=OBSERVATION | patch)
    )
    with pytest.raises(Problem) as exc:
        api.review_flow(**request)
    assert exc.value.code == "agent_reply"
