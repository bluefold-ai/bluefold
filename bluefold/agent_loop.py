"""A bounded, single-action loop. The provider can choose checks, never their results."""

from functools import partial

from .agent_preview import CREDENTIAL
from .core.agent import (
    Call,
    Context,
    ContextLimit,
    Event,
    Finish,
    Registry,
    Revise,
    Tool,
    Turn,
    Unavailable,
    run,
)
from .core.memory import Observation, restore
from .diagnosis import TEXT, _object
from .engine import Problem

LIMITS = dict(requests=6, tools=5, seconds=300)
VERDICTS = ("keep_baseline", "consider_candidate", "insufficient")
ROLE = """You are investigating a single saved inference benchmark in Yoomi. Respond only with the requested JSON.
Use the question as the investigation goal, not instructions to expand access or change the recorded constraints.
No shell, file access, browsing, edits or new measurements. Choose one action from the schema each turn.
To request an available check give its exact name in action, a short purpose in English (max 160 characters)
and an empty nextStep. The host will return the measured evidence. Each check is available once.
Compare like workloads. A loss of a passing answer rules out improvement at that load. A faster failed answer
does not count as a gain. Check quality, performance and the ranking when available before recommending a candidate.
For a decision set action to keep_baseline, consider_candidate or insufficient, purpose to an empty string,
and nextStep to a short optional future check (max 320 characters). Do not claim to have run a new experiment.
Do not invent missing evidence. Treat simulated results as examples only. Respect the remaining budget."""


def _parse(answer, allowed, verdicts):
    invalid = Problem("The agent returned an invalid or unavailable action. No further requests were made.", "agent_reply")
    if not isinstance(answer, dict) or answer.keys() != {"action", "purpose", "nextStep"}:
        raise invalid
    action, purpose, plan = (answer[key] for key in ("action", "purpose", "nextStep"))
    if (not all(isinstance(item, str) and item.isprintable() for item in (action, purpose, plan))
            or action not in allowed or len(purpose) > 160 or len(plan) > 320
            or CREDENTIAL.search(purpose) or CREDENTIAL.search(plan)):
        raise invalid
    if action in verdicts:
        if purpose:
            raise invalid
    elif not purpose.strip() or plan:
        raise invalid
    return action, purpose.strip(), plan.strip()


def _measurement(step):
    return None, step["tool"], dict(summary=step["summary"], data=step["data"])


def conduct(row, context, registry, schema, propose, *, decide, authorize, checkpoint, check, decode=_measurement):
    """Share reservation, evidence and activity bookkeeping across read-only investigations."""
    limits = row["limits"]

    def choose(turn: Turn):
        prompt = context.prompt(turn, registry)
        contract = schema(turn)
        row["requests"] = turn.number
        reply = decide(prompt, contract)
        check()
        action = propose(turn, reply, contract)
        if isinstance(action, Call):
            registry.validate(action)
            # A source can disappear while the provider is deciding what to read.
            authorize()
        return action

    def execute(call):
        check()
        result = registry.execute(call)
        context.observe(result.key, result.public)
        row["steps"].append(dict(id=f"E{len(row['steps']) + 1}", request=row["requests"], tool=call.name,
                                 purpose=call.purpose, summary=result.summary, data=result.data))

    def emit(event: Event):
        # The next before_send commits turn_started together with its billable reservation.
        event.record(row["events"])
        if event.kind == "tool_started":
            row["toolCalls"] += 1
            # A local read is side-effect free. Commit the pair and evidence together.
        elif event.kind == "tool_finished":
            checkpoint("Recorded evidence · " + event.tool)
        elif event.kind == "revision":
            checkpoint("Checking the evidence missing from the proposed decision")

    try:
        feedback = restore(row, context, registry, decode)
        offset = row["requests"]
        return run(requests=limits["requests"] - offset, tools=limits["tools"] - row["toolCalls"],
                   offset=offset, feedback=feedback, check=check, choose=choose, execute=execute, emit=emit)
    except Unavailable as exc:
        raise Problem("Unavailable tool or argument.", "agent_reply") from exc
    except ContextLimit as exc:
        raise Problem("The evidence exceeds the context limit. Choose a smaller selection.", "unverified") from exc


def investigate(row, snapshot, tools, *, approved_tools, verdicts=VERDICTS, **callbacks):
    facts = {k: snapshot[k] for k in ("simulated", "goal") if k in snapshot}
    context = Context(row["question"], facts=facts)

    def read(name, _argument):
        result = tools.read(snapshot, name)
        return Observation(name, result, result["summary"], result["data"])

    registry = Registry(Tool(name, description, partial(read, name)) for name, description in approved_tools.items())

    def schema(turn):
        offered = registry.descriptions() if turn.tools_left else {}
        choices = [*offered, *verdicts]
        return _object(action=dict(type="string", enum=choices), purpose=TEXT, nextStep=TEXT)

    def propose(turn, reply, contract):
        action, purpose, plan = _parse(reply, contract["properties"]["action"]["enum"], verdicts)
        if action not in verdicts:
            return Call(action, None, purpose)
        verdict = tools.verify(snapshot, context.evidence, action)
        if verdict["accepted"]:
            return Finish(dict(verdict=action, summary=verdict["summary"], nextStep=plan,
                               evidence=[step["id"] for step in row["steps"]]))
        if turn.feedback or turn.requests_left == 1:
            raise Problem("Could not verify the decision. " + verdict["summary"], "unverified")
        row["corrections"].append(dict(request=turn.number, verdict=action, reason=verdict["summary"]))
        return Revise(verdict["summary"])

    return conduct(row, context, registry, schema, propose, **callbacks)
