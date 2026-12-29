"""Score recorded answers in a new Loopomi Eval project without calling a model."""

import argparse
import json
import uuid
from collections import Counter
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, ValidationError

from loopomi import api

RECORDING = Path(__file__).resolve().parents[2] / "site/paper/recording.js"
PAPER = "2203.11171v4"
Integer = Annotated[int, Field(gt=-(2**53), lt=2**53)]
Tokens = Annotated[int, Field(ge=0, lt=2**53)]


class Generation(BaseModel):
    answer: Integer | None
    input: Tokens
    output: Tokens


class Case(BaseModel):
    id: str = Field(pattern=r"\S", max_length=80)
    question: str = Field(pattern=r"\S", max_length=16000)
    expected: Integer
    greedy: Generation
    samples: list[Generation]


class Recording(BaseModel):
    model: str = Field(pattern=r"\S", max_length=1000)
    cases: list[Case] = Field(min_length=1, max_length=5000)


def read_recording(path, k):
    # Accept the browser fixture and plain JSON. Never execute the supplied file.
    text = path.read_text(encoding="utf-8").strip()
    payload = text.removeprefix("window.bluefoldRecording =").removesuffix(";").strip()
    data = Recording.model_validate_json(payload, strict=True)
    if len({case.id.strip() for case in data.cases}) != len(data.cases):
        raise ValueError("Each question needs a unique case ID.")
    if any(len(case.samples) < k for case in data.cases):
        raise ValueError(f"Every question needs at least {k} samples.")
    return data


def greedy_trace(generation):
    """Reconstruct a single OTLP model call. No timing or runtime status was recorded."""
    span = {
        "traceId": uuid.uuid4().hex,
        "spanId": uuid.uuid4().hex[:16],
        "name": "Recorded greedy generation",
        "attributes": [
            {"key": "gen_ai.operation.name", "value": {"stringValue": "completion"}},
            {"key": "gen_ai.usage.input_tokens", "value": {"intValue": str(generation.input)}},
            {"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(generation.output)}},
        ],
    }
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]})


def vote(case, k):
    samples = case.samples[:k]
    counts = Counter(s.answer for s in samples if s.answer is not None)
    # Counter preserves first occurrence on a tie. Unparsed responses still cost tokens.
    answer = str(counts.most_common(1)[0][0]) if counts else "unparsed"
    return dict(id=case.id.strip(), response=answer, inputTokens=sum(s.input for s in samples),
                outputTokens=sum(s.output for s in samples))


def replay(project, recording, k, save_paper=False):
    data = read_recording(recording, k)
    if project.exists():
        raise FileExistsError(project)
    # The default replay never contacts a paper index or edits the library.
    paper_id = ""
    if save_paper:
        paper = api.lookup_paper(PAPER)
        paper_id, = api.save_papers([paper["ref"]])
    project.mkdir(mode=0o700, parents=True, exist_ok=False)
    baseline = []
    for case in data.cases:
        trace = api.import_trace(project, greedy_trace(case.greedy), case.id, "greedy")
        observed = "unparsed" if case.greedy.answer is None else str(case.greedy.answer)
        baseline.append(api.label_trace(
            project, trace["id"], trace["revision"], case.question, str(case.expected), observed, "regression",
        ))

    source = next((t for t in baseline if t["outcome"] == "fail"), baseline[0])
    # One more correct case is the smallest possible gain over greedy. A perfect
    # baseline cannot improve, so it has no attainable percentage threshold.
    required = 1 + sum(t["outcome"] == "pass" for t in baseline)
    api.plan_trace_change(
        project, source["id"], source["revision"], "workflow",
        f"Compare greedy decoding with a vote over {k} recorded samples from {data.model}. "
        "Adapted from Wang et al., Self-Consistency Improves Chain of Thought Reasoning "
        f"in Language Models (https://arxiv.org/abs/{PAPER}).",
        paper_id=paper_id,
        target="Increase exact matches with no regressions. Report token use separately.",
        threshold=100 * required / len(baseline) if required <= len(baseline) else None,
    )
    suite = api.regression_suite(project, "greedy")
    version = f"vote-{k}"
    api.score_traces(project, "greedy", version, suite["stamp"], [vote(case, k) for case in data.cases])
    return api.agent_scorecard(project, "greedy", version, plan_id=source["id"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="New folder to open in Loopomi")
    parser.add_argument("--recording", type=Path, default=RECORDING, help="Use another recording (.json or .js)")
    parser.add_argument("--k", type=int, choices=(3, 5, 7), default=5, help="Vote over the first k samples (default 5)")
    parser.add_argument("--save-paper", action="store_true",
                        help="Look up the article online, save it in your Loopomi library and attach the citation")
    args = parser.parse_args(argv)
    project = args.project.expanduser().absolute()
    try:
        score = replay(project, args.recording.expanduser(), args.k, args.save_paper)
    except FileExistsError:
        parser.error("Choose a new folder. The destination already exists.")
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, first["loc"])) or "recording"
        parser.error(f"Invalid {field}. {first['msg']}")
    except (OSError, ValueError, api.Problem) as exc:
        parser.error(str(exc))

    before, after = score["before"], score["after"]
    for version, side in (("greedy", before), (f"vote-{args.k}", after)):
        print(f"{version}  {side['pass']}/{score['cases']} correct  {side['totalTokens']:,} tokens")
    print(f"{score['fixed']} fixed, {score['regressed']} regressed")
    met = score.get("goal", {}).get("status") == "met"
    print("Goal met" if met else "Goal missed")
    print(f"Open {project} in Loopomi and choose Regression in the sidebar.")


if __name__ == "__main__":
    main()
