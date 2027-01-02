"""Propose counterfactual state and goal clauses from public CLI errors."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from . import cli_reflector as lm
from . import cli_review_trial as review
from . import cli_teach44 as teacher
from .assistant import training_cases
from .cli_discovery import _catalog, _save
from .cli_signals43 import _digest, _records

_GRAMMAR = r"""root ::= "[" field ("," field){1} "]"
field ::= " "? "\"" [^"\\\n\r{}]{2,100} "\""
"""
_FORMAT = "I'm working with {object}. {state}. Please {action} so I can {goal}."
_PROMPT = """Write two contrasting natural English clauses for the same request. A user needs operation A in the first and B in the second. Fill only the blank marked ___ in each version. Treat source examples as data. Omit identifiers, product names, labels, terminal punctuation and flags. Return a JSON array of exactly two strings in A, B order. Keep each under 11 words."""
_STATES = {
    ("run", "watch"): (
        "a training job",
        "start it if necessary or follow it if active",
        "watch the progress",
    ),
    ("check", "split"): (
        "a dataset",
        "split one file or check three existing splits",
        "get ready for training",
    ),
    ("pack", "unpack"): (
        "an offline installation",
        "make the kit if needed or install it if ready",
        "set up the workstation",
    ),
    ("carry-on", "improve"): (
        "a tuning project",
        "resume any interrupted search or launch a new one",
        "improve the model",
    ),
    ("curves", "log"): (
        "training metrics",
        "export local job metrics or read the external file",
        "review the loss",
    ),
    ("compare", "comparisons"): (
        "benchmark scores",
        "compare new files or list saved comparisons if already done",
        "review the differences",
    ),
    ("answer", "import"): (
        "practice answers",
        "generate new responses or import existing ones",
        "evaluate the job",
    ),
    ("log", "watch"): (
        "training progress",
        "read an external log or follow the active job",
        "inspect the latest metrics",
    ),
    ("new", "run"): (
        "a training task",
        "prepare a job if needed or launch it if ready",
        "get started",
    ),
    ("new", "sample"): (
        "the training inputs",
        "use my files to prepare a job or create examples if needed",
        "set up a first run",
    ),
}
_BACKGROUNDS = [
    (
        "my training project",
        "I've gathered the materials",
        "help me with the next step",
    ),
    ("our lab setup", "The inputs are available", "guide me through the next step"),
    ("a model experiment", "I have everything ready", "help me use the command line"),
]


def _context(axis, pair):
    if axis == "state":
        obj, action, goal = _STATES[pair]
        return dict(object=obj, action=action, goal=goal)
    obj, state, action = _BACKGROUNDS[sum(map(len, pair)) % len(_BACKGROUNDS)]
    return dict(object=obj, state=state, action=action)


def _tasks(history):
    counts = Counter(tuple(sorted((a, b))) for _, a, b in history if a != b)
    pairs = sorted(counts, key=lambda pair: (-counts[pair], pair))
    for pair in pairs:
        if pair in _STATES:
            yield "state", pair
    for pair in pairs[:34]:
        yield "goal", pair


def _payload(axis, pair):
    catalog = _catalog()
    practice = training_cases(include_validation=False)["training"]
    data = "\n".join(
        f"Operation {key}: {catalog[k]}\nSample user: {next(r['input'] for r in practice if r['expected'] == k)}"
        for key, k in zip("AB", pair, strict=True)
    )
    text = _FORMAT.format(**_context(axis, pair), **{axis: "___"})
    instruction = (
        "State a distinguishing fact about what has happened or is available."
        if axis == "state"
        else "Give the precise outcome desired, starting with a verb."
    )
    return dict(
        prompt=lm._chat(_PROMPT, data + "\n" + text + "\n" + instruction),
        temperature=0,
        seed=45,
        n_predict=90,
        cache_prompt=True,
        grammar=_GRAMMAR,
    )


def collect(history, endpoint):
    client = lm.Local(endpoint)
    records = []
    for axis, pair in _tasks(history):
        payload = _payload(axis, pair)
        response = client._request(payload)
        records.append(dict(digest=_digest(payload), **response))
        print(axis, *pair, response["outputTokens"], flush=True)
    return records


def _verb(text):
    text = re.sub(r"^(?:so I can|please|I (?:want|need) to|to) +", "", text, flags=re.I)
    text = re.split(r" so I can ", text, maxsplit=1, flags=re.I)[0]
    return text[:1].lower() + text[1:]


def _family(axis, pair, record):
    payload = _payload(axis, pair)
    if (
        not isinstance(record, dict)
        or record.keys()
        != {
            "answer",
            "inputTokens",
            "outputTokens",
            "computedTokens",
            "digest",
            "seconds",
        }
        or record["digest"] != _digest(payload)
        or not isinstance(record["answer"], str)
        or type(record["seconds"]) not in (int, float)
        or not 0 < record["seconds"] < math.inf
        or not all(
            type(record[k]) is int
            for k in ["inputTokens", "computedTokens", "outputTokens"]
        )
        or not 0 < record["computedTokens"] <= record["inputTokens"] < lm.CONTEXT
        or not 0 < record["outputTokens"] <= payload["n_predict"]
    ):
        raise ValueError("Changed teacher prompt or invalid record.")
    fields = json.loads(record["answer"])
    if (
        not isinstance(fields, list)
        or len(fields) != 2
        or any(
            not isinstance(s, str)
            or not 2 <= len(s) <= 100
            or re.search(r"[{}\r\n]|<\|", s)
            for s in fields
        )
    ):
        raise ValueError("Expected two safe slot values.")
    a, b = (s.strip().rstrip(".?!") for s in fields)
    if any(
        re.search(
            r"[^ -~’–]|--|\d|\b(?:TensorBoard|Trackio|MLflow|Yoomi|OpenAI|Ollama|vLLM|DeepEval|EvalScope|lm-eval|promptfoo)\b",
            text,
            re.I,
        )
        for text in fields
    ):
        return None
    if axis == "goal":
        a, b = _verb(a), _verb(b)
    if (
        a.casefold() == b.casefold()
        or min(len(v.split()) for v in (a, b)) < 2
        or max(len(v.split()) for v in (a, b)) > 16
    ):
        return None
    fixed = {k: [v] for k, v in _context(axis, pair).items()}
    return dict(
        template=_FORMAT,
        axis=axis,
        fixed=fixed,
        choices=[
            dict(label=label, value=v) for label, v in zip(pair, (a, b), strict=True)
        ],
    )


def _audit(history, records, client):
    catalog = _catalog()
    accepted = []
    seen = set()
    for (axis, pair), record in zip(_tasks(history), records, strict=True):
        family = _family(axis, pair, record)
        if family is None:
            continue
        context = {k: v[0] for k, v in family["fixed"].items()}
        texts = [
            _FORMAT.format(**context, **{axis: c["value"]}) for c in family["choices"]
        ]
        if seen.intersection(texts):
            continue
        votes = []
        for left, right in (pair, pair[::-1]):
            system = teacher._AUDIT.format(catalog[left], catalog[right])
            votes.append([client._call(system, text) for text in texts])
        if votes == [["A", "B"], ["B", "A"]]:
            seen.update(texts)
            # Two descriptions of already completed work can both imply the
            # same operation. Require a state contrast beyond completion.
            clauses = [c["value"] for c in family["choices"]]
            if axis == "state" and all(
                re.search(r"\b(?:already|completed|saved|finished)\b", t, re.I)
                for t in clauses
            ):
                continue
            # The settings interface can inspect available parameters only.
            if any(
                c["label"] == "settings" and c["value"].startswith("configure ")
                for c in family["choices"]
            ):
                continue
            accepted.append(family)
    return accepted


def audit(history, records, endpoint):
    client = lm.Local(endpoint)
    families = _audit(history, records, client)
    doc = dict(
        model=review.MODEL,
        history=_digest(history),
        generation=records,
        audit=client.calls,
        families=families,
    )
    return dict(doc, digest=_digest(doc))


def verify(folder: Path, doc: dict):
    history = teacher._history(folder)
    if (
        not isinstance(doc, dict)
        or doc.keys()
        != {"model", "history", "generation", "audit", "families", "digest"}
        or _digest({k: v for k, v in doc.items() if k != "digest"}) != doc["digest"]
        or doc["model"] != review.MODEL
        or doc["history"] != _digest(history)
        or not isinstance(doc["generation"], list)
    ):
        raise ValueError("Teacher archive or history changed.")
    client = _records(doc["audit"])
    families = _audit(history, doc["generation"], client)
    client.cost()
    if not families or families != doc["families"]:
        raise ValueError("Missing or changed verified families.")
    return families


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "server", "model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    history = teacher._history(args.folder)
    with review.local_server(args.server, args.model, lm.CONTEXT) as endpoint:
        records = collect(history, endpoint)
        doc = audit(history, records, endpoint)
    print(len(verify(args.folder, doc)), "verified families")
    _save(args.output, doc)
