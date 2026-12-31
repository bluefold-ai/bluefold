"""Learn a CLI reranking gate, replay past mistakes and check a fresh split once."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter_ns

from yoomi import research_text, routing

from . import cli_research as cli
from .assistant import training_cases

_CHECK = Path(__file__).with_name("cli-routing-check.json")
_DIGEST = "935a36eb589019cc087a5b45d8fce80eddf475566f2d2378c61f26651026b2fb"


def predictors(training, base, scorer):
    """Expose the same shortlist to the always-on control and the learned route."""
    docs = cli._documents(training)
    ridge = research_text.train(training, "ridge")
    lookup = cli._catalog()

    def fast(text):
        current = base(text)["response"]
        scores = ridge.scores(text)
        ordered = sorted(scores, key=scores.get, reverse=True)
        top, second = ordered[:2]
        extra = lookup(text)
        choices = cli._shortlist(current, ordered, docs, extra)
        # Scores are not calibrated probabilities. Keep comparisons within a query.
        scale = abs(scores[top]) + abs(scores[second])
        signals = dict(
            ridgeAgrees=int(top == current),
            catalogAgrees=int(extra == current),
            ridgeLead=(scores[top] - scores[second]) / scale if scale else 0,
        )
        return routing.Fast(current, signals, context=choices, cost=len(choices))

    def slow(text, result):
        return cli._pick(text, result.context, docs, scorer)

    return fast, slow


def _fresh(used):
    raw = _CHECK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("The reserved CLI questions changed.")
    rows = json.loads(raw)
    normalized = [
        tuple(re.findall(r"\w+", row["input"].casefold())) for row in used + rows
    ]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Repeated request across CLI splits.")
    return rows


def _measure(rows, predict, reference=None):
    samples = []
    paired = []
    for row in rows:
        text = row["input"]
        start = perf_counter_ns()
        result = predict(text)
        elapsed = (perf_counter_ns() - start) / 1e6
        if reference is None:
            quick, answer = result
            # Preserve all correct answers from the previous full reranker
            # as well as all correct fast answers, even when the two differ.
            paired.append(
                dict(
                    id=row["id"],
                    input=text,
                    expected=row["expected"],
                    fast=quick.response,
                    reranked=answer,
                    signals=quick.signals,
                    cost=quick.cost,
                    required=answer == row["expected"],
                )
            )
            pairs = quick.cost
        else:
            known = reference[row["id"]]
            expected = known["reranked"] if result["called"] else known["fast"]
            pairs = known["cost"] if result["called"] else 0
            if result["response"] != expected or result["cost"] != pairs:
                raise ValueError(
                    "Live predictions changed between paired measurements."
                )
        samples.append(dict(pairs=pairs, elapsedMs=elapsed))
    return cli._metrics(samples), paired


def study(scorer, *, validate=False, max_call_pct=50, log=None):
    data = training_cases(include_validation=False)
    base, previous = cli._ordinary(data)
    fast, slow = predictors(data["training"], base, scorer)
    readings = {}
    recordings = {}
    routed = None

    def full(text):
        result = fast(text)
        return result, slow(text, result)

    def timed_route(split):
        rows = recordings[split]
        timing, _ = _measure(rows, routed, {row["id"]: row for row in rows})
        readings[split]["routed"] = timing
        if log:
            log(split, readings[split])

    def record(split, rows):
        readings[split] = {}
        timing, paired = _measure(rows, full)
        readings[split]["always"] = timing
        recordings[split] = paired
        if routed is not None:
            timed_route(split)
        return paired

    def freeze(choice):
        nonlocal routed
        routed = routing.bind(choice, fast, slow)
        if log:
            log("Frozen policy", choice["tests"])
        for split in recordings:
            timed_route(split)

    def regression():
        former = [
            dict(id=c.id, input=c.input, expected=c.expected)
            for c in cli._validate(data)
        ]
        return record("regression", former)

    def check():
        return record(
            "validation",
            _fresh(data["training"] + data["development"] + recordings["regression"]),
        )

    report = routing.run(
        record("development", data["development"]),
        max_call_pct=max_call_pct,
        regression=regression,
        validation=check if validate else None,
        on_selected=freeze,
    )
    for split, reading in readings.items():
        if "routed" in reading and (
            reading["routed"]["calls"] != report[split]["calls"]
            or reading["routed"]["pairs"] != report[split]["cost"]
        ):
            raise ValueError("Live call counts differ from replay.")
    return dict(
        base=previous["selected"],
        training=len(data["training"]),
        report=report,
        timing=readings,
        validationSha256=_DIGEST if report["validation"] else None,
    ), recordings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reranker",
        type=Path,
        required=True,
        help="Trusted local Qwen3-Reranker-0.6B snapshot",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Open the reserved check after regression protection",
    )
    parser.add_argument(
        "--max-call-pct", type=int, choices=range(101), metavar="0..100", default=50
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Optional paired recordings including prompts for the desktop",
    )
    args = parser.parse_args()
    if args.replay and args.replay.resolve() == args.output.resolve():
        parser.error("Choose separate files for the report and recordings.")
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1"
    )
    import mlx.core as mx

    from .cli_reranker import scorer

    mx.set_cache_limit(128 * 1024**2)
    result, recordings = study(
        scorer(args.reranker),
        validate=args.validate,
        max_call_pct=args.max_call_pct,
        log=print,
    )
    result["reranker"] = dict(
        model="Qwen/Qwen3-Reranker-0.6B",
        snapshot=args.reranker.name,
        peakActiveBytes=mx.get_peak_memory(),
        device=str(mx.default_device()),
    )
    for path, payload in [(args.output, result), (args.replay, recordings)]:
        if path:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    print(result["report"]["decision"], result["report"]["reasons"])


if __name__ == "__main__":
    main()
