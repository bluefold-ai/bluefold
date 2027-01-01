"""Compare CLI candidate generators and fit reranking gates under a P95 limit."""

import argparse
import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

from yoomi import research_text, routing, text_trainer

from . import cli_gain, cli_routing
from . import cli_research as cli
from .assistant import training_cases

# Frozen P27 expansion threshold, for the original uncached comparison.
_PREVIOUS = 0.11408933417668125


def _generators(training):
    tfidf = research_text.train(training, "tfidf")

    def variants(text, fixed, ordered, catalog, confidence):
        remaining = [label for label in ordered if label not in fixed]
        wide = fixed + remaining[:2] if confidence <= _PREVIOUS else fixed
        compact = hybrid = fixed
        if confidence <= 0.12:
            # Fill one vacant slot from ridge. A different retriever gets
            # the last slot on the closest calls, with a hard width of five.
            compact = fixed + remaining[: 4 - len(fixed)]
            alternative = [label for label in tfidf.rank(text) if label not in compact]
            hybrid = compact + alternative[:1]
            if confidence <= 0.05:
                compact = hybrid
        elif confidence > 0.30 and catalog:
            compact = list(dict.fromkeys([*fixed[:2], catalog]))
        return {
            "wide": routing.Expansion(len(wide), (wide, False)),
            "compact": routing.Expansion(len(compact), (compact, True)),
            "hybrid": routing.Expansion(len(hybrid), (hybrid, True)),
        }

    return variants


def predictors(training, base, scorer):
    raw, _ = cli_routing.predictors(
        training,
        base,
        scorer,
        gain=True,
        reliability=True,
        variants=_generators(training),
    )
    docs = cli._documents(training)

    def fast(text):
        result = raw(text)
        return replace(result, context=(result.context, False))

    def slow(text, result):
        choices, cached = result.context

        def score(query, documents):
            return scorer(query, documents, use_cache=cached)

        return routing.Reranked(*cli._winner(text, choices, docs, score))

    return fast, slow


def _ms(start):
    return (perf_counter_ns() - start) / 1e6


def record(rows, fast, slow, *, protect_previous=False):
    recordings = []
    for row in rows:
        text = row["input"]
        start = perf_counter_ns()
        quick = fast(text)
        fast_ms = _ms(start)
        # Identical lists on the same backend share one measured control.
        cache = {}

        def measure(option, cache=cache, text=text, fast_ms=fast_ms):
            choices, cached = option.context
            key = (tuple(choices), cached)
            if key not in cache:
                start = perf_counter_ns()
                answer = slow(text, option)
                cache[key] = dict(
                    elapsedMs=fast_ms + _ms(start),
                    candidates=choices,
                    cost=option.cost,
                    reranked=answer.response,
                    advantage=answer.advantage,
                )
            return cache[key]

        fixed = measure(quick)
        variants = {
            name: measure(replace(quick, context=alt.context, cost=alt.cost))
            for name, alt in quick.variants.items()
        }
        expected = row["expected"]
        required = fixed["reranked"] == expected or (
            protect_previous and variants["wide"]["reranked"] == expected
        )
        recordings.append(
            dict(
                id=row["id"],
                input=text,
                expected=expected,
                required=required,
                fast=quick.response,
                signals=quick.signals,
                confidence=quick.confidence,
                fastMs=fast_ms,
                variants=variants,
                **fixed,
            )
        )
    return recordings


def history(data):
    used = data["training"] + data["development"]
    known = [
        dict(id=x.id, input=x.input, expected=x.expected) for x in cli._validate(data)
    ]
    for mode in (
        {},
        {"gain": True},
        {"verify": True},
        {"reliability": True},
        {"recall": True},
    ):
        known.extend(cli_routing._fresh(used + known, **mode))
    return known


def prepare(scorer, log=None):
    data = training_cases(include_validation=False)
    training = data["training"]
    base, previous = cli._ordinary(data)
    config = previous["configs"][previous["selected"]]
    evidence = []
    for train, held in cli_gain.folds(training):
        model = text_trainer.train(train, config)
        evidence.extend(record(held, *predictors(train, model, scorer)))
        if log:
            log("Evidence", len(evidence))
    fast, slow = predictors(training, base, scorer)
    development = record(data["development"], fast, slow)
    if log:
        log("Development", len(development))
    regression = record(history(data), fast, slow, protect_previous=True)
    if log:
        log("Known checks", len(regression))
    return dict(evidence=evidence, development=development, regression=regression)


_CHECK = Path(__file__).with_name("cli-joint-check.json")
_DIGEST = "614f10bc798be703bc63c1e639075d378673eca3204e44146cbcfeeed6c18f82"


def _fresh(used):
    raw = _CHECK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("The reserved CLI questions changed.")
    rows = json.loads(raw)
    inputs = [tuple(re.findall(r"\w+", r["input"].casefold())) for r in used + rows]
    if len(set(inputs)) != len(inputs):
        raise ValueError("Repeated request across CLI splits.")
    return rows


def _reference(rows, key, observations, threshold):
    # Hold dispatch constant. The recorded original or wide controls may
    # have a different answer and a different cost for the same request.
    samples = []
    correct = 0
    for row in rows:
        called = observations[row["id"]]["called"]
        option = row if key == "fixed" else row["variants"][key]
        proposal = option["reranked"]
        response = (
            proposal if called and option["advantage"] >= threshold else row["fast"]
        )
        correct += response == row["expected"]
        samples.append(
            dict(
                pairs=option["cost"] if called else 0,
                elapsedMs=option["elapsedMs"] if called else row["fastMs"],
            )
        )
    return dict(cli._metrics(samples), correct=correct)


def study(
    scorer,
    *,
    validate=False,
    max_p95_ms=120,
    max_call_pct=50,
    max_extra_cost_pct=25,
    cost_weight=0.01,
    loss_weight=2,
    log=None,
    profiles=None,
):
    records = prepare(scorer, log) if profiles is None else profiles
    data = training_cases(include_validation=False)
    base, previous = cli._ordinary(data)
    fast, slow = predictors(data["training"], base, scorer)
    timing = {}

    def measure(split, policy):
        predict = routing.bind(policy, fast, slow)
        live = {}
        samples = []
        rows = records[split]
        for row in rows:
            start = perf_counter_ns()
            result = predict(row["input"])
            elapsed = _ms(start)
            row["live"] = live[row["id"]] = dict(
                variant=policy["variant"],
                response=result["response"],
                called=result["called"],
                cost=result["cost"],
                elapsedMs=elapsed,
            )
            samples.append(dict(elapsedMs=elapsed, pairs=result["cost"]))
        timing[split] = dict(
            routed=cli._metrics(samples),
            **{
                name: _reference(rows, name, live, policy["route"]["threshold"])
                for name in ("fixed", "wide")
            },
        )
        if log:
            log(split, policy["variant"], timing[split])
        return live

    def check():
        fresh = _fresh(data["training"] + data["development"] + records["regression"])
        records["validation"] = record(fresh, fast, slow)
        return records["validation"]

    report = routing.run(
        records["development"],
        evidence=records["evidence"],
        regression=lambda: records["regression"],
        validation=check if validate else None,
        on_selected=(
            lambda p: log(
                "Frozen",
                p["variant"],
                p["route"]["threshold"],
                p["route"]["route"]["threshold"],
            )
        )
        if log
        else None,
        measure=measure,
        strategy="joint",
        reliability=True,
        verify=True,
        max_p95_ms=max_p95_ms,
        max_call_pct=max_call_pct,
        max_extra_cost_pct=max_extra_cost_pct,
        cost_weight=cost_weight,
        loss_weight=loss_weight,
    )
    for split, metrics in timing.items():
        stage = report[split]
        routed = metrics["routed"]
        if (
            routed["calls"] != stage["calls"]
            or routed["pairs"] != stage["cost"]
            or routed["p95Ms"] != round(stage["joint"]["p95Ms"], 5)
        ):
            raise ValueError("Measured route disagrees with replay.")
    return dict(
        base=previous["selected"],
        training=len(data["training"]),
        report=report,
        timing=timing,
        validationSha256=_DIGEST if report["validation"] else None,
    ), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reranker",
        type=Path,
        required=True,
        help="Local Qwen3-Reranker-0.6B snapshot",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Open the reserved check after route selection",
    )
    parser.add_argument("--max-p95-ms", type=float, default=120)
    parser.add_argument(
        "--max-extra-cost-pct",
        type=int,
        choices=range(101),
        metavar="0..100",
        default=25,
    )
    parser.add_argument(
        "--max-call-pct", type=int, choices=range(101), metavar="0..100", default=50
    )
    parser.add_argument("--loss-weight", type=float, default=2)
    parser.add_argument("--cost-weight", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay", type=Path, help="Optional JSON recordings, including input text"
    )
    args = parser.parse_args()
    if args.replay and args.output.resolve() == args.replay.resolve():
        parser.error("Choose separate files for the report and recordings.")
    if (
        not 0 < args.max_p95_ms < float("inf")
        or not 1 <= args.loss_weight <= 100
        or not 0 <= args.cost_weight <= 100
    ):
        parser.error(
            "Choose positive finite P95, loss weight 1–100 and cost weight 0–100."
        )
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1"
    )
    import mlx.core as mx

    from .cli_reranker import scorer

    mx.set_cache_limit(128 * 1024**2)
    result, records = study(
        scorer(args.reranker, cache_prefix=True),
        validate=args.validate,
        max_p95_ms=args.max_p95_ms,
        max_extra_cost_pct=args.max_extra_cost_pct,
        max_call_pct=args.max_call_pct,
        loss_weight=args.loss_weight,
        cost_weight=args.cost_weight,
        log=print,
    )
    result["reranker"] = dict(
        model="Qwen/Qwen3-Reranker-0.6B",
        snapshot=args.reranker.name,
        peakActiveBytes=mx.get_peak_memory(),
        device=str(mx.default_device()),
    )
    for path, payload in ((args.output, result), (args.replay, records)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    print(result["report"]["decision"], result["report"]["reasons"])


if __name__ == "__main__":
    main()
