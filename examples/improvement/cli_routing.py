"""Learn a CLI reranking gate, replay past mistakes and check a fresh split once."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter_ns

from yoomi import research_text, routing, routing_verification, text_trainer

from . import cli_gain
from . import cli_research as cli
from .assistant import training_cases

_CHECK = Path(__file__).with_name("cli-routing-check.json")
_DIGEST = "935a36eb589019cc087a5b45d8fce80eddf475566f2d2378c61f26651026b2fb"


_GAIN_CHECK = Path(__file__).with_name("cli-gain-check.json")
_GAIN_DIGEST = "789c1587b158a252f7857a7ee06a6aa52c66d116ec3f07a00eda2e2e81aa05f3"


_VERIFY_CHECK = Path(__file__).with_name("cli-acceptance-check.json")
_VERIFY_DIGEST = "7da5a309106e79c02307b81a424423bb00d27cd3a2162ee090bdc72f783cc7e9"


_RELIABILITY_CHECK = Path(__file__).with_name("cli-reliability-check.json")
_RELIABILITY_DIGEST = "d70a48d0f3a5fbf5eac2197f88ba64309b215454b2594ffbdae0f9c445074ef3"


def predictors(training, base, scorer, *, gain=False, verify=False, reliability=False):
    """Expose the same shortlist to the always-on control and the learned route."""
    docs = cli._documents(training)
    ridge = research_text.train(training, "ridge")
    lookup = cli._catalog()
    features = cli_gain.signals_for(training, base) if gain else None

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
        # This measures ridge ambiguity even when its winner differs from
        # the fast answer. Agreement is a separate feature of the gain model.
        confidence = signals["ridgeLead"] if reliability else None
        if features:
            signals = features(text, current, ordered, extra, signals["ridgeLead"])
        return routing.Fast(
            current, signals, context=choices, cost=len(choices), confidence=confidence
        )

    def slow(text, result):
        if verify:
            return routing.Reranked(*cli._winner(text, result.context, docs, scorer))
        return cli._pick(text, result.context, docs, scorer)

    return fast, slow


def _fresh(used, *, gain=False, verify=False, reliability=False):
    path, digest = (_GAIN_CHECK, _GAIN_DIGEST) if gain else (_CHECK, _DIGEST)
    if verify:
        path, digest = _VERIFY_CHECK, _VERIFY_DIGEST
    if reliability:
        path, digest = _RELIABILITY_CHECK, _RELIABILITY_DIGEST
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("The reserved CLI questions changed.")
    rows = json.loads(raw)
    normalized = [
        tuple(re.findall(r"\w+", row["input"].casefold())) for row in used + rows
    ]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Repeated request across CLI splits.")
    return rows


def _measure(
    rows,
    predict,
    reference=None,
    *,
    decisions=None,
    threshold=None,
    record_candidates=False,
):
    samples = []
    paired = []
    for row in rows:
        text = row["input"]
        start = perf_counter_ns()
        result = predict(text)
        elapsed = (perf_counter_ns() - start) / 1e6
        if reference is None:
            quick, answer = result
            extra = {}
            if quick.confidence is not None:
                extra["confidence"] = quick.confidence
            if record_candidates:
                extra["candidates"] = list(quick.context)
            if isinstance(answer, routing.Reranked):
                extra["advantage"] = answer.advantage
                answer = answer.response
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
                    **extra,
                )
            )
            pairs = quick.cost
        else:
            known = reference[row["id"]]
            if (
                decisions is not None
                and decisions[row["id"]]["call"] != result["called"]
            ):
                raise ValueError("Live call differs from the recorded signals.")
            expected = known["reranked"] if result["called"] else known["fast"]
            if threshold is not None and result["called"]:
                state = routing_verification.decision(
                    known["fast"], known["reranked"], known.get("advantage"), threshold
                )
                if result.get("verification") != state:
                    raise ValueError("Live verification differs from the recording.")
                if state != "accepted":
                    expected = known["fast"]
            pairs = known["cost"] if result["called"] else 0
            if result["response"] != expected or result["cost"] != pairs:
                raise ValueError(
                    "Live predictions changed between paired measurements."
                )
        samples.append(dict(pairs=pairs, elapsedMs=elapsed))
    return cli._metrics(samples), paired


def _evidence(training, config, scorer, *, verify=False, reliability=False):
    paired = []
    for train, held in cli_gain.folds(training):
        base = text_trainer.train(train, config)
        fast, slow = predictors(
            train, base, scorer, gain=True, verify=verify, reliability=reliability
        )

        def predict(text, first=fast, second=slow):
            quick = first(text)
            return quick, second(text, quick)

        _, rows = _measure(held, predict)
        paired.extend(rows)
    return paired


def study(
    scorer,
    *,
    validate=False,
    max_call_pct=50,
    log=None,
    gain=False,
    verify=False,
    reliability=False,
    record_candidates=False,
    loss_weight=2,
    cost_weight=0,
):
    if reliability and not gain:
        raise ValueError("Use gain estimation with confidence reliability.")
    data = training_cases(include_validation=False)
    base, previous = cli._ordinary(data)
    fast, slow = predictors(
        data["training"],
        base,
        scorer,
        gain=gain,
        verify=verify,
        reliability=reliability,
    )
    readings = {}
    recordings = {}
    routed = policy = None
    estimates = {}
    if gain:
        config = previous["configs"][previous["selected"]]
        recordings["evidence"] = _evidence(
            data["training"], config, scorer, verify=verify, reliability=reliability
        )
        if log:
            log("Out-of-fold recordings", len(recordings["evidence"]))

    def full(text):
        result = fast(text)
        return result, slow(text, result)

    def timed_route(split):
        rows = recordings[split]
        if gain:
            estimates[split] = {
                r["id"]: routing.estimate(
                    policy,
                    routing.Fast(
                        r["fast"],
                        r["signals"],
                        cost=r["cost"],
                        confidence=r.get("confidence"),
                    ),
                )
                for r in rows
            }
        timing, _ = _measure(
            rows,
            routed,
            {row["id"]: row for row in rows},
            decisions=estimates.get(split),
            threshold=policy["threshold"] if verify else None,
        )
        readings[split]["routed"] = timing
        if log:
            log(split, readings[split])

    def record(split, rows):
        readings[split] = {}
        timing, paired = _measure(rows, full, record_candidates=record_candidates)
        readings[split]["always"] = timing
        recordings[split] = paired
        if routed is not None:
            timed_route(split)
        return paired

    def freeze(choice):
        nonlocal routed, policy
        policy = choice
        routed = routing.bind(choice, fast, slow)
        if log:
            if verify:
                log("Frozen verification floor", choice["threshold"])
            route = choice.get("route", choice)
            log("Frozen policy", route["tests"])
            if reliability:
                log("Frozen confidence cutoff", route["reliability"]["cutoff"])
        for split in readings:
            timed_route(split)

    def regression():
        former = [
            dict(id=c.id, input=c.input, expected=c.expected)
            for c in cli._validate(data)
        ]
        if gain or verify:
            former.extend(_fresh(data["training"] + data["development"] + former))
        if verify or reliability:
            former.extend(
                _fresh(data["training"] + data["development"] + former, gain=True)
            )
        if reliability:
            former.extend(
                _fresh(data["training"] + data["development"] + former, verify=True)
            )
        return record("regression", former)

    def check():
        return record(
            "validation",
            _fresh(
                data["training"] + data["development"] + recordings["regression"],
                gain=gain,
                verify=verify,
                reliability=reliability,
            ),
        )

    report = routing.run(
        record("development", data["development"]),
        max_call_pct=max_call_pct,
        regression=regression,
        validation=check if validate else None,
        on_selected=freeze,
        strategy="gain" if gain else "rules",
        verify=verify,
        reliability=reliability,
        evidence=recordings.get("evidence"),
        loss_weight=loss_weight,
        cost_weight=cost_weight,
    )
    for split, reading in readings.items():
        if "routed" in reading and (
            reading["routed"]["calls"] != report[split]["calls"]
            or reading["routed"]["pairs"] != report[split]["cost"]
        ):
            raise ValueError("Live call counts differ from replay.")
    digest = _VERIFY_DIGEST if verify else _GAIN_DIGEST if gain else _DIGEST
    if reliability:
        digest = _RELIABILITY_DIGEST
    return dict(
        base=previous["selected"],
        training=len(data["training"]),
        report=report,
        timing=readings,
        validationSha256=digest if report["validation"] else None,
        **({"estimates": estimates} if gain else {}),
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
    parser.add_argument(
        "--gain",
        action="store_true",
        help="Estimate fixes and losses from six training folds",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Require score support for a changed answer after reranking",
    )
    parser.add_argument(
        "--reliability",
        action="store_true",
        help="Use low-confidence evidence from other groups with --gain",
    )
    parser.add_argument(
        "--record-candidates",
        action="store_true",
        help="Include shortlists in scored splits to diagnose remaining errors",
    )
    parser.add_argument("--loss-weight", type=float, default=2)
    parser.add_argument(
        "--cost-weight",
        type=float,
        default=0,
        help="Correct answers per candidate scored",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Optional paired recordings including prompts for the desktop",
    )
    args = parser.parse_args()
    if args.reliability and not args.gain:
        parser.error("Use --gain with --reliability.")
    if not args.gain and (args.cost_weight or args.loss_weight != 2):
        parser.error("Use --gain for gain weights.")
    if not 1 <= args.loss_weight <= 100 or not 0 <= args.cost_weight <= 100:
        parser.error("Use loss weight 1–100 and cost weight 0–100.")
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
        gain=args.gain,
        verify=args.verify,
        reliability=args.reliability,
        record_candidates=args.record_candidates,
        loss_weight=args.loss_weight,
        cost_weight=args.cost_weight,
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
