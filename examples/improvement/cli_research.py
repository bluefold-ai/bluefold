"""Train the CLI Assistant, diagnose a plateau and test a bounded research round."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter_ns

from yoomi import auto_research, experiment, research_text, text_trainer

from .assistant import training_cases

_HERE = Path(__file__).resolve().parent
_CHECK = _HERE / "cli-unseen.json"
_CHECK_SHA = "8a533f4dcebab14acff6ee812b41462f65145d7c9ae13f5ee2f0c78cfd97a8c4"


def _catalog():
    # Import the CLI Assistant's live lexical retriever. Never replay recorded predictions.
    path = _HERE.parent / "inference/docs-assistant/assistant.py"
    spec = spec_from_file_location("cli_docs", path)
    assistant = module_from_spec(spec)
    spec.loader.exec_module(assistant)
    return lambda prompt: assistant.lookup(prompt).partition(":")[0]


def _cases(rows):
    return [experiment.Case(r["id"], r["input"], r["expected"]) for r in rows]


def _validate(data):
    raw = _CHECK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _CHECK_SHA:
        raise ValueError("The reserved questions changed.")
    rows = json.loads(raw)
    inputs = [
        tuple(re.findall(r"\w+", r["input"].casefold()))
        for r in data["training"] + data["development"] + rows
    ]
    if len(set(inputs)) != len(inputs):
        raise ValueError("Repeated request in the CLI study")
    return _cases(rows)


def _correct(prediction, expected):
    return prediction["response"] == expected


def _ordinary(data):
    """Rebuild the ordinary eight-trial search, including regression repair."""
    configs = {"baseline": data["baseline"]}
    for row in data["candidates"]:
        configs[row["name"]] = row["config"]

    def train(name):
        return text_trainer.train(data["training"], configs[name])

    def propose(feedback):
        row = text_trainer.propose(dict(feedback, configs=configs))
        if not row:
            return None
        name = row["name"]
        configs[name] = row["config"]
        if "repairOf" in row:
            return experiment.Repair(name, lambda: train(name), row["repairOf"])
        return name, lambda: train(name)

    report = experiment.run(
        train("baseline"),
        {name: lambda key=name: train(key) for name in configs if name != "baseline"},
        development=_cases(data["development"]),
        budget=8,
        propose=propose,
        check=_correct,
        metrics=lambda rows: {"features": max(r["features"] for r in rows)},
    )
    report["configs"] = configs
    return train(report["selected"] or "baseline"), report


def _time(predict):
    def measured(prompt):
        start = perf_counter_ns()
        response, pairs = predict(prompt)
        ms = (perf_counter_ns() - start) / 1e6
        return dict(response=response, pairs=pairs, elapsedMs=ms)

    return measured


def _metrics(rows):
    times = sorted(r["elapsedMs"] for r in rows)
    return dict(
        meanMs=round(statistics.fmean(times), 5),
        p95Ms=round(times[math.ceil(0.95 * len(times)) - 1], 5),
        calls=sum(r["pairs"] > 0 for r in rows),
        pairs=sum(r["pairs"] for r in rows),
    )


def _classify(predict):
    return _time(lambda text: (predict(text)["response"], 0))


def _shortlist(current, ordered, documents, extra=None):
    choices = list(dict.fromkeys([current, *ordered]))[:3]
    if extra in documents and extra not in choices:
        choices.append(extra)
    return choices


def _winner(text, choices, documents, score):
    margins = score(text, [documents[label] for label in choices])
    if len(margins) != len(choices) or not all(map(math.isfinite, margins)):
        raise ValueError("Expected a finite score per command.")
    best = max(margins)
    # _shortlist always puts the fast answer first. A tie keeps it.
    return choices[margins.index(best)], best - margins[0]


def _pick(text, choices, documents, score):
    return _winner(text, choices, documents, score)[0]


def _route(base, rank, documents, score, *, selective=False, lookup=None):
    def predict(text):
        current = base(text)["response"]
        ordered = rank(text)
        if selective and current == ordered[0]:
            return current, 0
        choices = _shortlist(
            current, ordered, documents, lookup(text) if lookup else None
        )
        return _pick(text, choices, documents, score), len(choices)

    return _time(predict)


def _documents(training):
    examples = defaultdict(list)
    for row in training:
        examples[row["expected"]].append(row["input"])
    return {
        label: "CLI command: " + label + "\nExample requests:\n" + "\n".join(texts)
        for label, texts in examples.items()
    }


def _builders(training, base, scorer):
    def control(method):
        return _classify(research_text.train(training, method))

    builders = {"tfidf": lambda: control("tfidf")}
    if "ridge" not in research_text.available():
        if scorer is not None:
            raise ValueError("The local reranker needs NumPy for its shortlist.")
        return builders
    builders["ridge"] = lambda: control("ridge")
    if scorer is not None:
        docs = _documents(training)

        def route(**options):
            rank = research_text.train(training, "ridge").rank
            return _route(base, rank, docs, scorer, **options)

        builders["selective"] = lambda: route(selective=True)
        builders["rerank"] = route
        builders["catalog"] = lambda: route(lookup=_catalog())
    return builders


def study(*, scorer=None, validate=False, public=False, library=False, on_trial=None):
    data = training_cases(include_validation=False)
    base, previous = _ordinary(data)
    builders = _builders(data["training"], base, scorer)
    report = auto_research.run(
        _classify(base),
        builders,
        previous=previous,
        development=_cases(data["development"]),
        budget=len(builders),
        validation=(lambda: _validate(data)) if validate else None,
        check=_correct,
        metrics=_metrics,
        public=public,
        library=library,
        on_trial=on_trial,
    )
    return dict(
        training=len(data["training"]),
        previous=previous,
        report=report,
        validationSha256=_CHECK_SHA if report["validation"] else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reranker", type=Path, help="Trusted local Qwen3-Reranker-0.6B snapshot (MLX)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Open the reserved split for the winner once",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Send fixed topic queries to the public paper index",
    )
    parser.add_argument(
        "--library", action="store_true", help="Search the local Research library"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scorer = None
    cache_bytes = 128 * 1024**2
    if args.reranker:
        os.environ.update(
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1"
        )
        import mlx.core as mx

        from .cli_reranker import scorer as load

        # Variable shortlist lengths and token counts can otherwise keep a
        # different set of unused GPU buffers for every batch shape.
        mx.set_cache_limit(cache_bytes)
        scorer = load(args.reranker)

    def log(row):
        print(
            row["name"],
            row["metrics"],
            "accepted" if row["accepted"] else row["reasons"],
            flush=True,
        )

    result = study(
        scorer=scorer,
        validate=args.validate,
        public=args.public,
        library=args.library,
        on_trial=log,
    )
    if args.reranker:
        result["reranker"] = dict(
            model="Qwen/Qwen3-Reranker-0.6B",
            snapshot=args.reranker.name,
            cacheLimitBytes=cache_bytes,
            peakActiveBytes=mx.get_peak_memory(),
            device=str(mx.default_device()),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = result["report"]
    print(report["research"]["diagnosis"])
    print("Selected", report["selected"], "Decision", report["decision"])
    if check := report["validation"]:
        print("Validation", check["baseline"], "→", check["metrics"], check["reasons"])


if __name__ == "__main__":
    main()
