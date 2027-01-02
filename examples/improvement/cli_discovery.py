"""Research a stalled CLI Assistant using historical runs and local models."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter_ns

from yoomi import auto_research, routing
from yoomi import research_synthesis as synthesis

from . import cli_joint, cli_plateau, cli_reranker, local_writer
from . import cli_research as cli
from .assistant import training_cases

_HERE = Path(__file__).resolve().parent
_CHECK = _HERE / "cli-research-check.json"
_DIGEST = "5ceb2373846b012eace11f05b0188a00e01ee5ac3a701b18766641c1a0d79202"
_ENCODER = {
    "model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def _catalog():
    path = _HERE.parent / "inference/docs-assistant/commands.txt"
    return dict(
        line.split(": ", 1)
        for line in path.read_text(encoding="utf-8").split("\n\n")[1].splitlines()
    )


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _encoder(folder):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for filename, expected in _ENCODER.items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(
                "Use the pinned BGE small English v1.5 ONNX model and tokenizer."
            )
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(folder / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    def encode(text):
        x = tokenizer.encode(text)
        features = dict(
            input_ids=np.array([x.ids]),
            attention_mask=np.array([x.attention_mask]),
            token_type_ids=np.array([x.type_ids]),
        )
        v = model.run(None, features)[0][0, 0, :]
        return v / np.linalg.norm(v)

    return encode


def _space(encode, examples, catalog, descriptions):
    import numpy as np

    labels = sorted(catalog)
    if examples.keys() != catalog.keys() or descriptions.keys() != catalog.keys():
        raise ValueError("Use the same commands for each semantic view.")
    groups = np.stack([[encode(x) for x in examples[k]] for k in labels])
    means = groups.mean(axis=1)
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    help_text = np.stack([encode(catalog[k]) for k in labels])
    generated = np.stack([encode(descriptions[k]) for k in labels])

    def features(text, current, candidates, called):
        query = encode(text)
        views = [
            means @ query,
            (groups @ query).max(axis=1),
            help_text @ query,
            generated @ query,
        ]
        return [
            labels.index(current),
            [v.tolist() for v in views],
            [labels.index(k) for k in candidates],
            called,
        ]

    return features


def _fit(records, designs, features, labels):
    dev = records["development"]
    samples = [
        features(
            r["input"],
            r["live"]["response"],
            r["variants"]["compact"]["candidates"],
            r["live"]["called"],
        )
        for r in dev
    ]
    references = [labels.index(r["expected"]) for r in dev]
    fit = synthesis.fit(designs, samples, references)
    return fit, dict(
        rows=samples, references=references, ids=[r["id"] for r in dev], labels=labels
    )


def _examples(training):
    return {
        label: [r["input"] for r in training if r["expected"] == label]
        for label in sorted({r["expected"] for r in training})
    }


def _signals(row, supported):
    _, views, choices, _ = row
    return [
        choices[0],
        max(choices, key=views[0].__getitem__),
        max(choices, key=views[3].__getitem__),
        supported,
    ]


def _score(scorer, method, text, labels, catalog, descriptions, examples):
    def document(k):
        if method == "both":
            return catalog[k] + " " + descriptions[k]
        if method == "example":
            return (
                "CLI command: "
                + k
                + "\n"
                + catalog[k]
                + "\nExample requests:\n"
                + "\n".join(examples[k][:2])
            )
        if method == "intent":
            return (
                "CLI command: "
                + k
                + "\nPurpose: "
                + catalog[k]
                + "\nExample request: "
                + descriptions[k]
            )
        raise ValueError("Unknown document variant.")

    query = (
        "Which action should the user take next? " + text
        if method == "intent"
        else text
    )
    return scorer(query, [document(k) for k in labels])


def _refine(dev, fit, samples, threshold, score):
    trial = fit["trials"][fit["selected"]] if fit["selected"] is not None else None
    signals, targets, baseline, ids = [], [], [], []
    methods = ("both", "example", "intent")
    alternatives = {k: [] for k in methods}
    for row, inputs, y in zip(dev, samples["rows"], samples["references"], strict=True):
        if not inputs[3]:
            continue
        ids.append(row["id"])
        signals.append(_signals(inputs, row["signals"]["agreement"] > 0))
        targets.append(y)
        baseline.append(synthesis.predict(trial, inputs) if trial else inputs[0])
    if targets == baseline or not signals:
        return dict(trials=[], selected=None), None
    for method in methods:
        for row, inputs in zip(dev, samples["rows"], strict=True):
            if not inputs[3]:
                continue
            labels = [samples["labels"][i] for i in inputs[2]]
            margins = score(method, row["input"], labels)
            if len(margins) != len(labels) or not all(map(math.isfinite, margins)):
                raise ValueError("Record one finite margin per candidate.")
            best = max(margins)
            answer = inputs[2][
                margins.index(best) if best - margins[0] >= threshold else 0
            ]
            updated = [answer, *inputs[1:]]
            alternatives[method].append(
                synthesis.predict(trial, updated) if trial else answer
            )
    data = dict(
        signals=signals,
        incumbent=baseline,
        alternatives=alternatives,
        references=targets,
    )
    return synthesis.refine(**data), dict(data, ids=ids)


def _policy(records):
    # The P28 pre-validation selection is an experimental comparator only.
    policies = []
    report = routing.run(
        records["development"],
        evidence=records["evidence"],
        regression=lambda: records["regression"],
        on_selected=policies.append,
        strategy="joint",
        max_p95_ms=120,
        cost_weight=0.01,
        reliability=True,
        verify=True,
    )
    if report["decision"] != "needs_validation" or policies[0]["variant"] != "compact":
        raise ValueError("Could not reproduce the P28 development selection.")
    return policies[0]


def _fresh(used, labels):
    data = _CHECK.read_bytes()
    if hashlib.sha256(data).hexdigest() != _DIGEST:
        raise ValueError("The independent benchmark changed.")
    rows = json.loads(data)
    if Counter(r["expected"] for r in rows) != Counter({k: 3 for k in labels}):
        raise ValueError("Expected three independent requests per command.")
    for keys in (
        [r["id"] for r in used + rows],
        [tuple(re.findall(r"\w+", r["input"].casefold())) for r in used + rows],
    ):
        if len(keys) != len(set(keys)):
            raise ValueError("Repeated request across splits.")
    return rows


def _winner(report):
    return (
        report["trials"][report["selected"]] if report["selected"] is not None else None
    )


def _measure(
    rows, *, reference, quick, slow, policy, features, labels, semantic, ranking, score
):
    result = []

    def alternative(text, option):
        commands, _ = option.context
        margins = score(ranking["method"], text, commands)
        if len(margins) != len(commands) or not all(map(math.isfinite, margins)):
            raise ValueError("Invalid document scores.")
        best = max(margins)
        return routing.Reranked(commands[margins.index(best)], best - margins[0])

    def choose(pair):
        return pair[1]

    standard = routing.bind(policy, choose, lambda pair, option: slow(pair[0], option))
    revised = routing.bind(
        policy, choose, lambda pair, option: alternative(pair[0], option)
    )
    for row in rows:
        text = row["input"]
        start = perf_counter_ns()
        q = quick(text)
        choices = q.variants["compact"].context[0]
        inputs = features(text, q.response, choices, False)
        switch = bool(
            ranking
            and synthesis.redirect(
                ranking["rule"], _signals(inputs, q.signals["agreement"] > 0)
            )
        )
        before = (revised if switch else standard)((text, q))
        inputs[0], inputs[3] = labels.index(before["response"]), before["called"]
        answer = (
            labels[synthesis.predict(semantic, inputs)]
            if semantic
            else before["response"]
        )
        elapsed = cli_joint._ms(start)
        # Pair with an independent timed execution. The full-list reference
        # for required cases is outside both timers and never enters prediction.
        start = perf_counter_ns()
        old = reference(text)
        old_ms = cli_joint._ms(start)
        if "live" in row and any(
            old[k] != row["live"][k] for k in ("response", "called", "cost")
        ):
            raise ValueError("Live baseline no longer matches the archive.")
        if old["called"] != before["called"] or old["cost"] != before["cost"]:
            raise ValueError("Research must keep dispatch and scoring costs fixed.")
        required = (
            row["required"]
            if "required" in row
            else slow(text, q).response == row["expected"]
        )
        result.append(
            dict(
                id=row["id"],
                input=text,
                expected=row["expected"],
                required=required,
                fast=q.response,
                baseline=old["response"],
                ranked=before["response"],
                response=answer,
                called=before["called"],
                pairs=before["cost"],
                fixedPairs=q.cost if before["called"] else 0,
                elapsedMs=elapsed,
                baselineMs=old_ms,
                switched=switch and before["called"],
                candidates=choices,
            )
        )
    return result


def compare_routes(rows):
    """Check each route with its own measured latency and candidate counts."""
    if not rows or any(
        not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("elapsedMs", "baselineMs"))
        for r in rows
    ):
        raise ValueError("Require complete finite measurements.")

    def passes(k):
        return {r["id"] for r in rows if r[k] == r["expected"]}

    old, new = passes("baseline"), passes("response")
    required = {r["id"] for r in rows if r["required"]} | passes("fast")
    time = cli._metrics(rows)
    baseline = cli._metrics(
        [
            dict(elapsedMs=r["baselineMs"], pairs=r.get("baselinePairs", r["pairs"]))
            for r in rows
        ]
    )
    reasons = []
    if old - new:
        reasons.append("Lost passing cases")
    if required - new:
        reasons.append("Required cases failed")
    if sum(r["elapsedMs"] > 120 for r in rows) > len(rows) // 20:
        reasons.append("P95 limit exceeded")
    if 2 * time["calls"] > len(rows):
        reasons.append("Rerank call limit exceeded")
    if time["pairs"] * 4 > sum(r["fixedPairs"] for r in rows) * 5:
        reasons.append("Candidate scoring budget exceeded")
    return dict(
        total=len(rows),
        baseline=len(old),
        correct=len(new),
        fixed=sorted(new - old),
        regressed=sorted(old - new),
        requiredFailed=sorted(required - new),
        timing=time,
        baselineTiming=baseline,
        reasons=reasons,
    )


def summarize(rows):
    return dict(
        compare_routes(rows),
        switched=sum(r["switched"] for r in rows),
        overrides=sum(r["ranked"] != r["response"] for r in rows),
    )


def evaluate(
    data,
    records,
    scorer,
    features,
    labels,
    fit,
    refined,
    score,
    policy,
    *,
    check=False,
    log=None,
):
    base, _ = cli._ordinary(data)
    quick, slow = cli_joint.predictors(data["training"], base, scorer)
    args = dict(
        reference=routing.bind(policy, quick, slow),
        quick=quick,
        slow=slow,
        policy=policy,
        features=features,
        labels=labels,
        semantic=_winner(fit),
        ranking=_winner(refined),
        score=score,
    )
    output = {}
    details = {}
    # One prespecified paired study, with no selection or retries between splits.
    splits = {
        "development": records["development"],
        "regression": records["regression"] + records["validation"],
    }

    def measure(key, rows):
        details[key] = _measure(rows, **args)
        output[key] = summarize(details[key])
        if log:
            log(key, output[key])

    for key, rows in splits.items():
        measure(key, rows)

    expected_fixed = set()
    if t := _winner(fit):
        expected_fixed.update(splits["development"][i]["id"] for i in t["fixed"])
    if t := _winner(refined):
        calls = [r["id"] for r in splits["development"] if r["live"]["called"]]
        expected_fixed.update(calls[i] for i in t["fixed"])
    dev = output["development"]
    if (
        dev["baseline"] != fit["baseline"]
        or set(dev["fixed"]) != expected_fixed
        or dev["regressed"]
    ):
        raise ValueError(
            "Reproduce the exact development outcomes before the reserved comparison."
        )
    # This is one paired research comparison, not a production approval.
    # A historical veto remains binding even when the fresh scores improve.
    if check:
        measure(
            "validation",
            _fresh(
                data["training"] + splits["development"] + splits["regression"], labels
            ),
        )
    reasons = [f"{k}: {r}" for k, v in output.items() for r in v["reasons"]]
    if dev["correct"] <= dev["baseline"]:
        reasons.append("No development improvement")
    if check and output["validation"]["correct"] <= output["validation"]["baseline"]:
        reasons.append("No independent improvement")
    decision = "blocked" if reasons else "review" if check else "needs_validation"
    return dict(
        decision=decision,
        reasons=reasons,
        splits=output,
        validationSha256=_DIGEST if check else None,
    ), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dist"),
        help="Parent of the P23–28 recordings",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New study directory"
    )
    for name in ("encoder", "reranker", "llama", "planner"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--public", action="store_true")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="One paired research comparison including the reserved split",
    )
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1"
    )
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    diagnosis = cli_plateau.diagnose(args.root)["development"]
    _save(output / "diagnosis.json", diagnosis)
    generate = partial(local_writer.generate, args.llama, args.planner)
    plan = auto_research.plan_experiments(
        diagnosis, generate=generate, budget=16, public=args.public
    )
    evidence, designs = plan["evidence"], plan["designs"]
    _save(output / "sources.json", evidence)
    if not designs:
        print(evidence["status"], diagnosis["reason"])
        return
    _save(output / "designs.json", designs)
    data = training_cases(include_validation=False)
    examples = _examples(data["training"])
    cat = _catalog()
    descriptions = synthesis.describe(cat, examples, generate)
    _save(output / "descriptions.json", descriptions)
    features = _space(_encoder(args.encoder), examples, cat, descriptions)
    records = _read(args.root / "p28/recordings.json")
    policy = _policy(records)
    labels = sorted(cat)
    fit, samples = _fit(records, designs, features, labels)
    _save(output / "features.json", samples)
    _save(output / "development.json", fit)
    import mlx.core as mx

    mx.set_cache_limit(128 * 1024**2)
    scorer = cli_reranker.scorer(args.reranker, cache_prefix=True)
    score = partial(
        _score, scorer, catalog=cat, descriptions=descriptions, examples=examples
    )
    refined, rank_data = _refine(
        records["development"], fit, samples, policy["route"]["threshold"], score
    )
    _save(output / "ranking.json", refined)
    _save(output / "rank-inputs.json", rank_data)
    if not _winner(fit) and not _winner(refined):
        _save(
            output / "cli.json",
            dict(decision="keep_baseline", reasons=["No development winner"]),
        )
        return
    result, rows = evaluate(
        data,
        records,
        scorer,
        features,
        labels,
        fit,
        refined,
        score,
        policy,
        check=args.validate,
        log=print,
    )
    _save(output / "cli.json", result)
    _save(output / "measurements.json", rows)
    print(result["decision"], result["reasons"])


if __name__ == "__main__":
    main()
