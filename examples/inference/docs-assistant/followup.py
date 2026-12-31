"""Run or rescore the CLI assistant experiment. Never execute a generated command."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from statistics import median

import assistant
import bench

from bluefold import regression_gate
from yoomi import api

HERE = Path(__file__).resolve().parent
SETS = {
    "dev": ("questions.json", "CLI", 12),
    "first": ("holdout.json", "NEW", 24),
    "fresh": ("holdout2.json", "FRESH", 24),
}
MODES = ("full", "reuse")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate(run, messages, inputs):
    """Bind a recording to the exact model, messages, case order and raw timings."""
    original = json.loads((HERE / "results.json").read_text())
    for key in (
        "model",
        "revision",
        "weights_sha256",
        "batch_size",
        "greedy",
        "max_new_tokens",
        "warmup_pairs",
        "rounds",
    ):
        if run[key] != original[key]:
            raise ValueError(f"Different benchmark setting: {key}")
    if (
        run["messages_sha256"] != digest(messages)
        or run["cases"] != len(inputs)
        or not 0 < run["prefix_build_ms"] < float("inf")
    ):
        raise ValueError("Different instructions, coverage or invalid cache setup")
    for row, request in zip(run["rows"], inputs, strict=True):
        if (row["id"], row["prompt"]) != (request["id"], request["prompt"]):
            raise ValueError("Different case or model input")
        for mode in MODES:
            times = row[mode + "_ms"]
            if len(times) != bench.ROUNDS or not all(
                0 < t < float("inf") for t in times
            ):
                raise ValueError("Missing or invalid timings")
            if not 0 < len(row[mode + "_ids"]) <= run["max_new_tokens"]:
                raise ValueError("Invalid output length")


def measure(folder, runtime, name, variant, inputs):
    """Only unlabelled Yoomi case IDs and questions enter the model path."""
    messages = assistant.instructions(bench.messages(), variant)
    requests = [
        dict(id=r["id"], prompt=assistant.request(r["prompt"], variant)) for r in inputs
    ]
    path = folder / f"{name}-{variant}.json"
    if runtime is None:
        data = json.loads(path.read_text())
    else:
        data = bench.measure(runtime, messages, requests)
        data["messages_sha256"] = digest(messages)
        path.write_text(json.dumps(data, indent=2) + "\n")
    validate(data, messages, requests)
    return data


def answers(data, mode):
    return [
        dict(id=r["id"], response=r[mode + "_answer"], capped=r[mode + "_capped"])
        for r in data["rows"]
    ]


def timing(data):
    rows = data["rows"]
    stats = {
        m + "_ms": round(median(t for r in rows for t in r[m + "_ms"]), 3)
        for m in MODES
    }
    stats["build_ms"] = data["prefix_build_ms"]
    stats["mismatches"] = [
        r["id"]
        for r in rows
        if any(r["full_" + k] != r["reuse_" + k] for k in ("ids", "answer", "capped"))
    ]
    return stats


def start(project, folder, runtime, name):
    filename, prefix, count = SETS[name]
    pairs = json.loads((HERE / filename).read_text())
    if len(pairs) != count or len({q for q, _ in pairs}) != count:
        raise ValueError("Missing or duplicate questions")
    inputs = [
        dict(id=f"{prefix}-{i:02d}", prompt=q) for i, (q, _) in enumerate(pairs, 1)
    ]
    data = measure(folder, runtime, name, "base", inputs)
    stats = timing(data)
    if stats["mismatches"]:
        raise ValueError("The baseline modes disagree. Compare each separately.")
    records = [
        dict(**answer, prompt=q, expected=expected)
        for answer, (q, expected) in zip(answers(data, "reuse"), pairs, strict=True)
    ]
    base = name + "-base"
    imported = api.import_agent_run(project, base, records)
    stats.update(
        correct=imported["counts"]["pass"], cases=count, dataset_sha256=digest(pairs)
    )
    plan_id = None
    if name == "dev":
        trace = api.trace(project, imported["focus"])
        diagnosis = api.automatic_diagnosis(project, trace["id"], trace["revision"])
        if not diagnosis["proposal"] or diagnosis["proposal"]["kind"] != "prompt":
            raise ValueError(
                "Did not reproduce the original failure and prompt proposal"
            )
        plan = api.plan_trace_change(
            project,
            trace["id"],
            trace["revision"],
            **diagnosis["proposal"],
            threshold=100,
            diagnosis_stamp=diagnosis["stamp"],
        )
        plan_id = plan["id"]
        stats.update(
            focus=trace["name"],
            diagnosis=diagnosis["code"],
            proposal=diagnosis["proposal"],
        )
    return stats, api.regression_suite(project, base), plan_id


def score(project, name, suite, plan_id, version, replies):
    base = name + "-base"
    api.score_traces(project, base, version, suite["stamp"], replies)
    card = api.agent_scorecard(
        project, base, version, plan_id=plan_id, for_regression=True
    )
    gate = regression_gate.evaluate(card)
    if gate["status"] == "inconclusive":
        raise ValueError("Incomplete comparison")
    return dict(
        correct=gate["after"]["pass"],
        fixed=gate["fixed"],
        regressed=gate["regressed"],
        status=gate["status"],
        issues=gate["issues"],
    )


def experiment(project, folder, runtime):
    report, suites = {}, {}

    def trial(name, variant):
        if name not in suites:
            baseline, suite, plan = start(project, folder, runtime, name)
            suites[name] = suite, plan
            lookup = [
                dict(
                    id=r["id"], response=assistant.lookup(r["prompt"]).partition(":")[0]
                )
                for r in suite["inputs"]
            ]
            report[name] = dict(
                base=baseline,
                lookup=score(project, name, suite, plan, name + "-lookup", lookup),
            )
        suite, plan = suites[name]
        data = measure(folder, runtime, name, variant, suite["inputs"])
        result = timing(data)
        for mode in MODES:
            result[mode] = score(
                project,
                name,
                suite,
                plan,
                f"{name}-{variant}-{mode}",
                answers(data, mode),
            )
        result["passed"] = (
            all(result[m]["status"] == "passed" for m in MODES)
            and not result["mismatches"]
            and result["reuse_ms"] * 2 < result["full_ms"]
        )
        report[name][variant] = result
        print(
            f"{name}/{variant}  full {result['full']['correct']}  warm {result['reuse']['correct']}"
            f"  of {len(suite['inputs'])}  {'PASS' if result['passed'] else 'BLOCK'}",
            flush=True,
        )
        return result["passed"]

    # A failed held-out run stays in the record. Subsequent edits require new data.
    trial("dev", "catalog")
    if not trial("dev", "retrieval"):
        raise ValueError("Stop before opening the first holdout")
    trial("first", "retrieval")
    if not trial("dev", "explicit") or not trial("first", "explicit"):
        raise ValueError("Stop before opening the fresh holdout")
    report["decision"] = "review" if trial("fresh", "explicit") else "keep baseline"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--check",
        nargs="?",
        type=Path,
        const=HERE / "runs",
        help="replay the saved measurements on CPU",
    )
    modes.add_argument(
        "--record", type=Path, help="measure with MLX into a new directory"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--project", type=Path, help="save traces to a new Yoomi project"
    )
    args = parser.parse_args()
    folder = args.record or args.check
    if args.record:
        folder.mkdir(parents=True)
    elif args.model_dir:
        parser.error("--model-dir requires --record")
    if args.project:
        args.project.mkdir(parents=True)
    runtime = bench.load_model(args.model_dir) if args.record else None
    with tempfile.TemporaryDirectory() as tmp:
        report = experiment(args.project or Path(tmp), folder, runtime)
    path = folder / "report.json"
    if args.record:
        path.write_text(json.dumps(report, indent=2) + "\n")
    elif report != json.loads(path.read_text()):
        raise ValueError("Scores, prompts or measurements differ from the saved report")
    print("Final decision:", report["decision"])


if __name__ == "__main__":
    main()
