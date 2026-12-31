"""Run a bounded SmolLM2 training search or rescore its local evidence."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from functools import partial
from pathlib import Path

from yoomi.improvement import Goal, Measurement, Search

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
FILES = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
LABELS = {
    "activate_my_card": "CARD",
    "transaction_charged_twice": "DOUBLE",
    "pending_transfer": "TRANSFER",
    "wrong_amount_of_cash_received": "CASH",
}
SYSTEM = (
    "Classify the banking support ticket. Reply with one label only. "
    "CARD for activating a card, DOUBLE for being charged twice, "
    "TRANSFER for a pending transfer, CASH for getting the wrong amount of cash."
)
SETTINGS = dict(
    batch=4,
    learningRate=0.001,
    seed=42,
    evalEvery=6,
    timeLimitMinutes=3,
    answersAtOnce=1,
    maxNewTokens=32,
    keepAwake=False,
)
HERE = Path(__file__).with_suffix("")


def groups(folder, part, seen):
    path = folder / f"{part}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[part]:
        raise ValueError(f"Expected the pinned Banking77 {part}.csv.")
    result = {label: [] for label in LABELS.values()}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            label = LABELS.get(row["category"])
            prompt = row["text"].strip()
            key = "".join(c for c in prompt.casefold() if c.isalnum())
            if key and label and key not in seen:
                seen.add(key)
                result[label].append(dict(prompt=prompt, response=label))
    return result


def split(folder, part, seen):
    rng = random.Random(16)
    train, evaluation = [], []
    count = 80 if part == "train" else 0
    for items in groups(folder, part, seen).values():
        if len(items) < count + 20:
            raise ValueError("Insufficient distinct tickets.")
        rng.shuffle(items)
        train.extend(items[:count])
        evaluation.extend(items[count : count + 20])
    rng.shuffle(train)
    rng.shuffle(evaluation)
    prefix = "dev" if part == "train" else "test"
    return train, [
        dict(id=f"{prefix}-{i:02}", **r) for i, r in enumerate(evaluation, 1)
    ]


def encoding(codes):
    words = list(LABELS.values())
    labels = dict(zip(words, "ABCD" if codes else words, strict=True))
    prompt = SYSTEM
    for label, code in labels.items():
        prompt = prompt.replace(label, code)
    return labels, prompt


def metadata(status, steps):
    if status["state"] != "finished" or status["step"] != steps:
        raise RuntimeError(status.get("reason") or "Incomplete training job.")
    if any(
        status["settings"][k] != v for k, v in dict(SETTINGS, maxSteps=steps).items()
    ):
        raise ValueError("Training settings changed.")
    return dict(
        steps=steps,
        trainer=status["toolVersion"],
        adapter=status["adapter"],
        practiceLoss=status["practiceLossAfter"],
    )


def train_adapter(api, project, steps, prompt):
    made = api.create_run(
        project,
        project / "train.jsonl",
        project / "dev.jsonl",
        model=MODEL,
        revision=REVISION,
        system=prompt,
        tool="mlx-lm",
        device="metal",
        settings=dict(SETTINGS, maxSteps=steps),
    )
    run = made["run"]
    print(f"Training {run} for {steps} steps", flush=True)
    status = api.start(project, run)
    while status["state"] in ("waiting", "running", "stalled"):
        time.sleep(1)
        status = api.run(project, run)
    info = metadata(status, steps)
    if not status["answers"].get("practice"):
        wait(api, api.answer(project, run, "practice"))
    return run, info


def wait(api, task):
    result = api.task(task["id"], wait=180)
    if result["state"] != "done":
        raise RuntimeError(result.get("reason") or "Incomplete evaluation.")
    return result["result"]


def collect(rows, answers, labels):
    decode = {v: k for k, v in labels.items()}
    if [r["id"] for r in rows] != [r["id"] for r in answers]:
        raise ValueError("Ticket answers missing or out of order.")
    evidence = []
    for r, a in zip(rows, answers, strict=True):
        output = a["response"].strip()
        evidence.append(
            dict(
                id=r["id"],
                expected=r["response"],
                label=decode.get(output),
                capped=a["capped"],
                tokens=a["tokens"],
            )
        )
    return evidence


def measure(rows, part, steps, labels=None):
    if labels is None:
        labels = LABELS.values()
    expected_ids = [f"{part}-{i:02}" for i in range(1, 81)]
    if [r["id"] for r in rows] != expected_ids or any(
        sum(r["expected"] == label for r in rows) != 20 for label in labels
    ):
        raise ValueError("Incomplete or unbalanced evaluation.")
    outcomes = {}
    for r in rows:
        if (
            set(r) != {"id", "expected", "label", "capped", "tokens"}
            or type(r["tokens"]) is not int
            or not 0 < r["tokens"] <= 32
            or type(r["capped"]) is not bool
            or (r["label"] is not None and r["label"] not in labels)
        ):
            raise ValueError("Invalid token count, cap or answer.")
        outcomes[r["id"]] = not r["capped"] and r["label"] == r["expected"]
    return Measurement(
        outcomes, {"steps": steps, "tokens": sum(r["tokens"] for r in rows)}
    )


def scorer(evaluate, labels):
    """Check the same 20 references per intent across all compared fits."""
    references = {}

    def score(part, steps):
        rows = evaluate(part, steps)
        expected = [r["expected"] for r in rows]
        if expected != references.setdefault(part, expected):
            raise ValueError("References changed during comparison.")
        return measure(rows, part, steps, labels)

    return score


def search(evaluate):
    """One evaluation order and policy for both the real run and the offline audit."""
    score = scorer(evaluate, LABELS.values())

    def validate(name):
        return score("test", 6), score("test", int(name))

    # A perfect score exhausts useful proposals. It is not an acceptance floor.
    current = score("dev", 6)
    trials = Search(current, goal=Goal(max_increase_pct={"tokens": 0}), budget=2)
    for steps in (12, 24):
        if trials.stop or current.metrics["accuracy"] == 100:
            break
        candidate = score("dev", steps)
        if trials.consider(str(steps), candidate)["accepted"]:
            current = candidate
    return trials.finish(validate)


def package(codes, adapters, evidence, report):
    protocols = ["plan.md", "control.md"] if codes else ["plan.md"]
    return dict(
        model=MODEL,
        revision=REVISION,
        settings=SETTINGS,
        labels=encoding(codes)[0],
        plans={
            name: hashlib.sha256(
                (HERE / name).read_text(encoding="utf-8").encode()
            ).hexdigest()
            for name in protocols
        },
        adapters=adapters,
        evidence=evidence,
        report=report,
    )


def live_evaluator(project, train, dev, labels, prompt, held_out):
    """Use one project, fixed training inputs and lazy independent evaluation."""
    from yoomi import api

    project.mkdir(parents=True)
    for name, rows in (("train", train), ("dev", dev)):
        (project / f"{name}.jsonl").write_text(
            "".join(
                json.dumps(dict(r, response=labels[r["response"]])) + "\n" for r in rows
            ),
            encoding="utf-8",
        )
    runs, adapters, evidence = {}, {}, {}
    test = None

    def evaluate(part, steps):
        nonlocal test
        if part == "dev":
            runs[steps], adapters[str(steps)] = train_adapter(
                api, project, steps, prompt
            )
            rows = collect(dev, api.answers(project, runs[steps], "practice"), labels)
        else:
            if test is None:
                test = held_out()
            prompts = [dict(id=r["id"], prompt=r["prompt"]) for r in test]
            if (
                api.run(project, runs[steps])["adapter"]
                != adapters[str(steps)]["adapter"]
            ):
                raise ValueError("The selected adapter changed.")
            asked = api.ask(prompts, project=project, run=runs[steps])
            rows = collect(test, wait(api, asked)["answers"], labels)
        key = f"{part}-{steps}"
        evidence[key] = rows
        (project / f"{key}.json").write_text(json.dumps(rows))
        print(key, dict(measure(rows, part, steps, labels).metrics), flush=True)
        return rows

    return evaluate, adapters, evidence


def run(folder, project, codes):
    seen = set()
    train, dev = split(folder, "train", seen)
    evaluate, adapters, evidence = live_evaluator(
        project, train, dev, *encoding(codes), lambda: split(folder, "test", seen)[1]
    )
    report = search(evaluate)
    result = package(codes, adapters, evidence, report)
    (project / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return report


def replay_fits(path, search, package):
    data = json.loads(path.read_text())
    seen = set()

    def evaluate(part, steps):
        key = f"{part}-{steps}"
        if key not in data["evidence"]:
            raise ValueError(f"Missing evidence for {key}.")
        seen.add(key)
        return data["evidence"][key]

    report = search(evaluate)
    fits = data["adapters"]
    if (
        data != package(fits, data["evidence"], report)
        or seen != data["evidence"].keys()
        or set(fits) != {k[4:] for k in seen if k.startswith("dev-")}
        or len({m["trainer"] for m in fits.values()}) != 1
        or len({m["adapter"] for m in fits.values()}) != len(fits)
        or any(
            set(m) != {"steps", "trainer", "adapter", "practiceLoss"}
            or m["steps"] != int(k)
            or not re.fullmatch(r"[a-f0-9]{64}", m["adapter"])
            or not math.isfinite(m["practiceLoss"])
            for k, m in fits.items()
        )
    ):
        raise ValueError("Recorded search disagrees with the protocol or fit evidence.")
    return report


def replay(path, codes=False):
    return replay_fits(path, search, partial(package, codes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, nargs=2, metavar=("CSV_FOLDER", "NEW_PROJECT")
    )
    parser.add_argument(
        "--codes", action="store_true", help="Use the short-label control."
    )
    args = parser.parse_args()
    filename = "control.json" if args.codes else "results.json"
    report = (
        run(*args.train, args.codes)
        if args.train
        else replay(HERE / filename, args.codes)
    )
    print(json.dumps(report, indent=2, allow_nan=False))
