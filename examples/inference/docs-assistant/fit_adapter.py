"""Train two local Yoomi CLI routers using the pinned MLX model. No test split."""

import json
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from bluefold import api

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(__file__).with_name("model-study")
WORK = ROOT / ".venv/loop/adapter"
PROJECT = str(ROOT / ".private/CLI Assistant LoRA")
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
SYSTEM = "You help users choose a Yoomi CLI command. Reply with exactly one subcommand name and nothing else."
SETTINGS = dict(
    maxSteps=57,
    batch=4,
    learningRate=0.0005,
    seed=42,
    evalEvery=57,
    maxNewTokens=12,
    timeLimitMinutes=8,
    answersAtOnce=1,
    keepAwake=False,
)
TRIAL = 171


def prepare():
    train = json.loads((DATA / "practice.json").read_text(encoding="utf-8"))
    dev = json.loads((DATA / "development.json").read_text(encoding="utf-8"))
    if len(train) != 228 or len(dev) != 216 or len({row["id"] for row in dev}) != 216:
        raise ValueError(
            "Expected 228 training examples and 216 distinct development cases"
        )
    random.Random(SETTINGS["seed"]).shuffle(train)
    WORK.mkdir(parents=True, exist_ok=True)
    for name, pairs in (
        ("train", train),
        ("practice", [(row["prompt"], row["expected"]) for row in dev]),
    ):
        (WORK / f"{name}.jsonl").write_text(
            "".join(json.dumps(dict(prompt=q, response=a)) + "\n" for q, a in pairs),
            encoding="utf-8",
        )
    return dev


def baseline():
    job = api.create_run(
        PROJECT,
        str(WORK / "train.jsonl"),
        str(WORK / "practice.jsonl"),
        model=MODEL,
        revision=REVISION,
        system=SYSTEM,
        tool="mlx-lm",
        device="metal",
        settings=SETTINGS,
        tag="cli-sft-57",
    )
    if job["rows"] != dict(train=228, practice=216, test=0):
        raise ValueError(job["rows"])
    return job["run"]


def score(run, steps):
    row = api.run(PROJECT, run)
    if row["state"] == "ready":
        row = api.start(PROJECT, run)
    while row["state"] in ("waiting", "running", "stalled"):
        time.sleep(2)
        row = api.run(PROJECT, run)
    if row["state"] != "finished" or row["step"] != steps:
        raise RuntimeError(row.get("reason") or "Training did not complete")
    print(run, steps, "steps complete", flush=True)
    if not row.get("answers", {}).get("practice"):
        task = api.task(api.answer(PROJECT, run, "practice")["id"], wait=480)
        if task["state"] != "done":
            raise RuntimeError(task.get("error") or "Practice scoring did not finish")
    return api.answers(PROJECT, run, "practice")


def trial(base):
    options = dict(
        goal="quality",
        setting="maxSteps",
        values=[TRIAL],
        runs=1,
        minutes=10,
        agent="fixed",
    )
    try:
        plan = api.training_loop_preview(PROJECT, base, **options)
    except api.Problem as error:
        if error.code != "not_ready" or "token limit" not in str(error):
            raise
        # A capped baseline is ineligible for automatic promotion. Keep that flag in the evidence.
        print(error, flush=True)
        report = api.training_workflow(PROJECT, base)
        draft = api.draft_training_trial(
            PROJECT,
            base,
            report["trialOptions"]["stamp"],
            approved=True,
            change={"maxSteps": TRIAL},
        )
        return draft["run"], "draft_training_trial"
    if [c["after"] for c in plan["candidates"]] != [TRIAL]:
        raise RuntimeError(plan["diagnosis"] or "The scheduled trial is unavailable")
    task = api.start_training_loop(
        PROJECT, base, plan["stamp"], approved=True, **options
    )
    print("Started", task["id"], flush=True)
    task = api.task(task["id"], wait=620)
    if task["state"] != "done":
        raise RuntimeError(task.get("error") or task["reason"])
    (candidate,) = [row["run"] for row in api.runs(PROJECT) if row["run"] != base]
    return candidate, "training_loop"


def recording(dev, run, steps):
    """Compare standalone adapter answers against the existing CLI router on identical prompts."""
    row = api.run(PROJECT, run)
    settings = {**SETTINGS, "maxSteps": steps}
    if (
        row["model"] != MODEL
        or row["revision"] != REVISION
        or not settings.items() <= row["settings"].items()
    ):
        raise RuntimeError("The recorded model or schedule changed")
    cases = []
    fixed = regressed = correct = capped = 0
    for case, answer in zip(dev, api.answers(PROJECT, run, "practice"), strict=True):
        if answer["question"] != case["prompt"] or answer["right"] != case["expected"]:
            raise ValueError(f"Different practice case at {case['id']}")
        old = case["after"] == case["expected"]
        new = not answer["capped"] and answer["response"].strip() == case["expected"]
        if new != answer["matches"] or type(answer["capped"]) is not bool:
            raise ValueError(f"Unverifiable score at {case['id']}")
        correct += new
        capped += answer["capped"]
        fixed += new and not old
        regressed += old and not new
        cases.append(
            dict(id=case["id"], response=answer["response"], capped=answer["capped"])
        )
    return dict(
        steps=steps,
        correct=correct,
        capped=capped,
        fixes=fixed,
        regressions=regressed,
        practiceLoss=row["practiceLossAfter"],
        cases=cases,
    )


def save(dev, base, candidate, mode):
    row = api.run(PROJECT, base)
    report = dict(
        model=MODEL,
        revision=REVISION,
        system=SYSTEM,
        trainer=row["toolVersion"],
        settings=row["settings"],
        train=228,
        practice=len(dev),
        mode=mode,
        reference="development.after",
        runs=[
            recording(dev, base, SETTINGS["maxSteps"]),
            recording(dev, candidate, TRIAL),
        ],
    )
    for result in report["runs"]:
        print({k: v for k, v in result.items() if k != "cases"})
    (DATA / "adapters.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    if api.runs(PROJECT):
        raise RuntimeError(
            f"Move the previous project before repeating the experiment: {PROJECT}"
        )
    dev = prepare()
    base = baseline()
    score(base, SETTINGS["maxSteps"])
    candidate, mode = trial(base)
    score(candidate, TRIAL)
    save(dev, base, candidate, mode)


if __name__ == "__main__":
    main()
