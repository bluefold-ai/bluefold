"""Twenty passes over 40 rows, with the real tools: the time left, the live numbers and the time limit. One run at a time.

python checks/passes.py --model-dir FOLDER [trl mlx-lm]       two short runs per tool: one to the end, one with a limit it cannot meet
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import quiet

from bluefold.engine import api

SAMPLE = Path(api.__file__).parent / "samples"
SYSTEM = "Reply with one word, the team for this message: BILLING, SHIPPING, ACCOUNT, PRODUCT or SALES."


def follow(tool, minutes):
    """Look twice a second, as an app does. Returns the run and every look at it."""
    made = api.create_run(f"{WORK}/{tool}", f"{WORK}/train.jsonl", SAMPLE / "practice.jsonl", tool=tool, model_dir=a.model_dir, system=SYSTEM,
                          settings=dict(learningRate=0.001, maxNewTokens=8, timeLimitMinutes=minutes))
    quiet.wait(2)
    made_in = f"{WORK}/{tool}"
    api.start(made_in, made["run"])
    looks, rows, after = [], [], 0
    while (row := api.run(made_in, made["run"]))["state"] in ("waiting", "running", "stalled"):
        new = api.metrics(made_in, made["run"], after)
        rows, after = rows + new["rows"], new["next"]
        looks.append(dict(at=time.monotonic(), state=row["state"], step=row["step"], left=row["secondsLeft"], warnings=row["warnings"], rows=len(rows)))
        time.sleep(0.5)
    rows += api.metrics(made_in, made["run"], after)["rows"]
    return row, looks, rows, time.monotonic()


def check(tool):
    row, looks, rows, end = follow(tool, 30)
    assert row["state"] == "finished" and row["settings"]["epochs"] == 20 and row["step"] == row["totalSteps"] == 200, row
    # With so few rows the practice loss may rise a little at the end, and Loopomi says so. That is not about the time.
    others = {w for x in looks for w in x["warnings"]}
    assert not any("limit" in w for w in others) and not any(x["state"] == "stalled" for x in looks), (others, looks)
    assert [r["step"] for r in rows if "loss" in r] == list(range(1, 201)), rows
    assert [r["step"] for r in rows if "evalLoss" in r] == list(range(0, 201, 20)), rows
    live = len({x["rows"] for x in looks})
    assert live > 10, "the numbers did not come while it trained"
    guess = next(x for x in looks if x["left"] is not None and x["step"] >= 60)
    really = end - guess["at"]
    assert really / 2.5 < guess["left"] < really * 2.5, (guess, really)
    task = api.answer(f"{WORK}/{tool}", row["run"])
    while (task := api.task(task["id"], 5))["state"] in ("waiting", "running"):
        pass
    assert task["state"] == "done", task
    length = end - next(x["at"] for x in looks if x["state"] == "running")
    said = f"200 steps in {length:.0f} s, {live} updates; at step {guess['step']} it said {guess['left']} s, really {really:.0f}; practice loss {row['practiceLossBefore']:.3g} to {row['practiceLossAfter']:.3g}, {task['result']['matches']} of {task['result']['rows']} right"
    said += f"; it warned: {others.pop()}" if others else ""

    row, looks, _, _ = follow(tool, round(length * 0.6 / 60, 2))
    warned = next((x for x in looks if any("limit" in w for w in x["warnings"])), None)
    assert row["endedBy"] == "time_limit" and warned and warned["step"] < row["step"], (row, warned)
    return f"{said}. With a limit: at step {warned['step']} \"{warned['warnings'][0]}\", then: {row['reason']}, at step {row['step']}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("tools", nargs="*")
    a = p.parse_args()
    WORK = tempfile.mkdtemp(prefix="passes-", dir=os.environ.get("BLUEFOLD_CHECKS"))
    Path(WORK, "train.jsonl").write_text("".join((SAMPLE / "train.jsonl").read_text().splitlines(True)[:40]))
    print("Project:", WORK, "engine", api.version(), "from", Path(api.__file__).parent, flush=True)
    for tool in a.tools or ("trl", "mlx-lm"):
        print(f"{tool}: ok. {check(tool)}", flush=True)
