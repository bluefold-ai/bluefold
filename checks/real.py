"""Checks with real training. One run at a time.

python checks/real.py --model-dir FOLDER [--tool TOOL] [name ...]     names: basic kill close pause nan zero elsewhere offline same axolotl dpo

Needs: loopomi tools install trl (or the tool you name, and axolotl for that check). Results go to a new folder under $BLUEFOLD_HOME/checks.
"""

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import quiet

HERE = Path(__file__).resolve().parent.parent
SAMPLE = HERE / "bluefold/engine/samples"
HOME = Path(os.environ.get("BLUEFOLD_HOME") or Path.home() / ".bluefold").absolute()
WORK = HOME / "checks" / time.strftime("%Y%m%d-%H%M%S")
Loopomi = Path(sys.executable).parent / "loopomi"
SYSTEM = "Reply with one word, the team for this message: BILLING, SHIPPING, ACCOUNT, PRODUCT or SALES."


def loopomi(*args, fails=False):
    done = subprocess.run([str(Loopomi), *map(str, args), "--project", str(WORK), "--json"], capture_output=True, text=True, env={**os.environ, "BLUEFOLD_HOME": str(HOME)})
    lines = [json.loads(x) for x in done.stdout.splitlines()]
    if fails:
        assert done.returncode and "error" in lines[-1], done.stdout + done.stderr
        return lines[-1]["error"]
    assert not done.returncode or args[0] == "run", done.stdout + done.stderr
    return lines[-1]


def new(*args, files=("train", "practice", "test"), folder=SAMPLE):
    given = [x for part, f in zip(("train", "practice", "test"), files, strict=True) for x in ("--" + part, folder / f"{f}.jsonl")]
    return loopomi("new", *given, "--model-dir", MODEL, "--system", SYSTEM, "--max-new-tokens", 8, "--max-length", 256, *(() if "--tool" in args else ("--tool", TOOL)), *args)


def until(run, test, seconds=90):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = loopomi("watch", run, "--once")
        if test(found["status"]):
            return found["status"]
        time.sleep(0.5)
    raise AssertionError(f"{run} did not get there: {found['status']}")


def metrics(run):
    return [json.loads(x) for x in (WORK / "runs" / run / "metrics.jsonl").read_text().splitlines()]


def left_over():
    text = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout
    return [x for x in text.splitlines() if ("trl/scripts/" in x or "mlx_lm.lora" in x or "engine.py" in x or "train.py" in x) and str(HOME) in x]


def basic():
    """1 and 8: files to finished run, practice loss before and after, answers, test questions once."""
    run = new("--max-steps", 40, "--learning-rate", 0.001)["run"]
    folder = WORK / "runs" / run
    assert not (folder / "questions/test.jsonl").exists()
    secret = [json.loads(x)["prompt"] for x in (SAMPLE / "test.jsonl").read_text().splitlines()]
    assert not any(q in f.read_text() for q in secret for f in folder.rglob("*") if f.is_file()), "a test question is in the job folder"
    assert all(set(json.loads(x)) == {"id", "input"} for x in (folder / "questions/practice.jsonl").read_text().splitlines())
    loopomi("run", run, "--detach")
    live = until(run, lambda s: s["step"] >= 5)
    # Memory is measured every ten seconds, and on the chip this run can be over before that.
    assert live["state"] == "running", "the loss could only be read after the run"
    status = until(run, lambda s: s["state"] in ("finished", "failed"))
    assert status["state"] == "finished" and status["practiceLoss"] == "down", status
    assert status["practiceLossAfter"] < status["practiceLossBefore"]
    fields = {"step", "loss", "learningRate", "tokens", "seconds"} | ({"gradNorm"} if TOOL != "mlx-lm" else set())
    assert set([r for r in metrics(run) if "loss" in r][-1]) - {"memory"} == fields, metrics(run)[-2]
    assert "answers first" in loopomi("release", run, fails=True)
    before, after = loopomi("answer", run, "--base"), loopomi("answer", run)
    assert "not been released" in loopomi("answer", run, "--test", fails=True)
    loopomi("release", run)
    test = loopomi("answer", run, "--test")
    assert "already used" in loopomi("release", run, fails=True)
    other = new("--max-steps", 2)
    assert other["testQuestionsUsed"]
    return f"practice loss {status['practiceLossBefore']:.3g} to {status['practiceLossAfter']:.3g}; right answers on practice {before['matches']} to {after['matches']} of {after['rows']}, on test {test['matches']} of {test['rows']}"


def kill():
    """2: kill -9 halfway."""
    run = new("--max-steps", 4000 if TOOL != "mlx-lm" else 400)["run"]
    loopomi("run", run, "--detach")
    status = until(run, lambda s: s["step"] >= 4 and "trainingPid" in s)
    os.kill(status["trainingPid"], signal.SIGKILL)
    status = until(run, lambda s: s["state"] != "running", 20)
    row = next(r for r in loopomi("runs") if r["run"] == run)
    assert status["state"] == "failed" and "killed" in status["reason"] and row["state"] == "failed" and "testQuestions" not in row, row
    assert not left_over()
    shutil.rmtree(WORK / "runs" / run)
    row = next(r for r in loopomi("runs") if r["run"] == run)
    assert row["state"] == "failed" and "killed" in row["reason"]
    return row["reason"]


def pause():
    """3: kill -STOP and -CONT, then loopomi stop. Shorter limits than the default two minutes."""
    run = new("--max-steps", 4000 if TOOL != "mlx-lm" else 400, "--stall-seconds", 5, "--stall-factor", 3)["run"]
    loopomi("run", run, "--detach")
    status = until(run, lambda s: s["step"] >= 4 and "trainingPid" in s)
    os.kill(status["trainingPid"], signal.SIGSTOP)
    stalled = until(run, lambda s: s["state"] == "stalled", 60)
    os.kill(status["trainingPid"], signal.SIGCONT)
    until(run, lambda s: s["state"] == "running" and s["step"] > stalled["step"], 30)
    status = until(run, lambda s: "trainingPid" in s)
    os.kill(status["trainingPid"], signal.SIGSTOP)  # stopping must also work on a paused run
    ended = loopomi("stop", run)["status"]
    assert ended["state"] == "stopped" and not left_over(), ended
    return f"{stalled['reason']}, then running again, then stopped"


def close():
    """Closing the app: training goes on without the process that started it, and without its watcher."""
    env = {**os.environ, "BLUEFOLD_HOME": str(HOME)}
    group = lambda s: s.get("group")  # noqa: E731
    run = new("--max-steps", 4000 if TOOL != "mlx-lm" else 400)["run"]
    first = subprocess.Popen([str(Loopomi), "run", run, "--project", str(WORK)], stdout=subprocess.DEVNULL, env=env, start_new_session=True)
    status = until(run, lambda s: s["step"] >= 3 and "trainingPid" in s)
    os.killpg(first.pid, signal.SIGKILL)
    status = until(run, lambda s: s["step"] >= status["step"] + 3, 30)
    second = subprocess.Popen([str(Loopomi), "watch", run, "--json", "--project", str(WORK)], stdout=subprocess.PIPE, text=True, env=env)
    assert [r["step"] for r in json.loads(second.stdout.readline())["metrics"]][:3] == [0, 1, 2]
    os.kill(status["watcher"], signal.SIGKILL)  # now even the watcher
    # The last look of the old one may already show more steps, so wait for a new watcher as well.
    picked = until(run, lambda s: s["step"] >= status["step"] + 3 and s.get("watcher") not in (None, status["watcher"]), 30)
    assert group(picked) == group(status)
    assert loopomi("stop", run)["status"]["state"] == "stopped"
    steps = [r["step"] for line in second.stdout for r in json.loads(line)["metrics"]]
    assert second.wait() == 0 and steps == sorted(steps) and not left_over()

    run = new("--max-steps", 4000 if TOOL != "mlx-lm" else 400)["run"]
    loopomi("run", run, "--detach")
    status = until(run, lambda s: s["step"] >= 3)
    os.kill(status["watcher"], signal.SIGKILL)
    os.killpg(group(status), signal.SIGKILL)
    row = next(r for r in loopomi("runs") if r["run"] == run)
    assert row["state"] == "failed" and "disappeared" in row["reason"], row
    return "went on, picked up again, stopped from another process; " + row["reason"]


def nan():
    """4: a learning rate that breaks the run."""
    run = new("--max-steps", 40, "--learning-rate", 1e30)["run"]
    loopomi("run", run)
    status = loopomi("watch", run, "--once")["status"]
    assert status["state"] == "failed" and "not a number" in status["reason"] and not left_over(), status
    return status["reason"]


def zero():
    """5: a learning rate of zero."""
    run = new("--max-steps", 6, "--learning-rate", 0)["run"]
    loopomi("run", run)
    status = loopomi("watch", run, "--once")["status"]
    assert status["state"] == "finished" and status["practiceLoss"] == "not_down", status
    return f"{status['practiceLossBefore']} and {status['practiceLossAfter']}"


def elsewhere():
    """6: the copied folder runs without Loopomi, comes back the same, and is refused after one change."""
    run = new("--max-steps", 10, "--learning-rate", 0.001)["run"]
    away = WORK / "other-computer"
    shutil.copytree(WORK / "runs" / run, away)
    tools = WORK / "bin"
    tools.mkdir()
    (tools / "uv").symlink_to(shutil.which("uv"))
    env = {"PATH": f"{tools}:/usr/bin:/bin", "HOME": os.environ["HOME"], "HF_HUB_CACHE": str(HOME / "models")}
    assert not shutil.which("loopomi", path=env["PATH"])
    done = subprocess.run(["bash", str(away / "run.sh")], env=env, cwd="/", capture_output=True, text=True)
    assert not done.returncode, done.stdout[-2000:]
    loopomi("run", run)
    loopomi("answer", run)

    row = json.loads((text := (away / "data/train.jsonl").read_text()).splitlines()[0])
    last = row["completion"][0] if "completion" in row else row["messages"][-1]
    last["content"] = "SALES" if last["content"] != "SALES" else "BILLING"
    (away / "data/train.jsonl").write_text(json.dumps(row) + "\n" + text.split("\n", 1)[1])
    refused = loopomi("import", "--job", away, fails=True)
    assert "data/train.jsonl" in refused
    (away / "data/train.jsonl").write_text(text)
    for name in ("config.yaml", "questions/practice.jsonl"):
        old = (away / name).read_text()
        (away / name).write_text(old + "\n")
        assert name in loopomi("import", "--job", away, fails=True)
        (away / name).write_text(old)

    back = loopomi("import", "--job", away)
    assert back["state"] == "finished" and back["run"] != run and back["answers"]["practice"]["rows"] == 40, back
    plain = lambda name: [{k: v if TOOL != "mlx-lm" or not isinstance(v, float) else float(f"{v:.2g}") for k, v in r.items() if k not in ("seconds", "memory")} for r in metrics(name)]  # noqa: E731
    said = lambda name: [(a["id"], a["response"]) for a in map(json.loads, (WORK / "runs" / name / "answers/practice.jsonl").read_text().splitlines())]  # noqa: E731
    assert plain(run) == plain(back["run"]) and said(run) == said(back["run"])
    return f"same {len(plain(run))} metric rows and {len(said(run))} answers; {refused}"


def offline():
    """The whole job with every network connection refused by macOS."""
    made = new("--max-steps", 4)
    from bluefold.engine import tools

    rule = "(version 1)(allow default)(deny network*)"
    env = tools.clean_env(BLUEFOLD_ENV=str(tools.find(TOOL)))
    test = subprocess.run(["sandbox-exec", "-p", rule, "curl", "-sm5", "https://pypi.org"], capture_output=True)
    assert test.returncode, "the network is not switched off"
    done = subprocess.run(["sandbox-exec", "-p", rule, "bash", "run.sh"], cwd=made["folder"], env=env, capture_output=True, text=True)
    assert not done.returncode and "answered 40 / 40" in done.stdout, done.stdout[-2000:]
    return "trained and answered without a network"


def axolotl():
    """9: the config is checked by Axolotl's own classes, and a wrong one is refused."""
    from bluefold.engine import Problem, tools

    made = new("--tool", "axolotl")
    assert made["configCheck"] == "config accepted by Axolotl, not run", made
    assert "only exported" in loopomi("run", made["run"], fails=True)
    folder = Path(made["folder"])
    good = (folder / "config.yaml").read_text()
    for wrong in (good + "learning_rte: 1\n", good.replace("micro_batch_size: 4", "micro_batch_size: four")):
        (folder / "config.yaml").write_text(wrong)
        try:
            tools.check_config("axolotl", folder)
        except Problem:
            continue
        raise AssertionError("Axolotl accepted a wrong config")
    (folder / "config.yaml").write_text(good)
    return made["configCheck"]


def same():
    """Training and answering show the same text: compared with the rows the tool itself prepares."""
    if TOOL == "mlx-lm":
        return same_mlx()
    if TOOL != "trl":
        return same_loss()
    made = new("--max-steps", 2)
    code = """
import json, sys
sys.argv = ["answer.py"]
sys.path.insert(0, ".")
import answer
from datasets import load_dataset
from trl import ModelConfig, ScriptArguments, SFTConfig, SFTTrainer, TrlParser
script, args, model = TrlParser((ScriptArguments, SFTConfig, ModelConfig)).parse_args_and_config(["--config", "config.yaml"])
args.report_to = []
args.model_init_kwargs = {"revision": model.model_revision}
data = load_dataset("data")
trainer = SFTTrainer(model=model.model_name_or_path, args=args, train_dataset=data["train"], eval_dataset=data["validation"])
batch = trainer.data_collator([trainer.eval_dataset[i] for i in range(len(trainer.eval_dataset))])
tok = answer.tokenizer()
for ids, labels, q in zip(batch["input_ids"].tolist(), batch["labels"].tolist(), answer.rows("questions/practice.jsonl"), strict=True):
    asked = ids[: next(i for i, x in enumerate(labels) if x != -100)]
    assert asked == answer.shown(tok, answer.turns(q)[1])
print("same", len(batch["input_ids"]))
"""
    from bluefold.engine import tools

    env = tools.clean_env(HF_DATASETS_CACHE=str(WORK / "cache"), HF_HOME=str(WORK / "hf"))
    done = subprocess.run([str(tools.folder("trl") / "bin/python"), "-c", code], cwd=made["folder"], env=env, capture_output=True, text=True)
    assert done.stdout.strip().endswith("same 40"), done.stdout[-500:] + done.stderr[-2500:]
    return "40 practice questions, token for token"


def same_mlx():
    """MLX-LM's own rows, with a chat template that differs from the model's. And both ways to count the loss."""
    given = WORK / "own.jinja"
    given.parent.mkdir(parents=True, exist_ok=True)
    own = next(MODEL.glob("chat_template.jinja"), None)
    text = own.read_text() if own else json.loads((MODEL / "tokenizer_config.json").read_text())["chat_template"]
    given.write_text("{{ '#' }}" + text)
    run = new("--max-steps", 6, "--batch", 32, "--learning-rate", 0.001, "--chat-template", given)
    loopomi("run", run["run"])
    code = """
import json, types, answer, mlx.core as mx, mlx.nn as nn
from pathlib import Path
from mlx_lm import load
from mlx_lm.tuner.datasets import load_local_dataset
model, tok = load("out/cache/base", adapter_path="out")
train, _, _ = load_local_dataset(Path("data"), tok, types.SimpleNamespace(mask_prompt=True))
plain = answer.tokenizer()
rows = answer.rows("data/train.jsonl")
for i, row in enumerate(rows):
    ids, start = train.process(train[i])
    assert ids == answer.whole(plain, row["messages"]) and ids[:start] == answer.shown(plain, row["messages"][:-1]) and plain.decode(ids)[0] == "#"
total = count = 0
for row in answer.rows("data/validation.jsonl"):
    ids, start = answer.whole(plain, row["messages"]), len(answer.shown(plain, row["messages"][:-1]))
    p = nn.log_softmax(model(mx.array([ids[:-1]]))[0].astype(mx.float32), axis=-1)
    total -= sum(p[i - 1, ids[i]].item() for i in range(start, len(ids)))
    count += len(ids) - start
print(json.dumps([len(rows), total / count]))
"""
    from bluefold.engine import tools

    folder = Path(run["folder"])
    env = tools.clean_env(HF_HOME=str(WORK / "hf"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([str(tools.find(TOOL) / "bin/python"), "-c", code], cwd=folder, env=env, capture_output=True, text=True)
    assert not done.returncode, done.stderr[-2500:]
    rows, mine = json.loads(done.stdout.splitlines()[-1])
    practice = WORK / "practice"
    practice.mkdir()
    shutil.copy(folder / "data/validation.jsonl", practice / "test.jsonl")
    command = [str(tools.find(TOOL) / "bin/mlx_lm.lora"), "--config", "config.yaml", "--test", "--data", str(practice), "--batch-size", "1", "--test-batches", "-1"]
    done = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True)
    theirs = float(done.stdout.split("Test loss ")[1].split(",")[0])
    status = loopomi("watch", run["run"], "--once")["status"]
    ours = json.loads((folder / "out/practice-loss.json").read_text())[-1]
    assert math.isclose(mine, status["practiceLossAfter"], rel_tol=1e-3), (mine, status)
    assert abs(theirs - ours["asMlxLmCountsIt"]) < 0.001, (theirs, ours)
    return f"{rows} rows token for token, with another chat template; practice loss {status['practiceLossAfter']:.4f}, measured again {mine:.4f}; as MLX-LM counts it {ours['asMlxLmCountsIt']:.4f}, its own --test says {theirs}"


def same_loss():
    """Training and answering show the same text: the loss the tool reports is measured again, with the tokens that answer.py makes and only their answers."""
    made = new("--max-steps", 20, "--learning-rate", 0.001)
    loopomi("run", made["run"])
    code = """
import json, torch, answer
from engine import Engine
job, tok, rows = answer.JOB, answer.tokenizer(), answer.rows("data/validation.jsonl")

def loss(adapter):
    model, found = Engine(job["base"], job["device"], tok.chat_template, adapter, dtype=job["dtype"]).model, []
    for n in range(0, len(rows), job["limits"]["batch"]):
        total = count = 0
        for question, (said,) in map(answer.trained, rows[n : n + job["limits"]["batch"]]):
            ids, start = answer.whole(tok, question + said), len(answer.shown(tok, question))
            with torch.inference_mode():
                p = model(input_ids=torch.tensor([ids], device=model.device)).logits[0].float().log_softmax(-1).cpu()
            total -= sum(p[i - 1, ids[i]].item() for i in range(start, len(ids)))
            count += len(ids) - start
        found.append(total / count)
    return sum(found) / len(found)

print(json.dumps([loss(None), loss("out")]))
"""
    from bluefold.engine import tools

    env = tools.clean_env(HF_HOME=str(WORK / "hf"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([str(tools.find(TOOL) / "bin/python"), "-c", code], cwd=made["folder"], env=env, capture_output=True, text=True)
    assert not done.returncode, done.stderr[-2500:]
    before, after = json.loads(done.stdout.splitlines()[-1])
    status = loopomi("watch", made["run"], "--once")["status"]
    theirs = status["practiceLossBefore"], status["practiceLossAfter"]
    assert math.isclose(before, theirs[0], rel_tol=2e-3) and math.isclose(after, theirs[1], rel_tol=1e-2), (before, after, theirs)
    return f"practice loss {theirs[0]:.4f} and {theirs[1]:.4f}, measured again {before:.4f} and {after:.4f}"


def dpo():
    """Preference pairs."""
    pairs = WORK / "pairs"
    pairs.mkdir(parents=True)
    teams = ["BILLING", "SHIPPING", "ACCOUNT", "PRODUCT", "SALES"]
    for part in ("train", "practice"):
        rows = [json.loads(x) for x in (SAMPLE / f"{part}.jsonl").read_text().splitlines()]
        made = [{"prompt": r["prompt"], "chosen": r["response"], "rejected": teams[teams.index(r["response"]) - 1]} for r in rows]
        (pairs / f"{part}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made))
    shutil.copy(SAMPLE / "test.jsonl", pairs)
    run = new("--method", "dpo", "--max-steps", 15, "--learning-rate", 0.0005, "--eval-every", 15, folder=pairs)["run"]
    loopomi("run", run)
    status = loopomi("watch", run, "--once")["status"]
    assert status["state"] == "finished" and status["practiceLoss"] == "down", status
    assert math.isclose(status["practiceLossBefore"], math.log(2), rel_tol=0.01)  # DPO starts at ln 2
    answers = loopomi("answer", run)
    return f"practice loss {status['practiceLossBefore']:.3g} to {status['practiceLossAfter']:.3g}, {answers['rows']} answers"


CHECKS = dict(basic=basic, kill=kill, close=close, pause=pause, nan=nan, zero=zero, elsewhere=elsewhere, offline=offline, axolotl=axolotl, same=same, dpo=dpo)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--tool", default="trl", choices=["trl", "mlx-lm", "llamafactory", "ms-swift"])
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    MODEL, TOOL, bad = a.model_dir.absolute(), a.tool, 0
    WORK = WORK.with_name(WORK.name + "-" + str(os.getpid()))
    for name in a.names or [n for n in CHECKS if TOOL == "trl" or n != "axolotl" and (TOOL != "mlx-lm" or n != "dpo")]:
        quiet.wait()
        began = time.monotonic()
        try:
            text = "passed  " + CHECKS[name]()
        except (AssertionError, StopIteration) as e:
            text, bad = f"FAILED  {str(e)[:1500]}", bad + 1
        print(f"{name:10} {time.monotonic() - began:4.0f} s  {text}", flush=True)
    sys.exit(bool(bad))
