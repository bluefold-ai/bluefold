"""Installing, downloading, asking, limits: with stand-ins, so without PyPI, Hugging Face or a model."""

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

from bluefold.engine import Problem, api, files, judge, models, tools

REVISION = "a" * 40
FAKE_UV = """#!{python}
import os, pathlib, sys, time, json
note = pathlib.Path(os.environ["BLUEFOLD_HOME"]) / "uv.log"
with note.open("a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")
mode = (note.parent / "uv.mode").read_text() if (note.parent / "uv.mode").exists() else ""
if sys.argv[1] == "venv":
    pathlib.Path(sys.argv[-1], "bin").mkdir(parents=True, exist_ok=True)
else:
    print("Resolved 2 packages in 1s", "Downloading torch (80.0MiB)", "Downloading numpy (20.0MiB)", " Downloaded numpy", sep="\\n", flush=True)
    if mode.startswith("say "): sys.exit(mode[4:])
    time.sleep(30 if mode == "slow" else 0.3)
    print(" Downloaded torch", "Prepared 2 packages in 1s", sep="\\n")
"""


@pytest.fixture
def uv(place, monkeypatch):
    path = place / "uv"
    path.write_text(FAKE_UV.format(python=sys.executable))
    path.chmod(0o755)
    (place / "home").mkdir(exist_ok=True)
    package = place / "fake/uv.py"
    package.parent.mkdir()
    package.write_text(f"def find_uv_bin(): return {str(path)!r}\n")
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.setitem(sys.modules, "uv", None)
    monkeypatch.setattr(tools, "computer", lambda: ("Darwin", "arm64", 15))  # these tests install MLX-LM, which only runs on a Mac
    log = place / "home/uv.log"
    return lambda mode=None: (place / "home/uv.mode").write_text(mode) if mode is not None else [json.loads(x) for x in log.read_text().splitlines()]


def until(test, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := test():
            return value
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


# Tools


def test_two_people_install_at_once_and_it_runs_once(uv):
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda _: api.install("mlx-lm"), range(8)))
    assert {t["id"] for t in found} == {"install-mlx-lm-0.32.2"}
    done = api.task(found[0]["id"], 20)
    assert done["state"] == "done" and done["done"] == done["total"] == 100 * 1024**2, done
    assert [c[0] for c in uv()] == ["venv", "pip"]
    assert api.task(api.install("mlx-lm")["id"], 20)["state"] == "done" and len(uv()) == 2  # nothing to do
    row = next(t for t in api.tools() if t["id"] == "mlx-lm")
    assert row["installed"] and row["versions"][0]["current"]


def test_a_cancelled_or_killed_install_does_not_count(uv, place):
    uv("slow")
    id = api.install("mlx-lm")["id"]
    until(lambda: api.task(id)["total"])
    got = place / "home/cache" / id / "numpy.whl"  # what uv has downloaded so far
    got.parent.mkdir(parents=True, exist_ok=True)
    got.write_text("x")
    assert api.cancel(id)["state"] == "cancelled" and not got.parent.exists()
    assert not tools.ready("mlx-lm") and not tools.folder("mlx-lm").exists()
    api.install("mlx-lm")
    until(lambda: api.task(id)["total"])
    worker = files.read_json(place / f"home/tasks/{id}/status.json")["worker"]
    os.kill(worker, signal.SIGKILL)
    lost = until(lambda: (t := api.task(id))["state"] == "failed" and t)
    assert lost["code"] == "interrupted" and not files.processes(worker) and not tools.ready("mlx-lm")
    uv("")
    assert api.task(api.install("mlx-lm")["id"], 20)["state"] == "done" and tools.ready("mlx-lm")


@pytest.mark.parametrize("text, code", [
    ("error: failed to write: No space left on device (os error 28)", "no_space"),
    ("cause: error sending request for url (https://pypi.org/simple/numpy/)\ncause: tcp connect error", "no_internet"),
    ("hint: mlx-metal has no wheels with a matching platform tag", "not_supported"),
    ("error: Hash mismatch for `numpy==1`", "wrong_file"),
    ("something new", "tool_failed"),
])
def test_install_errors_in_plain_words(uv, text, code):
    uv("say " + text)
    end = api.task(api.install("mlx-lm")["id"], 20)
    assert (end["state"], end["code"]) == ("failed", code) and text.splitlines()[-1] in end["detail"] and "error" not in end["reason"]


def test_no_space_is_said_before_anything_starts(uv, monkeypatch):
    monkeypatch.setattr(tools.shutil, "disk_usage", lambda p: type("D", (), {"free": 5_000_000}))
    monkeypatch.setattr(tools, "needs", lambda tool: tools.TOOLS[tool]["space"]["Darwin"])
    with pytest.raises(Problem, match="needs about 1.0 GB, and 5 MB is free") as e:
        api.install("mlx-lm")
    assert e.value.code == "no_space"


def test_can_it_run_here(monkeypatch):
    for computer, able in ((("Darwin", "arm64", 15), {"trl", "mlx-lm", "llamafactory", "ms-swift"}), (("Linux", "x86_64", 0), {"trl", "llamafactory", "ms-swift"}), (("Darwin", "x86_64", 15), set()),
                           (("Darwin", "intel-mode", 15), set()), (("Darwin", "arm64", 14), {"trl", "llamafactory", "ms-swift"})):
        monkeypatch.setattr(tools, "computer", lambda c=computer: c)
        rows = {t["id"]: t["runs"]["sft"] for t in api.tools() if "sft" in t["runs"]}
        assert {k for k, v in rows.items() if v["canRun"]} == able, computer
        assert all(v["canRun"] or v["why"] for v in rows.values())


def test_an_old_version_stays_and_answers_its_runs(ft, new, place, monkeypatch):
    run = new()["run"]
    ft("run", run)
    old, lock = tools.folder("trl"), place / "new.lock"
    lock.write_text("trl==9\n")
    monkeypatch.setitem(tools.TOOLS, "trl", {**tools.TOOLS["trl"], "version": "9.0"})
    monkeypatch.setattr(tools, "lock", lambda tool: lock)
    env = tools.folder("trl")
    (env / "bin").mkdir(parents=True)
    (env / "installed.json").write_text(json.dumps(dict(tool="trl", version="9.0", lock=files.sha(lock), size=5)))
    versions = {v["version"]: v["current"] for v in next(t for t in api.tools() if t["id"] == "trl")["versions"]}
    assert versions == {"1.20.0": False, "9.0": True}
    assert ft("answer", run)["matches"] == 30
    assert api.remove("trl", "1.20.0")["version"] == "1.20.0" and not old.exists() and env.exists()
    assert api.run(".", run)["toolInstalled"] is False
    with pytest.raises(Problem, match="1.20.0, which this run was made with, is not installed") as e:
        api.answer(".", run)
    assert e.value.code == "not_installed"


def test_remove_waits_for_nobody(ft, new, place):
    run = new("--max-steps", 2000)["run"]
    ft("run", run, "--detach")
    until(lambda: api.run(".", run)["step"] >= 1)
    with pytest.raises(Problem, match=f"used by {run}") as e:
        api.remove("trl")
    assert e.value.code == "busy"
    api.stop(".", run)
    assert api.remove("trl")["freed"] > 0
    with pytest.raises(Problem):
        api.remove("trl")


# Models


def test_download_is_cut_off_and_carries_on(shop, place):
    server = shop(cut=700_000)
    about = api.model_info("some/model")
    assert about["license"] == "apache-2.0" and about["left"] == about["size"] > 3_000_000 and not about["ready"]
    assert not server.log  # looking downloads nothing
    done = api.task(api.download("some/model")["id"], 60)
    assert done["state"] == "done", done
    asked = [start for name, start in server.log if name == "model.safetensors"]
    assert asked[0] == 0 and len(asked) >= 4 and all(asked[1:])
    folder = Path(done["result"]["folder"])
    assert (folder / "model.safetensors").read_bytes() == (place / "shop/model.safetensors").read_bytes()
    assert not any(n == "pytorch_model.bin" for n, _ in server.log)
    assert [(m["name"], m["license"], m["maxTokens"], m["from"]) for m in api.models()] == [("some/model", "apache-2.0", 512, "downloaded")]


def test_download_cancelled_killed_and_started_again(shop, place):
    server = shop(slow=1_500_000)
    id = api.download("some/model")["id"]
    until(lambda: (api.task(id)["done"] or 0) > 500_000)
    assert api.cancel(id)["state"] == "cancelled" and not api.models()
    assert 0 < api.model_info("some/model")["left"] < 2_600_000
    api.download("some/model")
    until(lambda: (api.task(id)["done"] or 0) > 1_200_000)
    os.kill(files.read_json(place / f"home/tasks/{id}/status.json")["worker"], signal.SIGKILL)
    until(lambda: api.task(id)["code"] == "interrupted")
    assert not api.models()
    assert api.task(api.download("some/model")["id"], 30)["state"] == "done"
    assert [s for n, s in server.log if n == "model.safetensors"][-1] > 1_000_000


def test_a_server_that_cannot_carry_on_starts_the_file_again(shop):
    server = shop(slow=3_000_000, ranges=False)
    id = api.download("some/model")["id"]
    until(lambda: (api.task(id)["done"] or 0) > 500_000)
    api.cancel(id)
    assert api.task(api.download("some/model")["id"], 30)["state"] == "done" and server.log


def test_a_wrong_file_is_refused(shop, place):
    shop(wrong="model.safetensors")
    end = api.task(api.download("some/model")["id"], 30)
    assert end["code"] == "wrong_file" and "model.safetensors" in end["reason"] and not api.models()
    assert not list((place / "home/models").rglob("*.part"))


def test_permission_and_login(shop, place):
    # A four-byte marker can occur in the random mock weights, including in
    # the extensionless cache blob. Check every file against a distinct login.
    login = "bluefold-test-download-" + os.urandom(16).hex()
    server = shop(gated=True, login=login)
    with (server.folder / "model.safetensors").open("r+b") as weights:
        weights.write(b"good")  # Reproduce the old false positive.
    with pytest.raises(Problem, match="permission") as e:
        api.model_info("some/model")
    assert e.value.code == "needs_permission" and e.value.link == "https://huggingface.co/some/model"
    (place / "token").write_text(login + "\n")
    done = api.task(api.download("some/model")["id"], 30)
    assert done["state"] == "done" and not server.leaked  # the login never reaches the host with the files
    marker = login.encode()
    assert not [f for f in (place / "home").rglob("*") if f.is_file() and marker in f.read_bytes()]
    with pytest.raises(Problem) as e:
        api.model_info("other/model")
    assert e.value.code == "not_found"


def test_no_internet(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    with pytest.raises(Problem, match="cannot be reached") as e:
        api.model_info("some/model")
    assert e.value.code == "no_internet"


def test_a_folder_without_a_revision_gets_one_and_is_watched(place, shop):
    source = place / "shop"
    found = api.add_model(source)
    assert found["name"] == "local/shop" and len(found["revision"]) == 40 and found["from"] == "added"
    assert api.add_model(source)["revision"] == found["revision"] and len(api.models()) == 1
    assert models.here(found["name"], found["revision"])[2]
    (source / "config.json").write_text("{}")
    with pytest.raises(Problem) as e:
        models.here(found["name"], found["revision"])
    assert e.value.code == "changed"


def test_a_folder_name_becomes_a_name_the_libraries_accept(place, shop):
    folder = (place / "shop").rename(place / "β - 135M.. v2")
    assert api.add_model(folder)["name"] == "local/135M.v2"
    with pytest.raises(Problem, match="model name"):
        api.add_model(folder, "a--b")


def test_a_model_with_a_missing_part_is_not_complete(place, shop):
    source = place / "shop"
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model.safetensors", "b": "model-2.safetensors"}}))
    with pytest.raises(Problem, match="No complete model"):
        api.add_model(source)


# Runs


def test_time_limit(ft, new):
    run = new("--max-steps", 2000, "--time-limit-minutes", 0.05)["run"]
    ft("run", run)
    row = api.run(".", run)
    assert row["state"] == "stopped" and row["endedBy"] == "time_limit" and row["reason"] == "The time limit of 0.05 minutes was reached", row


def test_time_limit_survives_a_lost_watcher(ft, new):
    run = new("--max-steps", 2000, "--time-limit-minutes", 0.08)["run"]
    ft("run", run, "--detach")
    began = time.monotonic()
    row = until(lambda: (r := api.run(".", run))["step"] >= 1 and r)
    os.kill(row["watcher"], signal.SIGKILL)
    until(lambda: api.run(".", run)["state"] == "stopped", 20)
    assert api.run(".", run)["endedBy"] == "time_limit" and time.monotonic() - began < 9


@pytest.mark.skipif(sys.platform != "darwin", reason="caffeinate is part of macOS")
def test_the_mac_stays_awake_while_it_trains(ft, new):
    def awake():
        return subprocess.run(["pgrep", "-f", "caffeinate -i -w"], capture_output=True, text=True).stdout.split()

    run = new("--max-steps", 2000)["run"]
    ft("run", run, "--detach")
    row = until(lambda: (r := api.run(".", run)).get("awakePid") and r["secondsLeft"] and r)
    assert str(row["awakePid"]) in awake() and row["secondsLeft"] > 10
    api.stop(".", run)
    until(lambda: str(row["awakePid"]) not in awake())
    run = new("--max-steps", 2000, "--keep-awake", "no")["run"]
    ft("run", run, "--detach")
    assert "awakePid" not in until(lambda: (r := api.run(".", run))["step"] >= 1 and r)
    api.stop(".", run)


def test_time_left():
    rows = [dict(step=0, evalLoss=1.0, seconds=0)] + [dict(step=s, loss=1.0, seconds=2 * s) for s in range(1, 5)]
    assert judge.seconds_left(rows, [3], 20, 10) is None
    rows.append(dict(step=5, loss=1.0, seconds=10))
    assert judge.seconds_left(rows, [3], 20, 10) == 15 * 2 + 2 * 3


def test_settings_are_one_list(place):
    rows = api.settings("mlx-lm", "sft")
    assert all(r["text"].endswith(".") and set(r) == {"name", "type", "default", "min", "max", "text", "group"} for r in rows)
    parts = [place / f"{p}.jsonl" for p in ("train", "practice", "test")]
    model = place / "models--some--model/snapshots" / REVISION
    made = api.create_run("p", *parts, model_dir=model, settings=dict(epochs=2, batch=8, keepAwake=False))
    assert api.run("p", made["run"])["settings"]["maxSteps"] == 10
    for wrong in (dict(batch=0), dict(batch=1.5), dict(batch="4"), dict(keepAwake=1), dict(btach=4), dict(learningRate=float("nan"))):
        with pytest.raises(Problem) as e:
            api.create_run("p", *parts, model_dir=model, settings=wrong)
        assert e.value.code == "bad_input" and next(iter(wrong)) in str(e.value)
    assert len(api.runs("p")) == 1


def test_mlx_uses_every_row_for_every_batch(place):
    parts = [place / f"{p}.jsonl" for p in ("train", "practice", "test")]
    model = place / "models--some--model/snapshots" / REVISION
    made = api.create_run("p", *parts, tool="mlx-lm", model_dir=model, settings=dict(batch=16, evalEvery=2, epochs=1))
    assert made["notes"] == [] and api.run("p", made["run"])["settings"]["maxSteps"] == 3
    config = yaml.safe_load((Path(made["folder"]) / "config.yaml").read_text())
    assert {k: config[k] for k in ("batch_size", "grad_accumulation_steps", "iters", "steps_per_report", "save_every")} == dict(
        batch_size=1, grad_accumulation_steps=16, iters=48, steps_per_report=16, save_every=32)
    assert config["lr_schedule"]["arguments"][2] == 3  # the schedule counts updates
    assert api.create_run("p", *parts, tool="mlx-lm", model_dir=model, settings=dict(batch=64))["notes"] == []


def test_unknown_columns_are_ignored_and_named(place):
    rows = [{"prompt": f"q{i}", "response": "yes", "source": "web", "": "x"} for i in range(5)]
    (place / "extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (place / "chat.jsonl").write_text(json.dumps({"messages": [{"role": "user", "content": "c", "weight": 1}, {"role": "assistant", "content": "a"}]}) + "\n")
    found = api.check_files(place / "extra.jsonl", place / "chat.jsonl", place / "test.jsonl")
    assert found == {"rows": {"train": 5, "practice": 1, "test": 30}, "ignored": {"train": ["", "source"], "practice": ["messages.weight"], "test": []}}
    made = api.create_run("p", place / "extra.jsonl", place / "chat.jsonl", place / "test.jsonl", model_dir=place / "models--some--model/snapshots" / REVISION)
    assert "source" in made["notes"][0] and api.run("p", made["run"])["ignored"]["train"] == ["", "source"]
    (place / "tools.jsonl").write_text(json.dumps({"messages": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "a", "tool_calls": [{}]}]}) + "\n")
    with pytest.raises(Problem, match="tool calls are not supported"):
        api.check_files(place / "tools.jsonl", place / "chat.jsonl", place / "test.jsonl")


# Asking. The stand-in for the tool's Python answers with the question itself, in capitals.

ASK = """#!{python}
import json, os, pathlib, sys, time
if sys.argv[2] == "count":
    r = json.load(open(sys.argv[3]))
    json.dump([[q["id"], sum(len(m["content"].split()) for m in q["messages"])] for q in r["questions"]], open(sys.argv[4], "w")); sys.exit()
spec = json.loads(sys.stdin.readline())
with open(os.environ["HF_HUB_CACHE"] + "/loads", "a") as f: f.write("load\\n")
print(json.dumps(dict(ready=True)), flush=True)
for line in sys.stdin:
    q = json.loads(line); text = q["messages"][-1]["content"]
    if text == "crash": sys.exit("the model broke")
    time.sleep(30 if text == "slow" else 0.01)
    print(json.dumps(dict(response=("SYSTEM " if q["messages"][0]["role"] == "system" else "") + ("BASE " if q["base"] else "") + text.upper(), tokens=1, inputTokens=2, capped=False, ms=10)), flush=True)
"""


@pytest.fixture
def base(place):
    python = tools.folder("trl") / "bin/python"
    real = python.read_text()
    other = place / "answer-python"
    other.write_text(real)
    other.chmod(0o755)
    body = ASK.format(python=sys.executable).split("\n", 1)
    python.write_text(body[0] + f'\nimport os, sys\nif not sys.argv[1].endswith("serve.py"): os.execv({str(other)!r}, [{str(other)!r}, *sys.argv[1:]])\nsys.argv.insert(1, "")\n' + body[1].replace("sys.argv[2]", "sys.argv[3]").replace("sys.argv[4]", "sys.argv[5]").replace('open(sys.argv[3])', 'open(sys.argv[4])'))
    api.add_model(place / "models--some--model/snapshots" / REVISION)
    yield dict(model="some/model", revision=REVISION)
    api.close_model()


def loads(place):
    return len((place / "home/models/loads").read_text().splitlines())


def test_ask_a_base_model_and_load_it_once(base, place):
    first = api.task(api.ask("hello", **base)["id"], 20)
    assert first["result"]["answers"][0]["response"] == "HELLO", first
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        ids = list(pool.map(lambda n: api.ask([{"id": "x", "prompt": f"q{n}"}, f"p{n}"], system="Be brief", **base)["id"], range(6)))
    for n, id in enumerate(ids):
        assert [a["response"] for a in api.task(id, 20)["result"]["answers"]] == [f"SYSTEM Q{n}", f"SYSTEM P{n}"]
    assert loads(place) == 1
    assert api.close_model() == {"closed": True}


def test_asking_can_be_cancelled_and_a_broken_model_is_replaced(base, place):
    slow, behind = api.ask("slow", **base)["id"], api.ask("behind", **base)["id"]
    until(lambda: api.task(slow)["state"] == "running")
    assert api.cancel(behind)["state"] == "cancelled"
    assert api.cancel(slow)["state"] == "cancelled"
    broken = api.task(api.ask("crash", **base)["id"], 20)
    assert broken["code"] == "tool_failed" and "the model broke" in broken["detail"]
    assert api.task(api.ask("fine", **base)["id"], 20)["result"]["answers"][0]["response"] == "FINE"


def test_a_run_asks_a_loaded_model_to_leave(base, ft, new):
    api.task(api.ask("hello", **base)["id"], 20)
    run = new()["run"]
    began = time.monotonic()
    ft("run", run)
    assert api.run(".", run)["state"] == "finished" and time.monotonic() - began < 15


def test_asking_a_run(base, ft, new):
    run = new("--system", "Be brief")["run"]
    with pytest.raises(Problem) as e:
        api.ask("hello", project=".", run=run)
    assert e.value.code == "not_ready"
    assert api.task(api.ask("hello", project=".", run=run, base=True)["id"], 20)["result"]["answers"][0]["response"] == "SYSTEM BASE HELLO"
    ft("run", run)
    said = lambda **o: api.task(api.ask("hello", project=".", run=run, **o)["id"], 20)["result"]["answers"][0]["response"]  # noqa: E731
    assert (said(), said(system=""), said(base=True, system="")) == ("SYSTEM HELLO", "HELLO", "BASE HELLO")
    with pytest.raises(Problem, match="test questions") as e:
        api.ask("Test  QUESTION 3", project=".", run=run)
    assert e.value.code == "test_questions"
    with pytest.raises(Problem, match="test questions"):  # also when no run is named
        api.ask("test question 3", project=".", **base)
    counted = lambda **o: api.task(api.count_tokens("hello", project=".", run=run, **o)["id"], 20)["result"]["longest"]  # noqa: E731
    assert (counted(), counted(system="")) == (3, 1)  # the run's own system prompt counts


def test_the_loaded_model_leaves_by_itself(base, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_IDLE_SECONDS", "1")
    assert api.task(api.ask("hello", **base)["id"], 20)["state"] == "done"
    lock = files.home() / "asking.lock"
    assert files.is_locked(lock)
    until(lambda: not files.is_locked(lock), 5)
    assert not files.is_locked(files.home() / "training.lock")


def test_a_task_starts_while_others_keep_looking(base):
    over = threading.Event()

    def look():
        while not over.is_set():
            for alive in (files.home() / "tasks").glob("*/alive"):
                files.is_locked(alive)

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for _ in range(3):
            pool.submit(look)
        try:
            for _ in range(4):
                assert api.task(api.count_tokens("a b", **base)["id"], 20)["state"] == "done"
        finally:
            over.set()


def test_busy_while_another_run_trains(base, ft, new):
    run = new("--max-steps", 2000)["run"]
    ft("run", run, "--detach")
    until(lambda: api.run(".", run)["step"] >= 1)
    with pytest.raises(Problem, match=f"used by {run}") as e:
        api.ask("hello", **base)
    assert e.value.code == "busy"
    assert api.task(api.count_tokens("a b c", **base)["id"], 20)["state"] == "done"  # needs no model
    api.stop(".", run)


def test_count_tokens(base):
    done = api.task(api.count_tokens(["one two", {"id": "long", "prompt": "a b c d e"}], system="x", max_new_tokens=2, limit=6, **base)["id"], 20)
    assert done["result"] == {"counts": [{"id": "1", "tokens": 3, "tooLong": False}, {"id": "long", "tokens": 6, "tooLong": True}], "longest": 6, "limit": 6, "tooLong": 1}


def test_the_caller_may_disappear(base, place):
    code = f"from bluefold.engine import api; print(api.ask(['a', 'b'], model='some/model', revision={REVISION!r})['id'], flush=True); import os, signal; os.killpg(0, signal.SIGKILL)"
    id = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, start_new_session=True).stdout.strip()
    assert api.task(id, 20)["state"] == "done"


def test_every_error_is_plain(place):
    for wrong, code in ((lambda: api.task("nothing"), "not_found"), (lambda: api.task("../x"), "not_found"), (lambda: api.run(".", "run-0009"), "not_found"),
                        (lambda: api.install("vim"), "not_found"), (lambda: api.install("verl"), "not_supported"), (lambda: api.settings("trl", "grpo"), "not_supported"),
                        (lambda: api.ask([], model="a/b", revision=REVISION), "bad_input"), (lambda: api.ask("x", model="a/b", revision=REVISION), "not_found"),
                        (lambda: api.add_model("/nowhere"), "not_found"), (lambda: api.start(".", "../run"), "not_found")):
        with pytest.raises(Problem) as e:
            wrong()
        assert e.value.code == code and set(e.value.as_dict()) == {"error", "code", "detail", "link"}


def test_api_md_names_every_call():
    text = (Path(__file__).parent.parent.parent / "docs/api.md").read_text()
    missing = [name for name in api.__all__ if name not in ("Problem",) and f"`{name}(" not in text and f"{name}(" not in text]
    assert not missing
