"""Checks of installing, downloading, asking and the time limit, with the real packages and the real 135M model.

python checks/tools_and_models.py --model-dir FOLDER [name ...]     names: install download ask limit lost compare

`install` uses a new, empty BLUEFOLD_HOME in a folder with a space in its name, and PyPI. The others use $BLUEFOLD_HOME.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import quiet
from stand_in import StandIn

HERE = Path(__file__).resolve().parent.parent
SAMPLE = HERE / "bluefold/engine/samples"
SYSTEM = "Reply with one word, the team for this message: BILLING, SHIPPING, ACCOUNT, PRODUCT or SALES."


def py(code, home, **env):
    """Run code in a process of its own and get its last line as JSON."""
    done = subprocess.run([sys.executable, "-c", "import json, os, signal, sys\nfrom bluefold.engine import api\n" + code], capture_output=True, text=True,
                          start_new_session=True, env={**os.environ, "BLUEFOLD_HOME": str(home), **env})
    assert done.returncode in (0, -9), done.stderr[-1500:]
    return json.loads(done.stdout.splitlines()[-1])


DIE = "; sys.stdout.flush(); os.killpg(0, signal.SIGKILL)"


def until(test, seconds=120):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := test():
            return value
        time.sleep(0.1)
    raise AssertionError("it did not happen in time")


def bare():
    """The environment of an app that was opened from its icon: no uv, no shell settings."""
    return {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}


def install():
    """An empty BLUEFOLD_HOME: cancel, two processes at once, a caller that disappears, remove."""
    home = Path(tempfile.mkdtemp(prefix="bluefold check ")) / "Yoomi Home ✓"
    try:
        view = lambda id: py(f"print(json.dumps(api.task({id!r})))", home)  # noqa: E731
        start = lambda tool, die="": py(f"print(json.dumps(api.install({tool!r}))){die}", home, **bare())  # noqa: E731
        id = start("trl")["id"]
        half = until(lambda: (t := view(id))["total"] and t["done"] > 0.3 * t["total"] and t)
        gone = py(f"print(json.dumps(api.cancel({id!r})))", home)
        assert gone["state"] == "cancelled" and half["done"] < half["total"] and not list((home / "tools").glob("*")), gone
        two = [subprocess.Popen([sys.executable, "-c", "from bluefold.engine import api; print(api.install('trl')['id'])"], env={**os.environ, "BLUEFOLD_HOME": str(home), **bare()}, stdout=subprocess.PIPE, text=True) for _ in range(2)]
        assert {p.communicate()[0].strip() for p in two} == {id}
        other = start("mlx-lm", DIE)["id"]
        workers = subprocess.run(["pgrep", "-f", f"bluefold.engine.tasks {id}"], capture_output=True, text=True).stdout.split()
        assert len(workers) == 1, workers
        ends = [until(lambda i=i: (t := view(i))["endedAt"] and t, 300) for i in (id, other)]
        assert [t["state"] for t in ends] == ["done", "done"], ends
        sizes = {t["id"]: t["size"] for t in py("print(json.dumps(api.tools()))", home) if t["installed"]}
        assert set(sizes) == {"trl", "mlx-lm"} and not list((home / "cache").glob("*"))
        freed = py("print(json.dumps(api.remove('trl')))", home)
        assert freed["freed"] == sizes["trl"] and [p.name for p in (home / "tools").iterdir()] == ["mlx-lm-0.32.2"]
        return f"cancelled at {half['done'] / half['total']:.0%}, installed once for two callers, went on without its caller; TRL {sizes['trl'] / 1e9:.2f} GB, MLX-LM {sizes['mlx-lm'] / 1e9:.2f} GB"
    finally:
        shutil.rmtree(home.parent)


def download():
    """The SmolLM2 files from a server on this Mac: the caller disappears, the worker is killed, the line is cut, a wrong file."""
    home = Path(tempfile.mkdtemp(prefix="bluefold check "))
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    more = dict(HF_TOKEN="", HF_TOKEN_PATH=str(home / "no-token"), HF_HUB_CACHE=str(home / "no-cache"))
    server = StandIn(MODEL, name, slow=90_000_000, cut=100_000_000)
    wrong = StandIn(MODEL, name, wrong="tokenizer.json")
    try:
        bad = py(f"print(json.dumps(api.task(api.download({name!r})['id'], 60)))", home / "other", HF_ENDPOINT=wrong.url, **more)
        assert bad["code"] == "wrong_file" and "tokenizer.json" in bad["reason"], bad
        more["HF_ENDPOINT"] = server.url
        about = py(f"print(json.dumps(api.model_info({name!r})))", home, **more)
        assert about["license"] == "apache-2.0" and about["revision"] == MODEL.name and about["size"] > 270_000_000
        id = py(f"print(json.dumps(api.download({name!r}))){DIE}", home, **more)["id"]
        view = lambda: py(f"print(json.dumps(api.task({id!r})))", home)  # noqa: E731
        until(lambda: (view()["done"] or 0) > 60_000_000)
        os.kill(json.loads((home / f"tasks/{id}/status.json").read_text())["worker"], signal.SIGKILL)
        assert view()["code"] == "interrupted" and not py("print(json.dumps(api.models()))", home, **more)
        end = py(f"print(json.dumps(api.task(api.download({name!r})['id'], 100)))", home, **more)
        assert end["state"] == "done", end
        folder = Path(end["result"]["folder"])
        for f in folder.iterdir():
            assert f.read_bytes() == (MODEL / f.name).read_bytes(), f.name
        starts = [at for n, at in server.log if n == "model.safetensors"]
        assert starts[0] == 0 and all(starts[1:]) and len(starts) >= 3, starts
        return f"{len(list(folder.iterdir()))} files, the same bytes; {len(starts)} connections, carried on at {', '.join(f'{x / 1e6:.0f}' for x in starts[1:])} MB; wrong file refused"
    finally:
        server.close()
        wrong.close()
        shutil.rmtree(home)


def ask():
    """Real models: base with and without a system prompt, one load for many questions, tokens, a caller that disappears."""
    from bluefold.engine import api

    found = api.add_model(MODEL)
    base = dict(model=found["name"], revision=found["revision"])
    said = []
    for tool in ("mlx-lm", "trl"):
        times = []
        for system in (SYSTEM, None, SYSTEM):
            began = time.monotonic()
            done = api.task(api.ask("My parcel is late.", system=system, max_new_tokens=8, tool=tool, **base)["id"], 60)
            assert done["state"] == "done", done
            times.append(time.monotonic() - began)
            said.append(done["result"]["answers"][0])
        assert said[-1]["response"] == said[-3]["response"] and said[-1]["inputTokens"] > said[-2]["inputTokens"]
        assert times[1] < 1 and times[2] < 1, times
    assert said[0]["response"] == said[3]["response"], (said[0], said[3])  # the same model in two tools
    counted = api.task(api.count_tokens(["My parcel is late."], system=SYSTEM, max_new_tokens=8, **base)["id"], 60)["result"]
    assert counted["counts"][0]["tokens"] == said[0]["inputTokens"] and counted["limit"] == 8192, counted
    lost = py(f"print(json.dumps(api.ask(['a'] * 1 + [str(i) for i in range(20)], max_new_tokens=60, tool='trl', **{base!r}))){DIE}", os.environ["BLUEFOLD_HOME"])
    end = api.task(lost["id"], 90)
    assert end["state"] == "done" and len(end["result"]["answers"]) == 21, end
    assert api.close_model()["closed"]
    return f"first answer {times[0]:.1f} s, then {times[1]:.2f} s with TRL; {counted['counts'][0]['tokens']} tokens; 21 answers after the caller disappeared"


def project():
    return Path(os.environ["BLUEFOLD_HOME"]) / "checks" / time.strftime("tools_and_models %Y%m%d-%H%M%S")


def make(root, tool, **settings):
    from bluefold.engine import api

    files = [SAMPLE / f"{p}.jsonl" for p in ("train", "practice", "test")]
    return api.create_run(root, *files, tool=tool, model_dir=MODEL, system=SYSTEM, settings=dict(maxNewTokens=8, maxLength=256, **settings))["run"]


def limit():
    """One minute, with real training."""
    from bluefold.engine import api

    root = project()
    run = make(root, "trl", maxSteps=5000, timeLimitMinutes=1)
    began = time.monotonic()
    api.start(root, run)
    left = until(lambda: api.run(root, run)["secondsLeft"])
    row = until(lambda: (r := api.run(root, run))["state"] == "stopped" and r)
    assert row["endedBy"] == "time_limit" and 58 < time.monotonic() - began < 75, row
    return f"{row['reason']}, after {row['step']} steps; it had said about {left} seconds were left"


def lost():
    """The process that asked for the practice answers is killed at once; the answers are finished and counted."""
    from bluefold.engine import api

    root = project()
    said = []
    for tool in ("mlx-lm", "trl"):
        run = make(root, tool, maxSteps=3)
        api.start(root, run)
        until(lambda r=run: api.run(root, r)["state"] == "finished")
        id = py(f"print(json.dumps(api.answer({str(root)!r}, {run!r}))){DIE}", os.environ["BLUEFOLD_HOME"])["id"]
        assert api.task(id)["state"] in ("waiting", "running")
        end = api.task(id, 90)
        assert end["state"] == "done" and end["result"]["rows"] == 40 and api.run(root, run)["answers"]["practice"]["rows"] == 40, end
        said.append(tool)
    return f"answered to the end without the caller, with {' and '.join(said)}"


def compare():
    """The same data with TRL and with MLX-LM: two runs with the same questions and the same fields."""
    from bluefold.engine import api

    root, rows = project(), []
    for tool in ("trl", "mlx-lm"):
        run = make(root, tool, maxSteps=20, learningRate=0.001, batch=10)
        api.start(root, run)
        until(lambda r=run: api.run(root, r)["state"] not in ("waiting", "running"))
        assert api.task(api.answer(root, run)["id"], 90)["state"] == "done"
    rows = api.runs(root)
    assert set(rows[0]) == set(rows[1]) and rows[0]["set"] == rows[1]["set"], rows
    a, b = (api.answers(root, r["run"]) for r in rows)
    assert [(x["id"], x["question"], x["right"]) for x in a] == [(x["id"], x["question"], x["right"]) for x in b]
    before = [r["practiceLossBefore"] for r in rows]
    assert abs(before[0] - before[1]) < 0.05, before
    return "; ".join(f"{r['tool']}: practice loss {r['practiceLossBefore']:.3f} to {r['practiceLossAfter']:.3f}, {r['answers']['practice']['matches']} of 40 right" for r in rows)


CHECKS = dict(install=install, download=download, ask=ask, limit=limit, lost=lost, compare=compare)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    MODEL, bad = a.model_dir.absolute(), 0
    for name in a.names or CHECKS:
        quiet.wait()
        began = time.monotonic()
        try:
            text = "passed  " + CHECKS[name]()
        except AssertionError as e:
            text, bad = f"FAILED  {str(e)[:1500]}", bad + 1
        print(f"{name:10} {time.monotonic() - began:4.0f} s  {text}", flush=True)
    sys.exit(bool(bad))
