"""A stand-in for TRL: same commands, same files, no model. Real training is in checks/real.py."""

import json
import os
import sys
from pathlib import Path

import pytest

from bluefold.engine import tools
from bluefold.engine.cli import main
from bluefold.engine.files import sha

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "checks"))
from stand_in import StandIn  # noqa: E402

REVISION = "a" * 40

SFT = """
import json, os, pathlib, sqlite3, sys, time, datetime, yaml
c = yaml.safe_load(open("config.yaml")); lr, steps = c["learning_rate"], c["max_steps"]
d = pathlib.Path(os.environ["TRACKIO_DIR"]); d.mkdir(parents=True)
con = sqlite3.connect(d / "bluefold.db", isolation_level=None); con.execute("PRAGMA journal_mode=WAL")
con.execute("CREATE TABLE metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, step INTEGER, metrics TEXT)")
con.execute("CREATE TABLE system_metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, metrics TEXT)")
def log(step, **m):
    m = {k.replace("_", "/", 1): v for k, v in m.items()}
    con.execute("INSERT INTO metrics (timestamp, step, metrics) VALUES (?, ?, ?)",
        (datetime.datetime.now(datetime.timezone.utc).isoformat(), step, json.dumps({**m, "train/global_step": step})))
loss = lambda s: 2.0 if lr == 0 else 2.0 / (1 + s)
log(0, eval_loss=2.0, eval_runtime=0.01)
for s in range(1, steps + 1):
    time.sleep(0.02)
    if lr == 7: raise RuntimeError("out of memory (made up)")
    log(s, train_loss="NaN" if lr > 100 and s > 2 else loss(s), train_learning_rate=lr, train_grad_norm=1.0)
    if s % c["eval_steps"] == 0 or s == steps: log(s, eval_loss=loss(s), eval_runtime=0.01)
pathlib.Path("out/adapter_model.safetensors").write_text("adapter")
pathlib.Path("out/adapter_config.json").write_text("{}")
"""
PYTHON = """#!{python}
import json, pathlib, sys
part = sys.argv[2]
if part == "--check": sys.exit()
base = "--base" in sys.argv
out = pathlib.Path("answers") / (part + ("-before" if base else "") + ".jsonl")
out.write_text("".join(json.dumps(dict(id=json.loads(q)["id"], response="no" if base else "yes")) + "\\n" for q in open(f"questions/{{part}}.jsonl")))
"""
TRL = """#!{python}
import subprocess, sys
subprocess.run([sys.executable, "{script}", *sys.argv[2:]], check=True)
"""


@pytest.fixture(autouse=True)
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    env = tools.folder("trl")
    (env / "bin").mkdir(parents=True)
    script = env / "lib/trl/scripts/sft.py"
    script.parent.mkdir(parents=True)
    script.write_text(SFT)
    for name, text in (("python", PYTHON), ("trl", TRL)):
        (env / "bin" / name).write_text(text.format(python=sys.executable, script=script))
        (env / "bin" / name).chmod(0o755)
    (env / "installed.json").write_text(json.dumps({"lock": sha(tools.lock("trl"))}))
    model = tmp_path / "models--some--model/snapshots" / REVISION
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_text("weights")
    (model / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    for part, count in (("train", 40), ("practice", 30), ("test", 30)):
        write(tmp_path / f"{part}.jsonl", [{"prompt": f"{part} question {i}", "response": "yes"} for i in range(count)])
    return tmp_path


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def ft(place, capsys):
    def call(*args, fails=False):
        capsys.readouterr()
        code = main([*map(str, args), "--json"])
        lines = [json.loads(x) for x in capsys.readouterr().out.split("\n") if x]
        if fails:
            assert code == 1, lines
            return lines[-1]["error"]
        assert not code or args[0] == "run", lines
        return lines[-1]

    return call


@pytest.fixture
def new(ft, place):
    def call(*args, **options):
        files = [x for part in ("train", "practice", "test") for x in ("--" + part, place / f"{part}.jsonl")]
        return ft("new", *files, "--model-dir", place / "models--some--model/snapshots" / REVISION, "--max-steps", 10, *args, **options)

    return call


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-cache"))
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "token"))
    folder = tmp_path / "shop"
    folder.mkdir()
    (folder / "config.json").write_text('{"max_position_embeddings": 512}')
    (folder / "chat_template.jinja").write_text("{{ messages }}")
    (folder / "model.safetensors").write_bytes(os.urandom(3_000_000))
    opened = []

    def open_(**options):
        opened.append(StandIn(folder, **options))
        monkeypatch.setenv("HF_ENDPOINT", opened[-1].url)
        return opened[-1]

    yield open_
    for s in opened:
        s.close()
