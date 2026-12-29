"""TRL jobs on NVIDIA cards. There is none here, so PyTorch, Transformers and TRL are stand-ins; run.sh and answer.py are the real ones."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bluefold.engine import Problem, api, ask, job, judge
from bluefold.engine.cli import main

from .conftest import REVISION, SFT, write
from .test_chip_and_thinking import QWEN

HERE = Path(__file__).parent
T4 = ["--dtype", "float32", "--bf16", "false", "--fp16", "true"]
NOTE = "This NVIDIA card is older than bfloat16, so Loopomi trained in float16."
NONE = "This job needs an NVIDIA card. PyTorch finds none on this computer."
GEMM = "RuntimeError: gemm input type at::BFloat16 and output type float is only supported for CUDA devices with compute capability 8.0 or higher"

# As in PyTorch 2.16: without `including_emulation=False` an old card says yes too.
TORCH = """
import contextlib, os, types
CARD = os.environ["CARD"]
bfloat16, float16, float32 = "bfloat16", "float16", "float32"
cuda = types.SimpleNamespace(is_available=lambda: CARD != "none", is_bf16_supported=lambda including_emulation=True: CARD == "new" or CARD == "old" and including_emulation)
class Ids:
    def __init__(self, ids, device=None): self.ids, self.shape = ids, (len(ids), len(ids[0]))
    def __getitem__(self, key): return Row(self.ids[key[0]][key[1]]) if key[0] == 0 else Ids([x[key[1]] for x in self.ids])
    def tolist(self): return self.ids
class Row(list):
    def tolist(self): return list(self)
mps = types.SimpleNamespace(__name__="torch.mps")
cuda.__name__, cuda.empty_cache = "torch.cuda", lambda: None
tensor, ones_like, inference_mode = Ids, lambda x: x, contextlib.nullcontext
"""
TRANSFORMERS = """
import os, pathlib, types, torch
class Tok:
    eos_token_id, all_special_ids, chat_template = 0, [0], "{{ messages }}"
    def get_vocab(self): return {}
    def apply_chat_template(self, messages, add_generation_prompt=False, **_):
        text = "".join(m["role"][0] + ":" + m["content"] + chr(0) for m in messages) + ("a:" if add_generation_prompt else "")
        return {"input_ids": [ord(c) for c in text]}
    def decode(self, ids, **_): return "".join(chr(i) for i in ids if i)
class AutoTokenizer:
    @staticmethod
    def from_pretrained(place, **_):
        tok, file = Tok(), pathlib.Path(place) / "chat_template.jinja"
        if file.is_file(): tok.chat_template = file.read_text()
        return tok
class Model:
    generation_config, device, count = types.SimpleNamespace(eos_token_id=0), types.SimpleNamespace(type="cuda"), 0
    def to(self, place): return self
    def eval(self): return self
    def generate(self, input_ids, attention_mask, max_new_tokens, **_):
        rows, wide = input_ids.shape
        with open(os.environ["RECORD"] + "/asked", "a") as f: f.write(f"{rows} {max_new_tokens}\\n")
        if rows > int(os.environ.get("ROOM") or 999): raise RuntimeError("CUDA out of memory. Tried to allocate 9 GiB")
        if rows > 1:
            assert all(m == [0] * m.count(0) + [1] * m.count(1) and x[:m.count(0)] == [0] * m.count(0) for x, m in zip(input_ids.ids, attention_mask.ids))
            self.count += 1
            if self.count == int(os.environ.get("KILLED") or 0): os.kill(os.getpid(), 9)
        say = [[ord(c) for c in (f"{rows} {wide}" if os.environ.get("TELL") else "yes")] + [0]] * rows
        return torch.Ids([x + y for x, y in zip(input_ids.ids, say)])
class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(name, revision, dtype):
        with open(os.environ["RECORD"] + "/dtypes", "a") as f: f.write(dtype + "\\n")
        return Model()
"""
MODULES = {
    "torch.py": TORCH,
    "transformers.py": TRANSFORMERS,
    "peft.py": "class PeftModel:\n    from_pretrained = staticmethod(lambda model, adapter: model)\n",
    "huggingface_hub.py": "import os\nsnapshot_download = lambda *a, **k: os.environ['MODEL']\n",
}
# Fails as the real one did on a T4: the real error, then a long one of its own.
TRL = '''#!{python}
import json, os, pathlib, sys
pathlib.Path(os.environ["RECORD"], "argv").write_text(json.dumps([sys.argv[1:], os.environ["HF_HUB_CACHE"]]))
if os.environ.get("FAIL"):
    lines = pathlib.Path({log!r}).read_bytes().split(b"\\n")
    sys.stdout.buffer.write(b"\\n".join(lines[2:85]) + b"\\n  0%|   | 0/9 [00:00<?, ?it/s]")
    sys.exit(1)
'''


@pytest.fixture
def made(place):
    """A job for an NVIDIA card, copied to "another computer"."""

    def call(method="sft", template="{{ messages }}", **options):
        if method == "dpo":
            for part in ("train", "practice"):
                write(place / f"{part}.jsonl", [{"prompt": f"{part} {i}", "chosen": "yes", "rejected": "no"} for i in range(30)])
        model = place / "models--some--model/snapshots" / REVISION
        (model / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
        run = api.create_run("p", place / "train.jsonl", place / "practice.jsonl", model_dir=model, method=method, settings={"maxSteps": 10}, **{"device": "cuda", **options})["run"]
        return place / "p/runs" / run

    return call


@pytest.fixture
def elsewhere(place):
    """Run a job folder the way a person does, on a computer with this card."""
    fake = place / "fake"
    (fake / "bin").mkdir(parents=True)
    (fake / "modules").mkdir()
    for name, text in MODULES.items():
        (fake / "modules" / name).write_text(text)
    (fake / "bin/python").write_text(f'#!/bin/sh\nPYTHONPATH="{fake / "modules"}" exec "{sys.executable}" "$@"\n')
    (fake / "bin/trl").write_text(TRL.format(python=sys.executable, log=str(HERE / "t4_log.txt")) + SFT)
    for file in (fake / "bin").iterdir():
        file.chmod(0o755)

    def call(folder, *args, card="old", fail=False, **more):
        env = {**os.environ, "BLUEFOLD_ENV": str(fake), "RECORD": str(fake), "CARD": card, "MODEL": str(place / "models--some--model/snapshots" / REVISION), "FAIL": "yes" if fail else "", **more}
        for name in ("argv", "dtypes", "asked"):
            (fake / name).unlink(missing_ok=True)
        done = subprocess.run(["bash", "run.sh", *args], cwd=folder, env=env, capture_output=True, text=True)
        argv = json.loads((fake / "argv").read_text()) if (fake / "argv").exists() else None
        return done.returncode, argv, (fake / "dtypes").read_text().split() if (fake / "dtypes").exists() else []

    return call


def away(folder, place):
    return shutil.copytree(folder, place / "other computer" / folder.name)


def as_010(folder):
    """The same job as Bluefold 0.1.0 made it: with the scripts of that version, and so with other fingerprints."""
    old = {name: (HERE.parent / "files/job-0.1.0" / name).read_text() for name in ("run.sh", "answer.py", "engine_trl.py")}
    (folder / "run.sh").write_text(old["run.sh"].replace("@TRAIN@", '"$ENV/bin/trl" sft --config config.yaml'))
    (folder / "answer.py").write_text(old["answer.py"])
    (folder / "engine.py").write_text(old["engine_trl.py"])
    made = json.loads((folder / "job.json").read_text())
    (folder / "job.json").write_text(json.dumps({**made, "files": job.fingerprints(folder)}))
    history = folder.parent.parent / "history.jsonl"
    events = [json.loads(x) for x in history.read_text().splitlines()]
    events[-1]["jobSha"] = job.sha(folder / "job.json")
    write(history, events)
    return folder


def back(folder, place):
    result = api.import_job("p", folder)
    row = api.run("p", result["run"])
    assert row["reason"] == result["reason"] and row["note"] == result["note"]
    assert next(r for r in api.runs("p") if r["run"] == result["run"])["note"] == result["note"]
    return result, row


@pytest.mark.parametrize("card, flags, dtype, note", [("old", T4, "float16", NOTE), ("new", [], "bfloat16", None)])
@pytest.mark.parametrize("method, template", [("sft", "{{ messages }}"), ("dpo", "{{ messages }}"), ("dpo", QWEN)])
def test_the_card_decides_when_the_job_starts(made, elsewhere, place, card, flags, dtype, note, method, template):
    folder = away(made(method, template), place)
    before = job.fingerprints(folder)
    code, (argv, cache), dtypes = elsewhere(folder, card=card)
    assert code == 0 and argv == [method, "--config", "config.yaml", *flags] and dtypes == [dtype]
    assert cache.endswith("out/cache/model") == (template == QWEN)
    assert elsewhere(folder, "answer", "practice", "--base", card=card)[2] == [dtype]
    assert job.fingerprints(folder) == before and json.loads((folder / "job.json").read_text())["dtype"] == "bfloat16"
    check = json.loads((folder / "out/check.json").read_text())
    assert check.get("dtype") == (dtype if note else None) and (NOTE in (folder / "log.txt").read_text()) == bool(note)
    result, row = back(folder, place)
    assert (result["state"], result["reason"], result["note"]) == ("finished", "All 10 steps done", note)
    assert not [x for x in row["logTail"] if "answered" in x or "The training" in x]
    if method == "sft":
        assert result["answers"]["practice"]["matches"] == 30


def test_ask_uses_the_precision_of_the_run(made, elsewhere, place, monkeypatch):
    folder = away(made(), place)
    elsewhere(folder)
    run = back(folder, place)[0]["run"]
    monkeypatch.setattr("bluefold.engine.device.usual", lambda: "cuda")
    assert ask.subject(project="p", run=run)["dtype"] == "float16"
    file = place / "p/runs" / run / "out/check.json"
    for text in ("{broken", "[]", '{"dtype": "float64"}', '{"dtype": ["float16"]}'):
        file.write_text(text)
        assert ask.subject(project="p", run=run)["dtype"] == "bfloat16"
    monkeypatch.setattr("bluefold.engine.device.usual", lambda: "cpu")
    assert ask.subject(project="p", run=run)["dtype"] == "float32"


def test_the_note_is_shown_and_kept(made, elsewhere, place, capsys):
    folder = away(made(), place)
    elsewhere(folder)
    assert main(["import", "--project", "p", "--job", str(folder)]) in (None, 0)
    assert capsys.readouterr().out.count(NOTE) == 1
    shutil.rmtree(place / "p/runs/run-0001")
    note = api.runs("p")[0]["note"]
    assert "missing" in note and NOTE in note


@pytest.mark.parametrize("tool", ["trl", "axolotl"])
def test_no_card_is_one_plain_sentence(made, elsewhere, place, tool):
    folder = away(made(**({} if tool == "trl" else {"tool": tool, "device": None})), place)
    code, argv, _ = elsewhere(folder, card="none")
    assert code != 0 and argv is None and "Traceback" not in (folder / "log.txt").read_text()
    result, row = back(folder, place)
    assert (result["state"], result["reason"], row["logTail"][-1]) == ("failed", NONE, NONE)


@pytest.mark.parametrize("old", [False, True], ids=["new", "0.1.0"])
@pytest.mark.parametrize("order", ["failed", "failed, base", "base, failed", "failed, long base", "finished, test"])
def test_the_reason_is_the_trainings_own(made, elsewhere, place, old, order):
    folder = made()
    folder = away(as_010(folder) if old else folder, place)
    fail = "failed" in order
    if order == "base, failed":
        assert elsewhere(folder, "answer", "practice", "--base")[0] == 0
    assert (elsewhere(folder, "train", card="new", fail=fail)[0] != 0) == fail
    if order == "finished, test":
        (folder / "questions/test.jsonl").write_text((folder / "questions/practice.jsonl").read_text())
        assert elsewhere(folder, "answer", "test", card="new")[0] == 0
        (folder / "questions/test.jsonl").unlink()
        (folder / "answers/test.jsonl").unlink()
    elif order.startswith("failed,"):
        assert elsewhere(folder, "answer", "practice", "--base", card="new")[0] == 0
    if "long" in order:
        with (folder / "log.txt").open("a") as log:
            log.write("".join(f"answered {i} / 4000\n" for i in range(4000)))
    assert (folder / "log.txt").read_text().count("answered 30 / 30") == ("," in order)
    result, row = back(folder, place)
    assert (result["state"], result["reason"]) == (("failed", GEMM) if fail else ("finished", "All 10 steps done"))
    assert not [x for x in row["logTail"] if "answered" in x or "The training" in x]
    if fail:
        assert row["endedBy"] == "tool_failed" and "CalledProcessError" in "".join(row["logTail"])


def test_the_real_log_of_a_t4():
    """Training failed, then the model before training answered. This is the log of a first run on a rented T4."""
    log = judge.training_log(HERE / "t4_log.txt")
    assert "CalledProcessError" in log[-1] and judge.why_failed(1, log) == ("tool_failed", GEMM)


def test_an_old_log_whose_check_failed(tmp_path):
    log = tmp_path / "log.txt"
    log.write_text("data/train.jsonl, row 3 has 2000 tokens. Raise --max-length.\nLoading weights: 100%|###| 2/2 [00:00]\nanswered 1 / 2\nanswered 2 / 2\n")
    assert judge.why_failed(1, judge.training_log(log)) == ("tool_failed", "data/train.jsonl, row 3 has 2000 tokens. Raise --max-length.")
    assert judge.training_log(tmp_path / "nothing") == []


def test_jobs_for_other_devices_have_the_same_command_as_before(made):
    for device in ("cpu", "metal"):
        assert '"$ENV/bin/trl" sft --config config.yaml\n' in (made(device=device) / "run.sh").read_text()
    with pytest.raises(Problem):
        made(device="tpu")
