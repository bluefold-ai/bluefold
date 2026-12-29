"""The training tools that Loopomi adds: their jobs, and the steps in train.py that need no model. Real training is in checks/real.py."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bluefold import api, cli, trainers
from bluefold.engine import Problem, tools
from bluefold.engine.files import sha

from .engine.conftest import PYTHON, REVISION, SFT, write

OURS = ["llamafactory", "ms-swift", "unsloth"]
JOBS = [("llamafactory", "sft"), ("llamafactory", "dpo"), ("ms-swift", "sft"), ("ms-swift", "dpo"), ("unsloth", "sft")]
TRAINS = 'if sys.argv[1] == "train.py":\n    if part == "train": exec(pathlib.Path({script!r}).read_text())\n    sys.exit()\n'


@pytest.fixture
def made(new, place):
    """One job of a tool, and its folder."""

    def call(tool, method="sft", *args):
        (place / "models--some--model/snapshots" / REVISION / "chat_template.jinja").write_text("{{ messages }}")
        if method == "dpo":
            for part in ("train", "practice"):
                write(place / f"{part}.jsonl", [dict(prompt=f"{part} question {i}", chosen="yes", rejected="no") for i in range(30)])
        return Path(new("--tool", tool, "--method", method, *args)["folder"])

    return call


@pytest.fixture
def ready(place):
    """A stand-in for an installed tool: the same steps, no model."""

    def call(tool):
        env = tools.folder(tool)
        (env / "bin").mkdir(parents=True)
        script = env / "sft.py"
        script.write_text(SFT)
        before, after = PYTHON.format(python=sys.executable).split('if part == "--check"')
        (env / "bin/python").write_text(before + TRAINS.format(script=str(script)) + 'if part == "--check"' + after)
        (env / "bin/python").chmod(0o755)
        (env / "installed.json").write_text(json.dumps(dict(lock=sha(tools.lock(tool)))))

    return call


@pytest.fixture
def steps(monkeypatch):
    """The train.py of a job as a module, with a tokenizer that makes one token of every word."""

    def template(messages, add_generation_prompt=False, tokenize=True, return_dict=True):
        return dict(input_ids=" ".join(f"<{m['role']}> {m['content']} <end>" for m in messages).split() + ["<assistant>"] * add_generation_prompt)

    def load(folder, **modules):
        monkeypatch.chdir(folder)
        for name in ("answer", "train"):
            spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            monkeypatch.setitem(sys.modules, name, module)
        sys.modules["answer"].tokenizer = lambda: SimpleNamespace(apply_chat_template=template)
        for name, stub in modules.items():
            monkeypatch.setitem(sys.modules, name, stub)
        return module

    return load


@pytest.mark.parametrize(("tool", "method"), JOBS)
def test_a_job_holds_everything_it_needs(made, tool, method):
    folder = made(tool, method, "--learning-rate", 0.003, "--batch", 2, "--lora-r", 8)
    job, config, run = json.loads((folder / "job.json").read_text()), yaml.safe_load((folder / "config.yaml").read_text()), (folder / "run.sh").read_text()
    assert (job["tool"]["id"], job["tool"]["version"], job["method"]) == (tool, tools.TOOLS[tool]["version"], method)
    assert (folder / "train.py").read_bytes() == tools.ADAPTERS[tool]["train"].read_bytes() and job["files"]["train.py"] == sha(folder / "train.py")
    assert (folder / "requirements.lock").read_bytes() == (trainers.HERE / f"locks/{tool}.lock").read_bytes()
    assert run.index("train.py before") < run.index("train.py train") and "@TRAIN@" not in run
    flat = {k: v for part in config.values() if isinstance(part, dict) for k, v in part.items()} | config
    assert (flat["learning_rate"], flat["max_steps"], flat["per_device_train_batch_size"], flat.get("lora_rank", flat.get("r"))) == (0.003, 10, 2, 8)
    assert flat["project"] == "bluefold" and flat["push_to_hub"] is False and flat["logging_nan_inf_filter"] is False


@pytest.mark.parametrize(("tool", "method"), JOBS)
@pytest.mark.parametrize(("device", "dtype", "checkpointing"), [("cuda", "bfloat16", True), ("metal", "float32", False)])
def test_the_settings_follow_the_card(tool, method, device, dtype, checkpointing):
    values = dict(method=method, model="some/model", revision=REVISION, device=device, dtype=dtype, checkpointing=checkpointing, loraR=16, loraAlpha=32, maxLength=256, maxSteps=10, batch=4, learningRate=0.001, seed=42, evalEvery=5)
    config = tools.ADAPTERS[tool]["config"](values)
    flat = {k: v for part in config.values() if isinstance(part, dict) for k, v in part.items()} | config
    assert flat["bf16"] is (device == "cuda") and flat.get("torch_dtype", flat.get("dtype", dtype)) == dtype
    assert dtype not in ("float16",) and bool({**flat, "gradient_checkpointing": not flat["disable_gradient_checkpointing"]}["gradient_checkpointing"] if tool == "llamafactory" else flat.get("gradient_checkpointing", flat.get("use_gradient_checkpointing"))) is checkpointing
    if method == "dpo":
        assert 0.1 in (config.get("pref_beta"), config.get("beta")) and "sigmoid" in (config.get("pref_loss"), *config.get("loss_type", []))


@pytest.mark.parametrize("tool", ["llamafactory", "ms-swift"])
@pytest.mark.parametrize("method", ["sft", "dpo"])
def test_a_run_from_start_to_answers(made, ready, ft, tool, method):
    ready(tool)
    run = made(tool, method).name
    ft("run", run)
    row = api.run(".", run)
    assert (row["state"], row["step"], row["exported"], row["practiceLoss"]) == ("finished", 10, False, "down"), row
    assert ft("answer", run)["rows"] == 30


def test_a_changed_step_is_noticed(made, ready, ft):
    ready("llamafactory")
    folder = made("llamafactory")
    (folder / "train.py").write_text((folder / "train.py").read_text() + "\n")
    assert "train.py" in ft("run", folder.name, fails=True)


def test_the_model_sees_the_same_text_in_training(made, steps):
    """LlamaFactory gets ready tokens. Only the answer counts for the loss."""
    train = steps(made("llamafactory"))
    tok = sys.modules["answer"].tokenizer()
    row = train.tokens(tok, dict(prompt=[dict(role="user", content="a b")], completion=[dict(role="assistant", content="c")]))
    assert row["input_ids"] == ["<user>", "a", "b", "<end>", "<assistant>", "c", "<end>"] and row["labels"] == [-100] * 5 + ["c", "<end>"] and row["attention_mask"] == [1] * 7
    pair = train.tokens(tok, dict(prompt=[dict(role="user", content="a")], chosen=[dict(role="assistant", content="c")], rejected=[dict(role="assistant", content="d d")]))
    assert pair["chosen_input_ids"][-2:] == ["c", "<end>"] and pair["rejected_labels"] == [-100] * 4 + ["d", "d", "<end>"] and "input_ids" not in pair


@pytest.mark.parametrize("method", ["sft", "dpo"])
def test_ms_swift_finds_the_tokens_by_name(made, steps, place, method):
    model = place / "models--some--model/snapshots" / REVISION
    (model / "config.json").write_text(json.dumps(dict(model_type="llama", auto_map=dict(AutoModel="own.Model"))))
    for name in ("own.py", "consolidated.safetensors", "notes.md"):
        (model / name).write_text("x")
    asked = {}
    hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=True), snapshot_download=lambda name, **more: asked.update(more, name=name) or str(model))
    folder = made("ms-swift", method)
    steps(folder, huggingface_hub=hub).before()
    rows = [json.loads(x) for x in (folder / "out/cache/train.jsonl").read_text().splitlines()]
    tokens = json.loads((folder / "out/cache/tokens.json").read_text())
    start, ids = tokens[rows[3]["messages"][-1]["content"]]
    assert ids[start:] == ["yes", "<end>"] and ids[start - 1] == "<assistant>" and "3" in ids and len(rows) == (30 if method == "dpo" else 40)
    if method == "dpo":
        start, ids = tokens[rows[3]["rejected_response"]]
        assert ids[start:] == ["no", "<end>"]
    # ms-swift would run Python code that comes with a model. Here there is none, and nothing asks for it.
    here = folder / yaml.safe_load((folder / "config.yaml").read_text())["model"]
    assert {f.name for f in here.iterdir()} == {"config.json", "model.safetensors", "tokenizer_config.json", "chat_template.jinja"}
    assert json.loads((here / "config.json").read_text()) == dict(model_type="llama") and (here / "model.safetensors").is_symlink()
    assert asked["name"] == "some/model" and asked["revision"] == REVISION and asked["local_files_only"] is True


def test_unsloth_gets_the_same_tokens(made, steps):
    kept = {}
    data = SimpleNamespace(Dataset=SimpleNamespace(from_list=list), DatasetDict=lambda parts: SimpleNamespace(save_to_disk=lambda to: kept.update(parts, to=to)))
    hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=False), snapshot_download=lambda name, **more: kept.update(asked=more))
    steps(made("unsloth"), datasets=data, huggingface_hub=hub).before()
    assert kept["to"] == "out/cache/tokens" and (len(kept["train"]), len(kept["validation"])) == (40, 30) and kept["asked"]["local_files_only"] is False
    row = kept["train"][0]
    assert row["labels"].count(-100) == row["input_ids"].index("<assistant>") + 1 and row["labels"][-2:] == ["yes", "<end>"]


def test_unsloth_jobs_are_for_another_computer(made, ft, place):
    folder = made("unsloth")
    row = api.run(".", folder.name)
    assert row["exported"] and row["device"] == "cuda"
    assert "only exported" in ft("run", folder.name, fails=True)
    with pytest.raises(Problem, match="installs it by itself"):
        api.install("unsloth")
    found = next(t for t in api.tools() if t["id"] == "unsloth")
    assert found["label"] == "Exports a job" and not found["installable"] and "NVIDIA" in found["runs"]["sft"]["why"]
    with pytest.raises(Problem, match="NVIDIA"):
        api.create_run(".", "train.jsonl", "practice.jsonl", tool="unsloth", model="some/model", revision=REVISION, model_dir=str(place / "models--some--model/snapshots" / REVISION), device="metal")


@pytest.mark.parametrize(("tool", "card", "said"), [("ms-swift", "old", "ms-swift needs that here. Make this run with TRL"), ("unsloth", "old", "Unsloth needs that here"), ("llamafactory", "none", "PyTorch finds none"), ("llamafactory", "new", None)])
def test_a_card_that_is_too_old(made, steps, tool, card, said):
    """Only TRL jobs change to float16. The others stop before they have done anything."""
    cuda = SimpleNamespace(is_available=lambda: card != "none", is_bf16_supported=lambda including_emulation=True: card == "new")
    steps(made(tool, "sft", *(() if tool == "unsloth" else ("--device", "cuda"))), torch=SimpleNamespace(cuda=cuda))
    if not said:
        assert sys.modules["answer"].card() == {}
        return
    with pytest.raises(SystemExit, match=said):
        sys.modules["answer"].card()


@pytest.mark.parametrize("tool", ["llamafactory", "ms-swift"])
def test_a_mac_trains_on_its_graphics_chip_only(made, ready, ft, monkeypatch, tool):
    """Both tools take the chip whenever there is one, whatever the settings say."""
    ready(tool)
    run = made(tool, "sft", "--device", "cpu").name
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr(tools, "can_run", lambda *a: None)
    assert "without --device cpu" in ft("run", run, fails=True)


@pytest.mark.parametrize(("computer", "method", "first"), [(("Darwin", "arm64", 15), "sft", "mlx-lm"), (("Darwin", "arm64", 14), "sft", "trl"), (("Darwin", "arm64", 15), "dpo", "trl"), (("Linux", "x86_64", 0), "sft", "trl"), (("Linux", "aarch64", 0), "dpo", "trl")])
def test_the_tool_to_start_with_stays_the_same(monkeypatch, place, computer, method, first):
    """More tools in the list must not change which one is chosen for somebody who has none yet."""
    monkeypatch.setenv("BLUEFOLD_HOME", str(place / "empty"))
    monkeypatch.setattr(tools, "computer", lambda: computer)
    monkeypatch.setattr("platform.system", lambda: computer[0])
    assert cli.first_tool(method)["id"] == first


def test_the_window_knows_their_names():
    words = (Path(__file__).parent.parent / "ui/src/lib/words.ts").read_text()
    assert all(f'"{tools.TOOLS[tool]["name"]}"' in words for tool in tools.ADAPTERS)


@pytest.mark.parametrize("tool", OURS)
def test_every_package_is_pinned_with_its_hash(tool):
    names = [x.split("==")[0] for x in tools.lock(tool).read_text().splitlines() if "==" in x and not x.startswith((" ", "#"))]
    asked = [x.split("==") for x in (trainers.HERE / f"locks/{tool}.in").read_text().splitlines() if "==" in x and not x.startswith("#")]
    text = tools.lock(tool).read_text()
    assert len(names) > 50 and text.count("--hash=sha256:") > len(names) and asked
    for name, version in asked:
        assert f"{name.split('[')[0]}=={version}" in text, name
