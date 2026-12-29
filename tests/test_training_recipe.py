"""Contract checks against the LLaMA-Factory 0.9.5 recipe format. No model or GPU required."""

import base64
import io
import json
from zipfile import ZipFile

import pytest

from bluefold import api
from bluefold.engine import Problem

BASE = dict(model="Qwen/Qwen3-4B-Instruct-2507", template="qwen3_nothink")


def unpack(**values):
    result = api.training_recipe(BASE | values)
    files = result["files"]
    return result, json.loads(files["train.json"]), json.loads(files["dataset_info.json"]), json.loads(files["schema.example.jsonl"])


@pytest.mark.parametrize("method,stage,loss", [
    ("sft", "sft", None), ("dpo", "dpo", "sigmoid"), ("orpo", "dpo", "orpo"),
    ("simpo", "dpo", "simpo"), ("ipo", "dpo", "ipo"), ("kto", "kto", None), ("rm", "rm", None),
])
@pytest.mark.parametrize("tuning", ["lora", "qlora", "full"])
def test_training_recipe_archive(method, stage, loss, tuning, tmp_path, monkeypatch):
    workspace = tmp_path / "recipe"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    options = dict(method=method, tuning=tuning, validation=True, revision="c"*40)
    result, config, catalog, example = unpack(**options)
    assert not list(workspace.iterdir())
    assert result["version"] == "0.9.5"
    assert api.training_recipe(BASE | options) == result
    assert result["filename"] == f"loopomi-{method}-{tuning}.zip"
    with ZipFile(io.BytesIO(base64.b64decode(result["archive"], validate=True))) as archive:
        assert set(archive.namelist()) == {"train.json", "dataset_info.json", "README.md", "schema.example.jsonl"}
        assert {name: archive.read(name).decode() for name in archive.namelist()} == result["files"]
    assert "llamafactory==0.9.5" in result["files"]["README.md"]
    assert config["model_name_or_path"] == BASE["model"]
    assert config["model_revision"] == "c"*40
    assert config["stage"] == stage and config.get("pref_loss") == loss
    assert config["finetuning_type"] == ("full" if tuning == "full" else "lora")
    assert ("lora_rank" in config) == (tuning != "full")
    assert ("quantization_bit" in config) == (tuning == "qlora")
    if tuning == "qlora":
        assert (config["quantization_method"], config["quantization_bit"], config["quantization_type"]) == ("bnb", 4, "nf4")
    assert config["report_to"] == "none" and not config["trust_remote_code"] and not config["overwrite_output_dir"]
    assert config["do_eval"] and config["eval_strategy"] == "epoch"
    assert catalog[config["eval_dataset"]]["file_name"] == "validation.jsonl"
    assert catalog[config["dataset"]]["file_name"] == "train.jsonl"
    assert len(catalog) == 2
    for split in catalog.values():
        assert set(split["columns"].values()) == set(example)
        assert split["formatting"] == "alpaca"
        assert split["ranking"] == (stage in ("rm", "dpo"))
    if stage == "kto":
        assert type(example["kto_tag"]) is bool
    elif stage == "sft":
        assert set(example) == {"prompt", "response"}
    else:
        assert set(example) == {"prompt", "chosen", "rejected"}


def test_batch_plan_and_objective_overrides():
    result, config, catalog, example = unpack(
        devices=4, microBatch=3, accumulation=2, epochs=3, rows=49, method="simpo", gamma=1.3,
        precision="fp16", length=512, scheduler="linear", warmup=0.03, checkpointing=False, seed=123,
        beta=1.1, rank=16, dropout=0.2, learningRate=0.00003, columns=dict(prompt="question", chosen="winner", rejected="loser"),
    )
    assert result["command"] == "CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 llamafactory-cli train train.json"
    assert result["batch"] == 24 and result["updates"] == 9
    assert config["fp16"] is True and config["bf16"] is False and config["disable_gradient_checkpointing"]
    assert config["simpo_gamma"] == 1.3 and config["pref_beta"] == 1.1
    assert config["learning_rate"] == 0.00003 and config["lr_scheduler_type"] == "linear"
    assert config["warmup_ratio"] == 0.03 and config["cutoff_len"] == 512 and config["seed"] == 123
    assert config["lora_rank"] == 16 and config["lora_alpha"] == 32 and config["lora_dropout"] == 0.2
    assert list(catalog) == ["loopomi_train"] and "eval_dataset" not in config
    assert set(example) == {"question", "winner", "loser"}
    assert catalog["loopomi_train"]["columns"] == {"prompt": "question", "chosen": "winner", "rejected": "loser"}


def test_optional_objective_controls():
    result, config, *_ = unpack(packing=True, rows=42, precision="fp32")
    assert result["updates"] is None and config["packing"] is True
    assert not config["fp16"] and not config["bf16"]
    assert "pref_beta" not in config
    assert unpack(method="dpo", smoothing=0.2)[1]["dpo_label_smoothing"] == 0.2
    _, kto, *_ = unpack(method="kto", positiveWeight=2, negativeWeight=0.5)
    assert kto["kto_chosen_weight"] == 2 and kto["kto_rejected_weight"] == 0.5


@pytest.mark.parametrize("bad", [
    dict(model="/root/model"), dict(model="owner/../weights"), dict(model="owner/${oc.env:KEY}"),
    dict(model="owner/name\nrun"), dict(template="other"), dict(revision="short"),
    dict(method="grpo"), dict(tuning="full", rank=16), dict(devices=65), dict(microBatch=0),
    dict(accumulation=-1), dict(rows=True), dict(learningRate=0), dict(learningRate=float("nan")),
    dict(dropout=1), dict(rank=0), dict(precision="fp8"), dict(seed=3.2), dict(validation="yes"),
    dict(method="simpo", gamma=-1), dict(method="dpo", smoothing=0.5), dict(method="ipo", smoothing=0.1),
    dict(method="orpo", packing=True), dict(method="rm", beta=0.1), dict(method="sft", gamma=0.5),
    dict(method="kto", positiveWeight=0), dict(columns=dict(response="prompt")),
    dict(columns=dict(chosen="target")), dict(columns=dict(prompt="${oc.env:KEY}")), dict(command="other"),
])
def test_reject_invalid_or_unrelated_options(bad):
    with pytest.raises(Problem):
        unpack(**bad)
