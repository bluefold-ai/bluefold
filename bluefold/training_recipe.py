"""Generate an offline, data-free LLaMA-Factory bundle for a separate training environment."""

import base64
import io
import json
import math
import re
import zipfile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .engine import Problem
from .engine.api import call

_VERSION = "0.9.5"
_LOSSES = {"dpo": "sigmoid", "ipo": "ipo", "orpo": "orpo", "simpo": "simpo"}
_ADAPTER = {"rank", "alpha", "dropout", "target"}
_PREFERENCE = {"beta", "gamma", "smoothing", "positiveWeight", "negativeWeight"}
_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")


class _Options(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    model: str
    template: Literal["qwen3_nothink", "qwen3", "qwen", "llama3", "llama2", "gemma2", "gemma3", "mistral",
                      "deepseek3", "deepseekr1", "chatml", "default"]
    method: Literal["sft", "dpo", "ipo", "orpo", "simpo", "kto", "rm"] = "sft"
    tuning: Literal["lora", "qlora", "full"] = "lora"
    revision: str = "main"
    devices: int = Field(default=1, ge=1, le=64)
    microBatch: int = Field(default=1, ge=1, le=4096)
    accumulation: int = Field(default=8, ge=1, le=65536)
    epochs: int = Field(default=1, ge=1, le=1000)
    rows: int | None = Field(default=None, ge=1, le=10**12)
    length: int = Field(default=2048, ge=32, le=1048576)
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    scheduler: Literal["cosine", "linear", "constant_with_warmup"] = "cosine"
    warmup: float = Field(default=0.1, ge=0, lt=1)
    learningRate: float | None = Field(default=None, gt=0, le=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    checkpointing: bool = True
    validation: bool = False
    packing: bool = False
    rank: int = Field(default=8, ge=1, le=1024)
    alpha: int | None = Field(default=None, ge=1, le=65536)
    dropout: float = Field(default=0.0, ge=0, lt=1)
    target: Literal["all", "q_proj,v_proj", "q_proj,k_proj,v_proj,o_proj"] = "all"
    beta: float = Field(default=0.1, gt=0, le=100)
    gamma: float = Field(default=0.5, ge=0, le=100)
    smoothing: float = Field(default=0, ge=0, lt=0.5)
    positiveWeight: float = Field(default=1, gt=0, le=100)
    negativeWeight: float = Field(default=1, gt=0, le=100)
    columns: dict[str, str] = Field(default_factory=dict)


def _validated(options):
    try:
        o = _Options.model_validate(options)
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_url=False)[0]
        name = next(iter(issue["loc"]), None)
        if name not in _Options.model_fields:
            raise Problem("Provide only supported recipe options.") from None
        raise Problem(f"Check {name}. {issue['msg']}.") from None
    if (not _REPO.fullmatch(o.model) or ".." in o.model or "--" in o.model
            or any(part.endswith((".", "-", ".git")) for part in o.model.split("/"))):
        raise Problem("Use a Hugging Face model ID in owner/model form.")
    if o.revision != "main" and not re.fullmatch(r"[a-f0-9]{40}", o.revision):
        raise Problem("Use main or a full lowercase 40-character model commit.")
    if o.tuning == "full" and _ADAPTER & o.model_fields_set:
        raise Problem("Remove adapter parameters when training all weights.")
    if o.packing and o.method != "sft":
        raise Problem("Sequence packing is available for SFT recipes only.")
    valid = {"beta"} if o.method in _LOSSES or o.method == "kto" else set()
    valid.update({"simpo": {"gamma"}, "kto": {"positiveWeight", "negativeWeight"}, "dpo": {"smoothing"}}.get(o.method, set()))
    if (o.model_fields_set & _PREFERENCE) - valid:
        raise Problem("Remove loss settings that do not belong to this objective.")
    return o


def _dataset(o):
    # Field names are LLaMA-Factory roles. Only the values are user-supplied column names.
    ranking = o.method in _LOSSES or o.method == "rm"
    fields = {"prompt": "Which team handles a duplicate charge?"}
    if ranking:
        fields.update(chosen="Billing", rejected="Shipping")
    else:
        fields.update(response="Billing")
        if o.method == "kto":
            fields.update(kto_tag=True)
    if o.columns.keys() - fields.keys():
        raise Problem("The dataset columns do not match the training objective.")
    columns = {role: o.columns.get(role, role) for role in fields}
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,95}", value) for value in columns.values()):
        raise Problem("Use simple column names containing letters, numbers and underscores.")
    if len(set(columns.values())) != len(fields):
        raise Problem("Each dataset role needs a different column.")
    parts = ["train", "validation"] if o.validation else ["train"]
    info = {"loopomi_" + part: dict(file_name=part + ".jsonl", formatting="alpaca", ranking=ranking, columns=columns)
            for part in parts}
    example = {columns[key]: value for key, value in fields.items()}
    return info, example


def _settings(o):
    rate = o.learningRate or (1e-4 if o.method == "sft" and o.tuning != "full" else 5e-6)
    settings = dict(
        model_name_or_path=o.model, model_revision=o.revision, trust_remote_code=False,
        stage="dpo" if o.method in _LOSSES else o.method, do_train=True,
        finetuning_type="full" if o.tuning == "full" else "lora",
        dataset_dir=".", dataset="loopomi_train", template=o.template, cutoff_len=o.length,
        output_dir=f"outputs/{o.method}-{o.tuning}", overwrite_output_dir=False,
        report_to="none", logging_steps=1, save_strategy="epoch", seed=o.seed,
        per_device_train_batch_size=o.microBatch, gradient_accumulation_steps=o.accumulation,
        learning_rate=rate, num_train_epochs=o.epochs, lr_scheduler_type=o.scheduler, warmup_ratio=o.warmup,
        bf16=o.precision == "bf16", fp16=o.precision == "fp16", disable_gradient_checkpointing=not o.checkpointing,
    )
    if o.method == "sft":
        settings.update(packing=o.packing)
    if o.method in _LOSSES:
        settings.update(pref_loss=_LOSSES[o.method], pref_beta=o.beta)
    if o.method == "dpo":
        settings.update(dpo_label_smoothing=o.smoothing)
    if o.method == "simpo":
        settings.update(simpo_gamma=o.gamma)
    if o.method == "kto":
        settings.update(pref_beta=o.beta, kto_chosen_weight=o.positiveWeight, kto_rejected_weight=o.negativeWeight)
    if o.tuning != "full":
        settings.update(lora_rank=o.rank, lora_alpha=o.alpha or 2 * o.rank, lora_target=o.target, lora_dropout=o.dropout)
    if o.tuning == "qlora":
        settings.update(quantization_bit=4, quantization_method="bnb", quantization_type="nf4",
                        double_quantization=True, upcast_layernorm=True)
    if o.validation:
        settings.update(eval_dataset="loopomi_validation", do_eval=True, eval_strategy="epoch", per_device_eval_batch_size=1)
    return settings


def _guidance(o):
    notes = ["Check that the chat template, context window and precision match the model and GPU."]
    if o.revision == "main":
        notes.append("The model revision can change. Pin a commit to reproduce this run.")
    if o.tuning == "qlora":
        notes.append("QLoRA requires a compatible bitsandbytes installation and GPU for 4-bit NF4.")
    if o.tuning == "full":
        notes.append("Full tuning updates all weights. Budget for gradients and optimizer state on each device.")
    if o.devices > 1:
        notes.append("Single-node data parallel training replicates the model. GPU memory is not pooled.")
    if o.method == "kto":
        notes.append("Include both desirable and undesirable examples with JSON boolean labels.")
    if o.method in ("dpo", "ipo", "kto"):
        notes.append("This objective uses reference scores. Include the reference forward pass in your compute budget.")
    if o.method == "rm":
        notes.append("This trains a reward model for ranking responses. It does not train a chat policy.")
    if o.packing:
        notes.append("Packed examples can attend across boundaries. Update counts depend on tokenized lengths.")
    return notes


def _zip(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, content in files.items():
            archive.writestr(zipfile.ZipInfo(name), content.encode(), compress_type=zipfile.ZIP_DEFLATED)
    return base64.b64encode(stream.getvalue()).decode("ascii")


@call
def training_recipe(options):
    """Return a deterministic, data-free LLaMA-Factory 0.9.5 recipe. No paths are read and no process runs."""
    o = _validated(options)
    catalog, example = _dataset(o)
    config = _settings(o)
    notes = _guidance(o)
    batch = o.devices * o.microBatch * o.accumulation
    updates = math.ceil(o.rows / batch) * o.epochs if o.rows and not o.packing else None
    devices = ",".join(map(str, range(o.devices)))
    command = f"CUDA_VISIBLE_DEVICES={devices} NPROC_PER_NODE={o.devices} llamafactory-cli train train.json"
    data = "train.jsonl and validation.jsonl" if o.validation else "train.jsonl"
    steps = [
        f"Loopomi {o.method.upper()} recipe for LLaMA-Factory {_VERSION}",
        f"Use a separate Linux CUDA environment with llamafactory=={_VERSION} and compatible PyTorch drivers.",
        "Unpack in a fresh directory. Reusing an output directory can resume an existing checkpoint.",
        f"Supply {data} beside dataset_info.json. Use one JSON object per line as shown in schema.example.jsonl.",
        "The example is synthetic. No project data, trained weights or credentials are included.",
        "Use separate validation questions. Reserve final test examples for independent verification.",
        *notes,
        f"Nominal batch size per update is {batch} across {o.devices} GPU(s). Adjust device IDs for your host.",
        "Review train.json. From the extracted directory run the following command to start the external job.",
        command,
        f"After launch, use Watch in Loopomi to inspect logs in {config['output_dir']}.",
        f"https://github.com/hiyouga/LlamaFactory/tree/v{_VERSION}/examples",
    ]

    def formatted(value):
        return json.dumps(value, indent=2, allow_nan=False) + "\n"

    files = {"train.json": formatted(config), "dataset_info.json": formatted(catalog),
             "schema.example.jsonl": json.dumps(example) + "\n", "README.md": "\n\n".join(steps) + "\n"}
    return dict(version=_VERSION, files=files, archive=_zip(files), filename=f"loopomi-{o.method}-{o.tuning}.zip",
                command=command, batch=batch, updates=updates, warnings=notes, data=data)
