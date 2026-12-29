"""The tools we know: installing them, and writing a job for the three we support.

Only a tool's own command line and config file are used. Nothing here imports a tool.
"""

import contextlib
import os
import platform
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from .. import platforms
from . import Problem, catalog, tasks
from .files import disk_size, home, human, now, read_json, sha, write_json
from .models import existing

HERE = Path(__file__).parent
PYTHON = "3.12"

RUNS = "Runs, tested"
EXPORTS = "Exports a job"
READS = "Reads its results"
LISTED = "Listed only"

TOOLS = {
    # https://github.com/huggingface/trl/blob/v1.20.0/docs/source/clis.md
    "trl": dict(
        name="TRL", version="1.20.0", label=RUNS, methods=["sft", "dpo"], macos=14, linux=True,
        # Free space to ask for. macOS: measured here. Linux: the packages are 3.3 GB to download, unpacked about three times that.
        space=dict(Darwin=1_600_000_000, Linux=13_000_000_000), license="Apache-2.0",
        link="https://github.com/huggingface/trl/tree/v1.20.0", hardware="NVIDIA, Apple silicon; a processor is enough for very small models",
        tested="SFT and DPO with LoRA on the graphics chip of an M4 Pro, macOS 15.5, with SmolLM2 135M and a Qwen3 model of 0.6B. Nothing larger than 0.6B has been tried. SmolLM2 135M also on the processor",
    ),
    # https://github.com/axolotl-ai-cloud/axolotl/tree/v0.22.0
    "axolotl": dict(
        space=dict(Darwin=3_000_000_000, Linux=15_000_000_000),
        name="Axolotl", version="0.22.0", label=EXPORTS, methods=["sft"], license="Apache-2.0",
        link="https://github.com/axolotl-ai-cloud/axolotl/tree/v0.22.0",
        # README.md (requirements) and docs/mac.qmd at v0.22.0
        hardware="made for NVIDIA and AMD cards, only partly usable on a Mac, not tested by us",
    ),
    # https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/README.md
    "llamafactory": dict(
        name="LlamaFactory", version="0.9.5", label=READS, methods=["sft", "dpo", "kto", "ppo", "reward"], license="Apache-2.0",
        link="https://github.com/hiyouga/LlamaFactory/tree/v0.9.5", hardware="NVIDIA, AMD, Ascend",
    ),
    # https://github.com/modelscope/ms-swift/blob/v4.6.2/README.md
    "ms-swift": dict(
        name="ms-swift", version="4.6.2", label=READS, methods=["sft", "dpo", "kto", "grpo", "reward"], license="Apache-2.0",
        link="https://github.com/modelscope/ms-swift/tree/v4.6.2", hardware="NVIDIA, AMD, Ascend, Apple silicon",
    ),
    # https://github.com/Gradiated/grad/blob/v0.9.1/README.md
    "grad": dict(
        name="Grad", version="0.9.1", label=READS, methods=["sft"], license="MIT",
        link="https://github.com/Gradiated/grad/tree/v0.9.1", hardware="NVIDIA, Apple silicon",
    ),
    # https://pypi.org/project/unsloth/2026.12.15/
    # Licence: https://github.com/unslothai/unsloth#license
    "unsloth": dict(
        name="Unsloth", version="2026.12.15", label=LISTED, methods=["sft", "dpo", "grpo"], license="Apache-2.0, its app AGPL-3.0",
        link="https://github.com/unslothai/unsloth", hardware="NVIDIA, AMD, Intel, Mac, processor",
    ),
    # https://github.com/verl-project/verl/tree/v0.10.0/examples (sft, ppo_trainer, grpo_trainer)
    "verl": dict(
        name="verl", version="0.10.0", label=LISTED, methods=["sft", "ppo", "grpo"], license="Apache-2.0",
        link="https://github.com/verl-project/verl/tree/v0.10.0", hardware="NVIDIA, AMD, Ascend, Intel",
    ),
    # https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md
    "mlx-lm": dict(
        name="MLX-LM", version="0.32.2", label=RUNS, methods=["sft"], license="MIT",
        # The files of mlx-metal 0.33.0 are for macOS 15 and later: https://pypi.org/project/mlx-metal/0.33.0/#files
        macos=15, linux=False, space=dict(Darwin=1_000_000_000),
        link="https://github.com/ml-explore/mlx-lm/tree/v0.32.2", hardware="Apple silicon",
        differs="The same settings do not give the same model in two tools. MLX-LM learned less than TRL from the same settings in our tests.",
        tested="SFT with LoRA, SmolLM2 135M and a Qwen3 model of 0.6B, on the graphics chip of an M4 Pro, macOS 15.5",
    ),
}


WHAT = {
    "trl": "Trains a model on your own examples or preferences. From Hugging Face.",
    "axolotl": "Trains many kinds of models from one config file.",
    "llamafactory": "Trains many kinds of models, from the command line or a web page.",
    "ms-swift": "Trains and serves language and image models. From ModelScope.",
    "grad": "Trains small models for one task on your own data.",
    "unsloth": "Trains and runs models on your own computer, with a desktop app.",
    "verl": "Trains large models with feedback, spread over many graphics cards.",
    "mlx-lm": "Trains and runs models on a Mac with Apple silicon.",
}
TOOLS = {k: dict(v, kind="train", what=WHAT[k]) for k, v in TOOLS.items()} | catalog.entries(READS, LISTED)


def folder(tool, version=None):
    return home() / "tools" / f"{tool}-{version or TOOLS[tool]['version']}"


def lock(tool):
    return ADAPTERS.get(tool, {}).get("lock") or HERE / "locks" / f"{tool}.lock"


def known(tool):
    if tool not in TOOLS:
        raise Problem(f"Unknown tool. Choose from: {', '.join(TOOLS)}", "not_found")
    return TOOLS[tool]


def installed(tool=None):
    """Every finished install, also of older versions. installed.json is written last, so a cut-off install has none."""
    result = []
    for file in sorted((home() / "tools").glob("[!.]*/installed.json")):
        with contextlib.suppress(ValueError, KeyError):
            mark = read_json(file)
            name = mark.get("tool") or next(k for k in TOOLS if file.parent.name.startswith(k + "-"))
            if tool in (None, name):
                version = mark.get("version") or file.parent.name[len(name) + 1 :]
                if "size" not in mark:
                    mark["size"] = disk_size(file.parent)
                    write_json(file, mark)
                current = lock(name).is_file() and mark["lock"] == sha(lock(name))
                result.append(dict(tool=name, version=version, folder=str(file.parent), size=mark["size"], current=current, lock=mark["lock"]))
    return result


def find(tool, lock_sha=None):
    """The environment made from exactly this lock file; without one, from the lock this version of Loopomi ships."""
    lock_sha = lock_sha or (sha(lock(tool)) if lock(tool).is_file() else None)
    return next((Path(i["folder"]) for i in installed(tool) if i["lock"] == lock_sha), None)


def ready(tool, lock_sha=None):
    return find(tool, lock_sha) is not None


def uv():
    """uv comes with Loopomi as a Python package, so nobody has to install it. https://pypi.org/project/uv/"""
    try:
        from uv import find_uv_bin

        return find_uv_bin()
    except (ImportError, FileNotFoundError):
        if found := shutil.which("uv"):
            return found
    raise Problem("uv is missing. Install Loopomi again", "tool_failed")


def computer():
    """(system, processor, macOS version). Knows an Intel Python on Apple silicon."""
    system, chip = platform.system(), platform.machine()
    if system == "Darwin":
        real = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.optional.arm64"], capture_output=True, text=True).stdout.strip()
        version = subprocess.run(["/usr/bin/sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
        return system, "intel-mode" if real == "1" and chip != "arm64" else chip, int(version.split(".")[0] or 0)
    return system, chip, 0


def can_run(tool, method=None):
    """None if this computer can run it, otherwise one sentence that says why not."""
    info = known(tool)
    name = info["name"]
    if info["label"] == EXPORTS:
        return f"Loopomi makes {name} jobs, but they need a computer with an NVIDIA card"
    if info["label"] != RUNS:
        return f"Loopomi does not run {name}" + (", it only reads its results" if info["label"] == READS else "")
    if method and method not in info["methods"]:
        return f"Loopomi does not run {method} with {name}"
    system, chip, mac = computer()
    if platforms.WINDOWS or system == "Windows":
        return platforms.WINDOWS_TRAINING
    if chip == "intel-mode":
        return "Loopomi was started with a Python for Intel Macs. Start it with one for Apple silicon"
    if system == "Darwin" and (chip != "arm64" or mac < info["macos"]):
        return f"{name} needs a Mac with Apple silicon and macOS {info['macos']} or later"
    if system != "Darwin" and (system != "Linux" or not info["linux"]):
        return f"{name} is made for Macs with Apple silicon" if not info["linux"] else f"{name} does not run on this system"
    if system == "Linux" and chip not in ("x86_64", "aarch64"):
        return f"{name} is not made for this kind of processor"
    return None


def useful(tool):
    """Whether installing it here has a purpose: it trains here, or checks the settings of its jobs."""
    return not platforms.WINDOWS and (TOOLS[tool]["label"] == RUNS or tool == "axolotl")


def needs(tool):
    """Free space to ask for: the packages, and room to unpack them."""
    return TOOLS[tool].get("space", {}).get(platform.system())


def install(tool, job=None):
    """Start installing. With a job folder, the exact version that job was made with."""
    info = known(tool)
    platforms.require_training()
    source, version = lock(tool), info["version"]
    if job and sha(Path(job) / "requirements.lock") != (sha(source) if source.is_file() else None):
        source, version = Path(job) / "requirements.lock", read_json(Path(job) / "job.json")["tool"]["version"]
    if not source.is_file():
        raise Problem(f"Loopomi does not install {info['name']}", "not_supported", link=info["link"])
    if info["label"] == RUNS and (why := can_run(tool)):
        raise Problem(why, "not_supported", link=info["link"])
    if not useful(tool):
        raise Problem(f"Loopomi writes jobs for {info['name']}, and the computer that trains them installs it by itself", "not_supported", link=info["link"])
    want = sha(source)
    target = folder(tool, version)
    if any(Path(i["folder"]) == target and i["lock"] != want for i in installed(tool)):
        target = target.with_name(f"{target.name}-{want[:8]}")  # same version, other packages: next to it
    needed, free = needs(tool) or 0, shutil.disk_usage(existing(home())).free
    if not ready(tool, want) and free < needed:
        raise Problem(f"Not enough free space: {info['name']} needs about {human(needed)}, and {human(free)} is free", "no_space")
    return tasks.begin("install", dict(tool=tool, version=version), dict(tool=tool, version=version, source=str(source), target=str(target)), id=f"install-{target.name}", unit="bytes")


UNITS = {"KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}


def work(task, tool, version, source, target):
    """https://docs.astral.sh/uv/pip/environments/ and https://docs.astral.sh/uv/pip/compile/"""
    want = sha(source)
    if found := find(tool, want):
        return result_of(tool, version, found)
    target, sizes, got = Path(target), {}, set()
    downloads = home() / "cache" / task.id
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VIRTUAL_ENV", "PYTHON", "PIP_"))}
    env.update(UV_CACHE_DIR=str(downloads), UV_NO_PROGRESS="1", UV_LINK_MODE="clone" if platform.system() == "Darwin" else "hardlink")

    def line(text):
        # uv names every package over 1 MiB: "Downloading numpy (5.3MiB)", then "Downloaded numpy"
        if m := re.match(r"\s*Downloading (\S+) \(([\d.]+)([KMG]iB)\)", text):
            sizes[m[1]] = int(float(m[2]) * UNITS[m[3]])
        elif m := re.match(r"\s*Downloaded (\S+)", text):
            got.add(m[1])
        elif text.startswith("Prepared"):
            return task.tell("Putting the packages in place", done=sum(sizes.values()))
        left = len(sizes) - len(got)
        if sizes:
            task.tell(f"Downloading {left} package{'s' * (left != 1)}" if left else "Unpacking", done=sum(sizes[k] for k in got if k in sizes), total=sum(sizes.values()))

    try:
        for reason, command in (
            ("Getting ready", ["venv", "--clear", "--python", PYTHON, str(target)]),
            ("Looking up the packages", ["pip", "install", "--require-hashes", "--python", str(target / "bin/python"), "-r", source]),
        ):
            task.tell(reason)
            code, last = task.run([uv(), *command], line, env=env)
            if code:
                raise install_problem(TOOLS[tool]["name"], last)
        task.tell("Measuring its size")
        if sha(source) != want:
            raise Problem("The list of packages changed during the install. Start it again", "changed")
        shutil.copyfile(source, target / "requirements.lock")
        write_json(target / "installed.json", dict(tool=tool, version=version, lock=want, at=now(), size=disk_size(target)))
    except tasks.Cancelled:
        shutil.rmtree(target, ignore_errors=True)
        shutil.rmtree(downloads, ignore_errors=True)
        raise
    except Exception:
        shutil.rmtree(target, ignore_errors=True)  # what was downloaded stays, so the next try carries on
        raise
    shutil.rmtree(downloads, ignore_errors=True)
    return result_of(tool, version, target)


def result_of(tool, version, target):
    return dict(tool=tool, version=version, folder=str(target), size=read_json(Path(target) / "installed.json").get("size"))


def install_problem(name, last):
    """uv's last lines in plain words."""
    text = "\n".join(last)
    if re.search(r"No space left|os error 28|disk quota|os error 69", text, re.I):
        return Problem(f"The disk became full while installing {name}. Make some space and start it again", "no_space", detail=text[-1500:])
    if re.search(r"Hash mismatch", text, re.I):
        return Problem(f"A package of {name} is not the file it should be, so nothing was installed", "wrong_file", detail=text[-1500:])
    if re.search(r"error sending request|dns error|failed to lookup|connect error|timed out|connection (refused|reset|closed)|Could not connect|error decoding response body", text, re.I):
        return Problem(f"{name} could not be downloaded. Check the internet connection and start it again", "no_internet", detail=text[-1500:])
    if re.search(r"no wheels? with a matching|doesn't have a (source distribution or )?wheel|has no wheels|current platform|matching (Python ABI|platform) tag", text, re.I):
        return Problem(f"{name} is not made for this computer", "not_supported", detail=text[-1500:])
    if re.search(r"No interpreter found", text, re.I):
        return Problem(f"Python {PYTHON} could not be found or downloaded. Check the internet connection", "no_internet", detail=text[-1500:])
    return Problem(f"{name} could not be installed", "tool_failed", detail=text[-1500:])


def remove(tool, version=None):
    from .hold import holder

    info = known(tool)
    found = [i for i in installed(tool) if version in (None, i["version"])]
    if version is None and len(found) > 1:
        found = [i for i in found if i["current"]] or found[:1]
    if not found:
        raise Problem(f"{info['name']}{' ' + version if version else ''} is not installed", "not_installed")
    using = holder() or {}
    freed = 0
    for i in found:
        path = Path(i["folder"])
        if using.get("env") == str(path):
            raise Problem(f"{info['name']} is being used by {using['what']}. Try again when that has ended", "busy")
        away = path.with_name(f".removed-{uuid.uuid4().hex[:8]}")
        try:
            os.replace(path, away)  # gone in one step, also if the rest is interrupted
        except FileNotFoundError:
            continue
        freed += i["size"]
    for old in (home() / "tools").glob(".removed-*"):
        shutil.rmtree(old, ignore_errors=True)
    return dict(tool=tool, version=found[0]["version"], freed=freed)


def listing():
    have = installed()
    result = []
    for k, v in TOOLS.items():
        mine = [i for i in have if i["tool"] == k]
        why = {m: can_run(k, m) for m in v["methods"]}
        result.append(dict(
            id=k, **{f: v[f] for f in ("kind", "name", "what", "version", "label", "methods", "license", "link", "hardware")}, tested=v.get("tested"), differs=v.get("differs"), note=v.get("note"),
            installed=any(i["current"] for i in mine), installable=lock(k).is_file() and useful(k) and not (v["label"] == RUNS and can_run(k)),
            size=sum(i["size"] for i in mine), needs=needs(k) if lock(k).is_file() else None,
            versions=[{f: i[f] for f in ("version", "folder", "size", "current")} for i in mine],
            runs={m: dict(canRun=w is None, why=w) for m, w in why.items()},
        ))
    return result


# Every name below is a field of TRL 1.20.0 or Transformers 5.27.0:
#   https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/sft_config.py
#   https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_config.py
#   https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/model_config.py
#   https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py (dataset_*)
#   https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/training_args.py
def trl_config(o):
    cuda = o["device"] == "cuda"
    config = dict(
        model_name_or_path=o["model"],
        model_revision=o["revision"],
        dtype=o["dtype"],
        use_peft=True,
        lora_r=o["loraR"],
        lora_alpha=o["loraAlpha"],
        lora_dropout=0.0,
        lora_target_modules="all-linear",
        dataset_name="data",
        dataset_train_split="train",
        dataset_test_split="validation",
        output_dir="out",
        max_steps=o["maxSteps"],
        per_device_train_batch_size=o["batch"],
        per_device_eval_batch_size=o["batch"],
        gradient_accumulation_steps=1,
        learning_rate=o["learningRate"],
        lr_scheduler_type="linear",
        warmup_steps=0,
        optim="adamw_torch",
        weight_decay=0.0,
        max_grad_norm=1.0,
        max_length=o["maxLength"],
        seed=o["seed"],
        use_cpu=o["device"] == "cpu",
        bf16=cuda,
        activation_checkpointing=o["checkpointing"],
        eval_strategy="steps",
        eval_steps=o["evalEvery"],
        eval_on_start=True,
        logging_strategy="steps",
        logging_steps=1,
        # The default hides a loss that is not a number behind the average of earlier steps.
        logging_nan_inf_filter=False,
        include_num_input_tokens_seen=True,
        save_strategy="no",
        report_to="trackio",
        project="bluefold",
        run_name="run",
        push_to_hub=False,
    )
    if o["method"] == "sft":
        config.update(chat_template_path="chat_template.jinja", packing=False, completion_only_loss=True, loss_type="nll")
    else:
        # DPO has no chat_template_path. It takes the template from the model's folder; see linked() in answer.py.
        config.update(beta=0.1, loss_type="sigmoid")
    return config


def trl_rows(rows, system, method):
    """https://github.com/huggingface/trl/blob/v1.20.0/docs/source/dataset_formats.md"""
    said = lambda text: [{"role": "assistant", "content": text}]  # noqa: E731
    for r in rows:
        prompt = system + [t.model_dump() for t in r.turns]
        if method == "dpo":
            yield {"prompt": prompt, "chosen": said(r.chosen), "rejected": said(r.rejected)}
        else:
            yield {"prompt": prompt, "completion": said(r.response)}


# https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/src/axolotl/utils/schemas/config.py
# https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/docs/dataset-formats/conversation.qmd
def axolotl_config(o):
    def dataset(name):
        return dict(
            path=f"data/{name}.jsonl", ds_type="json", split="train", type="chat_template",
            field_messages="messages", roles_to_train=[], message_field_training="train", train_on_eos="turn",
        )

    return dict(
        base_model=o["model"],
        model_revision=o["revision"],
        adapter="lora",
        lora_r=o["loraR"],
        lora_alpha=o["loraAlpha"],
        lora_dropout=0.0,
        lora_target_linear=True,
        chat_template="jinja",
        chat_template_jinja="chat_template.jinja",
        datasets=[dataset("train")],
        test_datasets=[dataset("validation")],
        dataset_prepared_path="out/prepared",
        output_dir="out",
        sequence_len=o["maxLength"],
        excess_length_strategy="raise",
        sample_packing=False,
        train_on_inputs=False,
        max_steps=o["maxSteps"],
        micro_batch_size=o["batch"],
        eval_batch_size=o["batch"],
        gradient_accumulation_steps=1,
        learning_rate=o["learningRate"],
        lr_scheduler="linear",
        warmup_steps=0,
        optimizer="adamw_torch",
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=o["seed"],
        bf16="auto",
        activation_checkpointing=True,
        eval_steps=o["evalEvery"],
        eval_on_start=True,
        logging_steps=1,
        logging_nan_inf_filter=False,
        include_tokens_per_second=True,
        save_strategy="no",
        use_trackio=True,
        trackio_run_name="run",
    )


def axolotl_rows(rows, system, method):
    """`train` marks the one message to learn, so earlier assistant turns are not trained on (as in TRL)."""
    for r in rows:
        turns = system + [t.model_dump() for t in r.turns]
        yield {
            "messages": [dict(t, train=False) for t in turns] + [{"role": "assistant", "content": r.response, "train": True}]
        }


# Every name below is a key of MLX-LM's config file, with its meaning in the same file or in LORA.md:
#   https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/lora.py (CONFIG_DEFAULTS)
#   https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md
# The optimizer and the schedule are set to the same as for TRL. MLX-LM has no limit on the size of a gradient.
def mlx_config(o):
    return dict(
        # engine.py makes this folder: links to the base model at the pinned revision, with this job's chat template.
        # MLX-LM's config has no setting for a revision or a template.
        model="out/cache/base",
        data="data",
        fine_tune_type="lora",
        num_layers=-1,
        # PEFT multiplies by alpha / r, MLX-LM by scale: mlx_lm/tuner/lora.py
        lora_parameters=dict(rank=o["loraR"], scale=o["loraAlpha"] / o["loraR"], dropout=0.0),
        mask_prompt=True,
        optimizer="adam",
        optimizer_config=dict(adam=dict(bias_correction=True)),
        learning_rate=o["learningRate"],
        # https://ml-explore.github.io/mlx/build/html/python/optimizers/_autosummary/mlx.optimizers.linear_schedule.html
        lr_schedule=dict(name="linear_schedule", arguments=[o["learningRate"], 0.0, o["maxSteps"]]),
        # MLX-LM puts rows of the same length into one batch, always the same ones, and leaves out what does not fill one
        # (iterate_batches in mlx_lm/tuner/trainer.py). One row at a time, added up, makes every step a random mix of all rows.
        # Its steps are then single rows, so every number of steps is times the batch; the schedule counts updates, so it is not.
        batch_size=1,
        grad_accumulation_steps=o["batch"],
        iters=o["maxSteps"] * o["batch"],
        max_seq_length=o["maxLength"],
        steps_per_report=o["batch"],
        # The practice loss is measured by engine.py on these saved steps, not by MLX-LM. See engine.py.
        save_every=o["evalEvery"] * o["batch"],
        adapter_path="out",
        seed=o["seed"],
    )


def mlx_rows(rows, system, method):
    """https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md#data (chat). Only the last message is learned."""
    for r in rows:
        yield {"messages": system + [t.model_dump() for t in r.turns] + [{"role": "assistant", "content": r.response}]}


# config, rows; training command; text that marks the training process in `ps`; the trained model's file; what loads it
ADAPTERS = {
    # https://github.com/huggingface/trl/blob/v1.20.0/trl/cli/commands/training.py starts trl/scripts/<method>.py
    "trl": dict(config=trl_config, rows=trl_rows, command='"$ENV/bin/trl" {method} --config config.yaml',
                marker="trl/scripts/{method}.py", adapter="adapter_model.safetensors", engine="engine_trl.py"),
    # https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/src/axolotl/cli/main.py
    "axolotl": dict(config=axolotl_config, rows=axolotl_rows, command='"$ENV/bin/axolotl" train config.yaml',
                    marker="axolotl.cli.train", adapter="adapter_model.safetensors", engine="engine_trl.py"),
    # https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md#fine-tune
    "mlx-lm": dict(config=mlx_config, rows=mlx_rows,
                   command='"$ENV/bin/python" engine.py before && "$ENV/bin/mlx_lm.lora" --config config.yaml --train | "$ENV/bin/python" engine.py record && "$ENV/bin/python" engine.py after',
                   marker="mlx_lm.lora --config", adapter="adapters.safetensors", engine="engine_mlx.py"),
}

# Axolotl's own config classes, as they would judge the file on a computer with one NVIDIA card.
# https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/src/axolotl/utils/config/__init__.py
AXOLOTL_CHECK = """
import json, sys, yaml
from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas.config import AxolotlInputConfig
raw = yaml.safe_load(open(sys.argv[1]))
fields = AxolotlInputConfig.model_fields
unknown = sorted(set(raw) - set(fields) - {f.alias for f in fields.values()})
if unknown:
    sys.exit("Unknown settings: " + ", ".join(unknown))
done = validate_config(DictDefault(raw),
    capabilities={"bf16": True, "fp8": False, "tf32": True, "n_gpu": 1, "compute_capability": "sm_90"},
    env_capabilities={"torch_version": __import__("torch").__version__.split("+")[0]})
if done.revision_of_model != raw["model_revision"]:
    sys.exit("The model revision was lost")
print("accepted")
"""


def check_config(tool, folder_):
    """(label, detail). Never says tested: nothing is trained here."""
    if tool != "axolotl":
        return "checked when it runs", None
    if not ready(tool):
        return "not checked", "Install Axolotl to check it: loopomi tools install axolotl"
    done = subprocess.run(
        [str(find(tool) / "bin/python"), "-c", AXOLOTL_CHECK, "config.yaml"],
        cwd=folder_, capture_output=True, text=True, env=clean_env(), timeout=300,
    )
    if done.returncode == 0 and done.stdout.strip().endswith("accepted"):
        return "config accepted by Axolotl, not run", "Checked with Axolotl's own config classes, assuming one NVIDIA card."
    raise Problem("Axolotl refused the config", detail=(done.stderr or done.stdout)[-1500:])


def clean_env(**extra):
    """Only what a run needs. Keys, tokens and settings that could send data elsewhere are left out."""
    keep = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "SHELL", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1", AXOLOTL_DO_NOT_TRACK="1", GRADIO_ANALYTICS_ENABLED="False",
        HF_HUB_CACHE=str(home() / "models"),
    )
    env.update(extra)
    return env


# Loopomi's own tools. They are added here, so that every process of the engine knows them.
from .. import trainers  # noqa: E402

trainers.add(TOOLS, ADAPTERS)
