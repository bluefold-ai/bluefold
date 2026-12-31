"""Trace literal launch and recipe settings to source locations, without retaining code."""

import ast
import json
import re
import shlex
from pathlib import PurePosixPath

import yaml

from . import inference_engine as serving
from . import training_discovery as training

# Descriptions refer to the declared configuration. A scan cannot establish runtime values.
_HINTS = {
    "tensorParallel": ("Tensor parallel", "Splits model tensors across {} parallel ranks."),
    "pipelineParallel": ("Pipeline parallel", "Partitions the model into {} pipeline stages."),
    "maxSequences": ("Max sequences", "Limits the scheduler to {} concurrent sequences."),
    "maxBatchedTokens": ("Batched tokens", "Budgets up to {} tokens per scheduler iteration across requests."),
    "maxPrefillTokens": ("Prefill tokens", "Caps a prefill batch at {} input tokens."),
    "maxModelLen": ("Context length", "Sets a context limit of {} tokens per sequence."),
    "blockSize": ("Block size", "Groups {} tokens into each KV cache block."),
    "kvCacheDtype": ("KV cache dtype", "Requests {} storage for cached attention keys and values."),
    "prefixCaching": ("Prefix caching", "Reuse of cached token prefixes is {}."),
    "dtype": ("Precision", "Requests {} precision for the engine. The KV cache can use a different format."),
    "quantization": ("Quantization", "Selects {} quantization for model weights."),
    "learningRate": ("Learning rate", "Sets the configured learning rate to {} before scheduling."),
    "batch": ("Batch per device", "Supplies {} examples per device per training microbatch."),
    "loraR": ("LoRA rank", "Uses rank {} for the low-rank adapter matrices."),
    "loraAlpha": ("LoRA alpha", "Sets the adapter scaling numerator to {}. The resulting scale also depends on rank."),
    "maxSteps": ("Max steps", "Limits training to {} optimizer steps."),
    "epochs": ("Epochs", "Requests {} passes over the training set, subject to step limits."),
    "maxLength": ("Training context", "Sets the training sequence limit to {} tokens. Check longer examples for truncation."),
    "evalEvery": ("Evaluation interval", "Sets a step-based evaluation interval of {} when step evaluation is enabled."),
    "accumulation": ("Gradient accumulation", "Accumulates {} microbatches per optimizer update."),
    "gpuMemoryUtilization": ("GPU memory fraction", "Targets {:.1%} of GPU memory for the serving engine."),
    "chunkedPrefill": ("Chunked prefill", "Processing long prompts in chunks is {}."),
    "enforceEager": ("Eager execution", "Forcing eager execution is {}."),
    "attentionBackend": ("Attention backend", "Requests the {} attention implementation."),
}
_SINGLE = {
    "tensorParallel": "Uses one tensor-parallel rank, so this setting does not shard tensors across ranks.",
    "pipelineParallel": "Keeps the model in one pipeline stage.",
    "maxSequences": "Schedules at most one sequence at a time.",
    "batch": "Feeds one example per device per microbatch.",
    "epochs": "Requests one pass over the training set, subject to step limits.",
    "accumulation": "Updates after each microbatch.",
}
_METHODS = {
    "SFT": "Learns from target responses in labeled examples.",
    "DPO": "Uses chosen and rejected responses to optimize preference directly.",
    "PPO": "Uses rewards and a clipped policy objective to update the policy.",
    "GRPO": "Compares rewards among responses sampled for the same prompt.",
    "RM": "Fits a reward model to score candidate responses.",
    "KTO": "Uses desirable and undesirable response labels for preference training.",
    "ORPO": "Combines supervised learning and an odds-ratio preference objective.",
    "RLOO": "Compares each reward with the mean reward of the other samples.",
    "CPO": "Uses contrastive preferences to favor preferred outputs.",
    "IPO": "Targets a preference margin between chosen and rejected outputs.",
}
_TUNING = {
    "LoRA": "Learns low-rank adapter updates on selected layers.",
    "QLoRA": "Trains low-rank adapters over a quantized base model.",
    "Full": "Selects full-parameter fine-tuning.",
    "Freeze": "Restricts updates to a subset of model parameters.",
}


def _setting(component, line, field, value):
    if field == "method":
        label, detail = "Method", _METHODS[value]
    elif field == "tuning":
        label, detail = "Tuning", _TUNING[value]
    else:
        label, template = _HINTS[field]
        if field in {"prefixCaching", "chunkedPrefill", "enforceEager"}:
            value = "enabled" if value else "disabled"
        detail = _SINGLE[field] if value == 1 and field in _SINGLE else template.format(value)
    return dict(kind="setting", label=label, component=component, value=str(value), line=line, detail=detail)


def _normalized(component, fields, *, inference):
    for key, value, line in fields:
        if inference:
            if key == "gpu_memory_utilization" and component not in {"vLLM", "Serving settings"}:
                continue
            for field, normalized in serving._settings({key: value}).items():
                if field in _HINTS:
                    yield _setting(component, line, field, normalized)
        elif key in {"stage", "rl", "rlhf_type", "method"}:
            if (method := training._METHODS.get(training._word(value))) in _METHODS:
                yield _setting(component, line, "method", method)
        elif key in {"finetuning_type", "adapter", "tuner_type", "peft_type"}:
            if (tuning := training._TUNING.get(training._word(value))) in _TUNING:
                yield _setting(component, line, "tuning", tuning)
        else:
            field = "accumulation" if key == "gradient_accumulation_steps" else training._FIELDS.get(key)
            if field in _HINTS and (number := training._number(value, field)):
                yield _setting(component, line, field, number)


def _parameters(component, fields, *, inference):
    # Combine only literal values in the same constructor, command or recipe.
    records = list(_normalized(component, fields, inference=inference))
    first, second = ("Tensor parallel", "Pipeline parallel") if inference else ("Batch per device", "Gradient accumulation")
    widths = {int(r["value"]) for r in records if r["label"] == first}
    counts = {int(r["value"]) for r in records if r["label"] == second}
    if len(widths) == len(counts) == 1:
        width, count = widths.pop(), counts.pop()
        for item in records:
            if item["label"] == second and width * count > 1:
                item["detail"] += (f" With tensor parallel size {width}, this implies {width * count} ranks per replica."
                                   if inference else f" At {width} examples per microbatch, a full update covers {width * count} examples per device.")
    return records


def _python(tree):
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for item in node.names:
                aliases[item.asname or item.name] = (node.module.split(".")[0], item.name)
        elif isinstance(node, ast.Import):
            for item in node.names:
                module = item.name.split(".")[0]
                aliases[item.asname or module] = (module, None)
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        fn = call.func
        if isinstance(fn, ast.Name):
            module, name = aliases.get(fn.id, (None, None))
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            module, _ = aliases.get(fn.value.id, (None, None))
            name = fn.attr
        else:
            continue
        fields = []
        for kw in call.keywords:
            if kw.arg and isinstance(kw.value, ast.Constant):
                fields.append((kw.arg, kw.value.value, kw.lineno))
            elif (kw.arg == "dtype" and isinstance(kw.value, ast.Attribute) and isinstance(kw.value.value, ast.Name)
                  and aliases.get(kw.value.value.id) == ("torch", None)):
                fields.append((kw.arg, kw.value.attr, kw.lineno))
        if module == "vllm" and name in {"LLM", "EngineArgs", "AsyncEngineArgs"}:
            yield from _parameters("vLLM", fields, inference=True)
        elif module == "sglang" and name in {"Engine", "ServerArgs"}:
            yield from _parameters("SGLang", fields, inference=True)
        elif module == "peft" and name == "LoraConfig":
            yield _setting("PEFT", call.lineno, "tuning", "LoRA")
            fields = [("lora_r" if k == "r" else k, v, n) for k, v, n in fields if k in {"r", "lora_alpha"}]
            yield from _parameters("PEFT", fields, inference=False)
        elif module == "trl" and (match := re.fullmatch(r"([A-Z]+|Reward)(Trainer|Config)", name or "")):
            method = "RM" if match[1] == "Reward" else training._METHODS.get(match[1].lower())
            if method in _METHODS:
                yield _setting("TRL", call.lineno, "method", method)
                yield from _parameters("TRL", fields, inference=False)
        elif module == "transformers" and name in {"TrainingArguments", "Seq2SeqTrainingArguments", "Trainer", "Seq2SeqTrainer"}:
            yield from _parameters("Transformers", fields, inference=False)


def _command(tokens):
    # Use the same command recognizer as the overview, on this command alone.
    from .project_scan_signals import Source
    from .project_scan_signals import _command as detect

    if not tokens or tokens[0][0] in {"echo", "printf"}:
        return
    words = [word for word, _ in tokens]
    if "install" in words:
        return
    src = Source("launch.sh")
    detect(src, words, set())
    targets = [(kind, name) for kind, name in src.signals if kind in {"training", "inference"}]
    if len(targets) != 1:
        return
    kind, name = targets[0]
    fields = []
    for i, (word, line) in enumerate(tokens):
        if word == "trl" and i + 1 < len(tokens):
            fields.append(("method", *tokens[i + 1]))
        if not word.startswith("--") and word not in {"-tp", "-pp"}:
            continue
        key, eq, value = word.lstrip("-").partition("=")
        key = {"tp": "tp_size", "pp": "pp_size"}.get(key, key.replace("-", "_"))
        if not eq:
            value = words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith("-") else True
        fields.append((key, value, line))
    yield from _parameters(name, fields, inference=kind == "inference")


def _launch(text):
    tokens = []
    length = 0
    for line, raw in enumerate(text.splitlines(), 1):
        length += len(raw)
        continuation = raw.endswith("\\")
        if length > 16_384:
            tokens.clear()
            if not continuation:
                length = 0
            continue
        if not continuation:
            length = 0
        raw = raw.removesuffix("\\")
        if re.match(r"^(?:CMD|ENTRYPOINT)\s+\[", raw):
            try:
                parts = json.loads(raw.split(None, 1)[1])
            except ValueError:
                tokens.clear()
                continue
            if not isinstance(parts, list) or not all(isinstance(w, str) for w in parts):
                continue
        else:
            try:
                lexer = shlex.shlex(raw, posix=True, punctuation_chars=";&|")
                lexer.whitespace_split = True
                parts = list(lexer)
            except ValueError:
                tokens.clear()
                continue
        for word in parts:
            if word in {";", "&&", "||", "|", "&"}:
                yield from _command(tokens)
                tokens.clear()
            else:
                tokens.append((word, line))
        if not continuation:
            yield from _command(tokens)
            tokens.clear()


def _mapping(node):
    if not isinstance(node, yaml.MappingNode):
        return {}
    return training._unique((key.value.replace("-", "_"), value) for key, value in node.value if isinstance(key, yaml.ScalarNode))


def _fields(nodes):
    return [(key, value.value, value.start_mark.line + 1) for key, value in nodes.items() if isinstance(value, yaml.ScalarNode)]


def _compose(service, text):
    from .project_scan_signals import _IMAGES

    command = service.get("command")
    image = service.get("image")
    tokens = []
    if isinstance(image, yaml.ScalarNode) and (engine := _IMAGES.get(image.value.partition(":")[0])):
        tokens.append((engine, image.start_mark.line + 1))
    if isinstance(command, yaml.SequenceNode):
        if not all(isinstance(n, yaml.ScalarNode) for n in command.value):
            return
        tokens.extend((n.value, n.start_mark.line + 1) for n in command.value)
    elif isinstance(command, yaml.ScalarNode) and len(command.value) <= 16_384:
        line = command.start_mark.line + 1
        words = shlex.split(command.value)
        if command.style in {">", "|"}:
            raw = text[command.start_mark.index:command.end_mark.index]
            located = [(w, n) for n, row in enumerate(raw.splitlines()[1:], line + 1) for w in shlex.split(row)]
            if words != [w for w, _ in located]:
                return
            tokens.extend(located)
        elif command.end_mark.line == command.start_mark.line:
            tokens.extend((w, line) for w in words)
    yield from _command(tokens)


def _config(text, signals):
    # Restrict lookups to known configuration sections. Ignore arbitrary nested text.
    root = _mapping(yaml.compose(text, Loader=training._RecipeLoader))
    fields = _fields(root)
    engines = {name.lower(): name for kind, name in signals if kind == "inference"}
    targets = {engines[v.lower()] for k, v, _ in fields if k in {"framework", "engine", "backend", "server"} and v.lower() in engines}
    if not targets and "serving settings" in engines:
        targets.add(engines["serving settings"])
    for target in sorted(targets):
        yield from _parameters(target, fields, inference=True)
    for name in ("vllm", "sglang"):
        if name in engines:
            yield from _parameters(engines[name], _fields(_mapping(root.get(name))), inference=True)
    if any(k == "peft_type" and v.lower() == "lora" for k, v, _ in fields):
        fields = [("lora_r" if k == "r" else k, v, n) for k, v, n in fields]
    for section in ("training", "training_args"):
        fields.extend((k, v, n) for k, v, n in _fields(_mapping(root.get(section))) if k in training._FIELDS or k == "gradient_accumulation_steps")
    for (kind, name), (relation, _) in signals.items():
        if kind == "training" and relation == "configures":
            yield from _parameters(name, fields, inference=False)
    for service in _mapping(root.get("services")).values():
        try:
            yield from _compose(_mapping(service), text)
        except ValueError:
            continue


def analyze(path: str, text: str, signals: dict, *, tree=None) -> list[dict]:
    """Return at most 32 line-level settings from known components without reading any more files."""
    components = {name for kind, name in signals if kind in {"inference", "training"}}
    if not text or not components:
        return []
    result = []
    file = PurePosixPath(path)
    try:
        if file.suffix.lower() == ".py":
            records = _python(tree if tree is not None else ast.parse(text))
        elif file.suffix.lower() in {".yaml", ".yml", ".json"}:
            records = _config(text, signals)
        elif file.suffix.lower() in {".sh", ".bash", ".zsh"} or file.name == "Makefile" or file.name.startswith("Dockerfile"):
            records = _launch(text)
        else:
            return []
        for item in records:
            if item["component"] in components and item not in result:
                result.append(item)
                if len(result) == 32:
                    break
    except (ValueError, OverflowError, RecursionError, TypeError, SyntaxError, yaml.YAMLError):
        pass
    return sorted(result, key=lambda row: row["line"])
