"""Static architecture evidence. Return known labels and settings, never code fragments."""

import ast
import json
import re
import shlex
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import yaml

from . import agent_discovery as agents
from . import inference_engine as serving
from . import project_javascript, project_parameters, project_python
from . import project_sources_ssh as reader
from . import training_discovery as training

LANGUAGES = {
    **agents._LANGUAGE, ".cts": "TypeScript", ".cu": "CUDA", ".cuh": "CUDA", ".cpp": "C++",
    ".cc": "C++", ".hpp": "C++", ".c": "C", ".h": "C", ".rs": "Rust", ".go": "Go",
    ".java": "Java", ".kt": "Kotlin", ".rb": "Ruby", ".swift": "Swift", ".cs": "C#",
    ".scala": "Scala", ".sql": "SQL", ".php": "PHP", ".vue": "Vue", ".svelte": "Svelte", ".pyi": "Python",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell",
}
_SERVING = {
    "vLLM": ("vllm",), "SGLang": ("sglang",), "Ollama": ("ollama",), "TGI": ("text-generation", "text-generation-inference"),
    "llama.cpp": ("llama-cpp-python", "llama.cpp"), "Triton Server": ("tritonclient", "tritonserver"),
    "TensorRT-LLM": ("tensorrt-llm", "tensorrt_llm"), "MLX LM": ("mlx-lm",),
}
_IMAGES = {
    "vllm/vllm-openai": "vllm", "lmsysorg/sglang": "sglang",
    "ghcr.io/huggingface/text-generation-inference": "text-generation-launcher",
}
_TRAINING = {
    "TRL": ("trl",), "LlamaFactory": ("llamafactory",), "Axolotl": ("axolotl",), "Unsloth": ("unsloth",),
    "PEFT": ("peft",), "verl": ("verl",), "OpenRLHF": ("openrlhf",), "ms-swift": ("ms-swift",),
}
_INFRA = {
    "PyTorch": ("torch",), "DeepSpeed": ("deepspeed",), "Accelerate": ("accelerate",),
    "Ray": ("ray",), "Triton kernels": ("triton",), "CUDA": ("cupy", "cuda", "nvidia-cuda-"),
}
# Names for the page header and an agent review. They add no component to the map.
STACK = {
    "Express": ("express",), "Fastify": ("fastify",), "Koa": ("koa",), "NestJS": ("@nestjs/core",), "Next.js": ("next",),
    "FastAPI": ("fastapi",), "Flask": ("flask",), "Django": ("django",), "Streamlit": ("streamlit",), "Gradio": ("gradio",),
    "React": ("react",), "Vue": ("vue",), "Svelte": ("svelte",), "Angular": ("@angular/core",),
    "SQLite": ("sqlite3", "better-sqlite3", "aiosqlite"), "PostgreSQL": ("pg", "psycopg", "psycopg2", "psycopg2-binary", "asyncpg"),
    "MySQL": ("mysql", "mysql2", "pymysql"), "MongoDB": ("mongodb", "mongoose", "pymongo"), "Redis": ("redis", "ioredis"),
    "Prisma": ("prisma", "@prisma/client"), "SQLAlchemy": ("sqlalchemy",), "Celery": ("celery",), "BullMQ": ("bullmq",),
}
_SETTINGS = {
    "learningRate": "Learning rate", "batch": "Batch per device", "loraR": "LoRA rank", "loraAlpha": "LoRA alpha",
    "maxSteps": "Max steps", "epochs": "Epochs", "maxLength": "Training context", "evalEvery": "Evaluation interval",
    "tensorParallel": "Tensor parallel", "pipelineParallel": "Pipeline parallel", "maxSequences": "Max sequences",
    "maxBatchedTokens": "Batched tokens", "maxPrefillTokens": "Prefill tokens", "maxModelLen": "Context length",
    "blockSize": "Block size", "kvCacheDtype": "KV cache dtype", "prefixCaching": "Prefix caching", "dtype": "Precision",
    "gpuMemoryUtilization": "GPU memory fraction", "chunkedPrefill": "Chunked prefill",
    "enforceEager": "Eager execution", "attentionBackend": "Attention backend",
    "quantization": "Quantization", "method": "Method", "tuning": "Tuning",
}
_MODEL = re.compile(r"(?:^|[/_-])(qwen|llama|mistral|mixtral|gemma|deepseek|phi|gpt|claude|gemini|falcon|bert)(?=\d|[-_.:/]|$)", re.I)
_FAMILY = {s.lower(): s for s in "Qwen Llama Mistral Mixtral Gemma DeepSeek Phi GPT Claude Gemini Falcon BERT".split()}


@dataclass
class Source:
    path: str
    language: str = ""
    main: bool = False
    recipe: bool = False
    lines: int = 0
    refs: set = field(default_factory=set)
    starts: set = field(default_factory=set)
    stack: set = field(default_factory=set)
    events: list = field(default_factory=list)
    signals: dict = field(default_factory=dict)

    def signal(self, kind, label, relation, **facts):
        previous = self.signals.get((kind, label))
        values = previous[1] if previous else defaultdict(set)
        for name, value in facts.items():
            if value is not None:
                values[name].add(str(value))
        self.signals[kind, label] = relation, values

    def dependencies(self, packages, relation):
        self.stack.update(agents._matches(packages, STACK))
        for kind, matches in (
            ("agent", agents._FRAMEWORKS), ("evidence", agents._TELEMETRY),
            ("inference", _SERVING), ("training", _TRAINING), ("infra", _INFRA),
            ("model", {"Transformers": ("transformers",)}),
        ):
            for name in agents._matches(packages, matches):
                self.signal(kind, name, relation)

    def model(self, value):
        if isinstance(value, str) and (match := _MODEL.search(value)):
            # Keep only the public family and an explicitly named parameter scale.
            scale = re.search(r"(?i)(?:^|[-_/])(\d{1,4}(?:\.\d{1,2})?[bm])(?=[-_.:/]|$)", value)
            self.signal("model", _FAMILY[match[1].lower()], "references",
                        **{"Named size": scale[1].upper() if scale else None})

    def server(self, name, args, relation):
        settings = serving._settings(args)
        self.signal("inference", name, relation, **{_SETTINGS[k]: v for k, v in settings.items() if k in _SETTINGS})

    def training(self, facts):
        if not facts:
            return
        self.recipe = True
        if "Adapter configuration" in facts.get("signals", ()) and "QLoRA" not in facts.get("tuning", ()):
            facts["tuning"].add("LoRA")
        frameworks = facts.get("framework") or {"Training recipe"}
        for name in sorted(frameworks):
            self.signal("training", name, "configures")
            for key, values in facts.items():
                label = _SETTINGS.get(key)
                if label:
                    for value in values:
                        self.signal("training", name, "configures", **{label: value})

    def reference(self, module, known):
        path = PurePosixPath(self.path)
        if path.suffix != ".py":
            if not module.startswith("."):
                return False
            base = list(path.parts[:-1])
            for part in module.split("/"):
                if part == "..":
                    if not base:
                        return False
                    base.pop()
                elif part != ".":
                    base.append(part)
            stem = "/".join(base)
            candidates = [stem] + [stem + tail + ext for tail in ("", "/index") for ext in agents._LANGUAGE if ext != ".py"]
        else:
            dots = len(module) - len(module.lstrip("."))
            if dots > len(path.parts):
                return False
            roots = ["/".join(path.parts[:-dots])] if dots else ["", "src", str(path.parent)]
            candidates = [str(PurePosixPath(root) / (module[dots:].replace(".", "/") + ext))
                          for root in roots for ext in (".py", "/__init__.py")]
        for name in candidates:
            if name in known:
                if name != self.path:
                    self.refs.add(name)
                return True
        return False


def _models(src, args):
    for key in ("model", "model_id", "model_name", "model_name_or_path", "model_path", "model_type", "base_model", "pretrained_model_name_or_path"):
        src.model(args.get(key))


def _python(src, text, known):
    tree = ast.parse(text)
    packages = set()
    calls = []
    imports = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports += len(node.names)
            if imports > 4096 or len(getattr(node, "module", None) or "") > 1024 or getattr(node, "level", 0) > 32:
                raise ValueError
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            else:
                prefix = "." * node.level + (node.module or "")
                names = [prefix] if node.module else []
                if node.level or node.module == "google":
                    names.extend(prefix + ("." if node.module else "") + item.name for item in node.names)
                elif node.module:
                    for item in node.names:
                        src.reference(prefix + "." + item.name, known)
            for name in names:
                if src.reference(name, known) or name.startswith("."):
                    continue
                module = name.partition(".")[0]
                packages.add("google-adk" if name.startswith("google.adk") else
                             "openai-agents" if module == "agents" else module.replace("_", "-"))
        elif isinstance(node, ast.Call):
            calls.append(node)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            if isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__" and any(
                isinstance(v, ast.Constant) and v.value == "__main__" for v in node.test.comparators
            ):
                src.main = True
    src.dependencies(packages, "imports")
    if packages.intersection({"trl", "peft", "transformers"}):
        facts = defaultdict(set)
        training._script(facts, text)
        src.training(facts)
    for node in calls:
        func = getattr(node.func, "id", None) or getattr(node.func, "attr", "")
        args = {kw.arg: kw.value.value for kw in node.keywords if isinstance(kw.value, ast.Constant)}
        _models(src, args)
        if func in ("from_pretrained", "LLM", "Engine") and node.args and isinstance(node.args[0], ast.Constant):
            src.model(node.args[0].value)
        if func in {"LLM", "EngineArgs", "AsyncEngineArgs"} and "vllm" in packages:
            src.server("vLLM", args, "configures")
        if func in {"Engine", "ServerArgs"} and "sglang" in packages:
            src.server("SGLang", args, "configures")
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Attribute):
            if node.func.value.attr == "cuda" and "torch" in packages:
                src.signal("infra", "CUDA", "references")
        if func == "cuda" and "torch" in packages:
            src.signal("infra", "CUDA", "references")

    src.events = project_python.analyze(tree, packages=packages)
    if src.signals:
        src.events.extend(project_parameters.analyze(src.path, text, src.signals, tree=tree))


def _command(src, words, known):
    options = {}
    for i, word in enumerate(words):
        if word.startswith("--") or word in {"-tp", "-pp"}:
            name, eq, value = word.lstrip("-").partition("=")
            name = {"tp": "tp_size", "pp": "pp_size"}.get(name, name.replace("-", "_"))
            options[name] = value if eq else (
                words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith("-") else True
            )
        elif word.endswith((".py", ".yaml", ".yml", ".json")) and not word.startswith("/"):
            for folder in (PurePosixPath(), PurePosixPath(src.path).parent):
                name = str(folder / word)
                if name in known and name != src.path:
                    src.refs.add(name)
                    break
        elif word == "vllm" and words[i + 1:i + 2] == ["serve"] and i + 2 < len(words):
            src.model(words[i + 2])
    tools = {
        "vllm": "vLLM", "vllm.entrypoints.openai.api_server": "vLLM", "sglang.launch_server": "SGLang",
        "sglang": "SGLang", "text-generation-launcher": "TGI", "llama-server": "llama.cpp",
        "tritonserver": "Triton Server", "ollama": "Ollama", "trtllm-serve": "TensorRT-LLM",
    }
    _models(src, options)
    for index, word in enumerate(words):
        if word in tools:
            previous = words[index - 1] if index else None
            if previous in (None, "run", "-m", "exec", "CMD", "ENTRYPOINT", "&&", "||", "env") or "=" in previous:
                src.server(tools[word], options, "launches")
            elif previous in {"--backend", "--engine", "--framework"}:
                src.server(tools[word], options, "configures")
        elif words[:2] == ["docker", "run"] and (engine := _IMAGES.get(word.partition(":")[0])):
            src.server(tools[engine], options, "launches")
    if "--gpus" in words or any(w.startswith(("nvidia/cuda:", "nvcr.io/nvidia/", "CUDA_VISIBLE_DEVICES=")) for w in words):
        src.signal("infra", "CUDA", "references")
    if "torchrun" in words:
        src.signal("infra", "torchrun", "launches")
    for index, word in enumerate(words[:-1]):
        command = words[index + 1]
        if word == "trl" and (method := training._METHODS.get(command)):
            src.signal("training", "TRL", "launches", Method=method)
        elif word == "llamafactory-cli" and command == "train":
            src.signal("training", "LlamaFactory", "launches")


def _shell(src, text, known):
    for line in text.replace("\\\n", " ").splitlines():
        if len(line) > 16_384 or not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            if re.match(r"^(?:CMD|ENTRYPOINT)\s+\[", line):
                words = json.loads(line.split(None, 1)[1])
                if not isinstance(words, list) or not all(isinstance(word, str) for word in words):
                    continue
            else:
                words = shlex.split(line, comments=True)
        except ValueError:
            continue
        if words and words[0] not in {"echo", "printf"} and "install" not in words:
            _command(src, words, known)


def _config(src, data, known, suffix):
    if not isinstance(data, dict):
        return
    fields = {k.replace("-", "_"): v for k, v in data.items()}
    facts = defaultdict(set)
    training._config(facts, fields)
    if any(k in facts for k in ("method", "framework", "tuning", "batch", "learningRate", "loraR")):
        src.training(facts)
        src.recipe = suffix != ".json" or training.recipe_file(PurePosixPath(src.path))
    _models(src, fields)
    engines = {label.lower(): label for label in _SERVING}
    for key in ("framework", "engine", "backend", "server"):
        arg = fields.get(key)
        if isinstance(arg, str) and (name := engines.get(arg.lower())):
            src.server(name, fields, "configures")
    if "tensor_parallel_size" in fields or "max_num_batched_tokens" in fields:
        if not any(kind == "inference" for kind, _ in src.signals):
            src.server("Serving settings", fields, "configures")
    for key in ("vllm", "sglang"):
        if isinstance(fields.get(key), dict):
            src.server(engines[key], fields[key], "configures")
            _models(src, fields[key])
    services = fields.get("services")
    if isinstance(services, dict):
        for service in services.values():
            if not isinstance(service, dict):
                continue
            image, command = service.get("image"), service.get("command", "")
            if isinstance(command, str):
                if len(command) > 16_384:
                    continue
                try:
                    command = shlex.split(command, comments=True)
                except ValueError:
                    continue
            if isinstance(command, list) and all(isinstance(w, str) for w in command):
                if isinstance(image, str) and (engine := _IMAGES.get(image.partition(":")[0])):
                    command = [engine, *command]
                _command(src, command, known)


def _started(src, text, known):
    """Local files behind a package's entry and its start commands. The commands themselves are not kept."""
    data = json.loads(text)
    scripts = data.get("scripts")
    commands = [scripts.get(name) for name in ("start", "dev", "serve")] if isinstance(scripts, dict) else []
    for command in (data.get("main"), *commands):
        if isinstance(command, str) and len(command) <= 1024:
            for word in command.split():
                name = str(PurePosixPath(src.path).parent / word)
                if name in known and PurePosixPath(name).suffix in agents._LANGUAGE:
                    src.starts.add(name)


def inspect(path, text, known):
    file = PurePosixPath(path)
    suffix = file.suffix.lower()
    src = Source(path, LANGUAGES.get(suffix, ""), lines=len(text.splitlines()))
    if reader.LOG.fullmatch(file.name):
        src.signal("evidence", "Training logs", "contains")
    elif reader.DATA.fullmatch(file.name):
        src.signal("data", "Dataset files", "contains")
    elif file.name in agents._MANIFESTS:
        src.language = "Node.js" if file.name == "package.json" else "Python"
        src.dependencies(agents._dependencies(file.name, text), "declares")
        if file.name == "package.json":
            _started(src, text, known)
    elif suffix == ".py":
        _python(src, text, known)
    elif src.language in {"JavaScript", "TypeScript"}:
        src.events, modules = project_javascript.analyze_module(text)
        imports = [name for name in modules if not src.reference(name, known)]
        src.dependencies({"/".join(p.split("/")[:2]) if p.startswith("@") else p.split("/")[0] for p in imports}, "imports")
    elif src.language == "CUDA":
        src.signal("infra", "CUDA", "contains")
    elif src.language == "Shell" or file.name.startswith("Dockerfile") or file.name == "Makefile":
        _shell(src, text, known)
        src.events = project_parameters.analyze(path, text, src.signals)
    elif suffix in {".yaml", ".yml", ".json"}:
        data = json.loads(text, object_pairs_hook=training._unique) if suffix == ".json" else yaml.load(text, Loader=training._RecipeLoader)
        _config(src, data, known, suffix)
        src.events = project_parameters.analyze(path, text, src.signals)
    return src
