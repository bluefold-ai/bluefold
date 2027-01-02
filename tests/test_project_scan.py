"""A project preview must not import code, parse datasets, or expose arbitrary configuration values."""

import json
import os
from pathlib import Path

import pytest

from bluefold import project_scan as scan
from bluefold.engine import Problem


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    return root


def tree(root, files):
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return root


def facts(node):
    return {f["label"]: f["value"] for f in node["facts"]}


def labels(report):
    names = {node["id"] for node in report["nodes"]}
    assert len(names) == len(report["nodes"]) <= 18
    assert {edge["target"] for edge in report["edges"]} == names - {"source"}
    assert all(e["source"] in names and e["target"] != e["source"] for e in report["edges"])
    assert all(f["node"] in names for f in report["findings"])
    return {node["label"]: node for node in report["nodes"]}


def test_mixed_source_imports_training_and_launch_share_evidence_only(project):
    root = tree(project, {
        "src/agent.py": """from langgraph.graph import StateGraph
from opentelemetry import trace
from .tools import call
from pathlib import Path
Path(__file__).with_name("EXECUTED").touch()
if __name__ == "__main__":
    call("PRIVATE")
""",
        "src/tools.py": "import torch\ntorch.cuda.empty_cache()",
        "launch.sh": "vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2 --dtype=bfloat16 --api-key PRIVATE",
        "train.yaml": """stage: dpo
model_name_or_path: /PRIVATE/Qwen3-8B
finetuning_type: lora
lora_rank: 8
learning_rate: 5e-6
per_device_train_batch_size: 4
""",
        "trainer_log.jsonl": b"\x00PRIVATE",
        "train.jsonl": "PRIVATE",
    })
    report = scan.scan(root)
    assert report == scan.scan(root)
    assert not (root / "src/EXECUTED").exists()
    assert "PRIVATE" not in json.dumps(report) and str(project) not in json.dumps(report)
    assert report["scanned"] == 6 and not report["truncated"]
    assert report["areas"] == ["agent", "inference", "training"]
    assert report["trainingPath"] == "trainer_log.jsonl"
    assert {f["action"] for f in report["findings"]} == {"connect", "inference", "benchmark", "watch"}
    nodes = labels(report)
    assert nodes["agent.py"]["detail"] == "Entry point"
    assert nodes["LangGraph"]["files"] == ["src/agent.py"]
    assert nodes["OpenTelemetry"]["kind"] == "evidence"
    assert nodes["Training logs"]["files"] == ["trainer_log.jsonl"]
    assert nodes["Dataset files"]["files"] == ["train.jsonl"]
    assert nodes["CUDA"]["files"] == ["src/tools.py"]
    assert nodes["Qwen"]["files"] == ["launch.sh", "train.yaml"]
    assert facts(nodes["Qwen"])["Named size"] == "8B"
    assert facts(nodes["vLLM"])["Tensor parallel"] == "2"
    assert any("Tensor parallel size is set to 2" in item["detail"] for item in report["findings"])
    assert facts(nodes["vLLM"])["Precision"] == "bfloat16"
    assert facts(nodes["LlamaFactory"]) == {
        "Evidence": "Configuration", "Matching files": "1", "Batch per device": "4", "Learning rate": "5e-06",
        "LoRA rank": "8", "Method": "DPO", "Tuning": "LoRA",
    }
    assert dict(source=nodes["agent.py"]["id"], target=nodes["tools.py"]["id"], label="imports") in report["edges"]
    assert dict(source=nodes["launch.sh"]["id"], target=nodes["vLLM"]["id"], label="launches") in report["edges"]


def test_recipe_and_compose_configuration(project):
    report = scan.scan(tree(project, {
        "scripts/train.py": """from trl import SFTTrainer as Trainer
from peft import LoraConfig
trainer = Trainer(model="private", peft_config=LoraConfig(r=8))
""",
        "docker-compose.yml": """services:
  api:
    image: lmsysorg/sglang:latest
    command: ["--tp-size", "4", "--model-path", "meta-llama/Llama-3.2-3B", "--api-key", "SECRET"]
""",
    }))
    nodes = labels(report)
    assert nodes["TRL"]["detail"] == "SFT · LoRA"
    assert facts(nodes["SGLang"])["Tensor parallel"] == "4"
    assert facts(nodes["Llama"])["Named size"] == "3B"
    assert report["trainingPath"] == "scripts/train.py"
    assert "SECRET" not in json.dumps(report)
    assert report["areas"] == ["inference", "training"]


def test_javascript_relative_references_and_declared_only_dependencies(project):
    root = tree(project, {
        "package.json": '{"dependencies":{"@openai/agents":"1.0","PRIVATE":"1.0"}}',
        "src/main.ts": 'import { run } from "./lib";\nimport "@langchain/langgraph";',
        "src/lib/index.ts": 'import "@opentelemetry/api";',
        "lib.js": 'const test = require("langfuse")',
        "unused.js": '// import "@anthropic-ai/claude-agent-sdk";',
    })
    report = scan.scan(root)
    nodes = labels(report)
    assert set(report["languages"]) == {"TypeScript", "JavaScript", "Node.js"}
    assert nodes["OpenAI Agents SDK"]["detail"] == "Declared dependency"
    assert nodes["LangGraph"]["files"] == ["src/main.ts"]
    assert nodes["Langfuse"]["kind"] == "evidence"
    assert nodes["OpenTelemetry"]["files"] == ["src/lib/index.ts"]
    assert "Claude Agent SDK" not in nodes
    assert dict(source=nodes["main.ts"]["id"], target=nodes["index.ts"]["id"], label="imports") in report["edges"]
    assert "PRIVATE" not in json.dumps(report)


def test_web_stack_entry_point_and_line_counts(project):
    report = scan.scan(tree(project, {
        "package.json": '{"scripts":{"start":"nodemon ./api/main.js","test":"node probe.js"},"devDependencies":{"react":"19"}}',
        "api/main.js": "const { Pool } = require('pg')\nconst x = require('express-private')\n",
        "probe.js": "1\n", "worker.py": "import sqlite3, flask\n",
        "broken/package.json": '{"main": ["a"], "scripts": "start"}',
    }))
    files = {m["path"]: m for m in report["modules"]}
    assert report["stack"] == ["Flask", "React", "SQLite", "PostgreSQL"]
    assert [path for path, m in files.items() if m["entry"]] == ["api/main.js"]
    assert files["api/main.js"]["lines"] == 2 and files["probe.js"]["lines"] == 1
    assert labels(report)["main.js"]["detail"] == "Entry point"
    # Names for the header and the review are no components. The map and its suggestions stay about models.
    assert all(node["kind"] == "source" for node in report["nodes"]) and not report["areas"]
    assert "private" not in json.dumps(report)


def test_map_prefers_connected_files_over_alphabetical_order(project):
    files = {f"route{i}.js": "require('./engine')\nrequire('./db')\n" for i in range(8)}
    report = scan.scan(tree(project, {
        **files, "app.js": "".join(f"require('./{name}')\n" for name in files), "engine.js": "require('./db')\n", "db.js": "1\n",
    }))
    shown = [node["label"] for node in report["nodes"] if node["detail"] == "JavaScript"]
    assert len(shown) == 5 and shown[0] == "engine.js"


def test_local_module_and_untrusted_text_do_not_create_fake_edges(project):
    report = scan.scan(tree(project, {
        "agents.py": "pass",
        "main.py": 'from agents import runner\nprint("import vllm")\n# import langgraph',
        "help.sh": 'echo "vllm serve Qwen3-8B"\n# vllm serve Qwen3-8B\npip install vllm',
        "notes.js": '/*\nimport "@openai/agents";\n*/',
    }))
    nodes = labels(report)
    assert not report["areas"] and report["trainingPath"] is None
    assert all(node["kind"] == "source" for node in report["nodes"])
    assert report["findings"][0]["action"] == "code"
    assert dict(source=nodes["main.py"]["id"], target=nodes["agents.py"]["id"], label="imports") in report["edges"]


def test_no_secret_artifact_link_or_data_body_in_scan(project, monkeypatch):
    root = project / "project"
    secret = "import langgraph"
    tree(root, {key: secret for key in (
        "credentials.py", ".env", ".git/agent.py", "node_modules/agent.py", "venv/run.py",
        "tests/test_agent.py", "secrets/agent.py", "models/secret-key.yaml", "service-account.json",
        "private.yaml", "package-lock.json", "passwords.py", "build/agent.py", "test_server.py",
        "notes.md", "tokens.txt", "weights.safetensors", "trainer_state.json", "train.jsonl",
    )})
    if os.name != "nt":
        target = project / "outside"
        tree(target, {"main.py": secret})
        (root / "linked.py").symlink_to(target / "main.py")
        (root / "linked").symlink_to(target, target_is_directory=True)
        os.link(target / "main.py", root / "hardlink.py")
        os.mkfifo(root / "pipe.py")
    monkeypatch.setattr(scan, "_snapshot", lambda *args: pytest.fail("unexpected file read"))
    report = scan.scan(root)
    assert report["scanned"] == 2
    assert report["areas"] == ["training"]
    assert report["trainingPath"] == "trainer_state.json"
    assert not report["truncated"]


def test_empty_generic_invalid_and_oversized_inputs(project):
    assert list(labels(scan.scan(project))) == ["Project files"]
    root = tree(project, {
        "broken.py": "from",
        "train.yaml": "x: !!python/object/apply:os.system ['echo bad']",
        "broken.js": b"\0",
        "pyproject.toml": "[",
        "index.py": "print(1)",
        "huge.py": "a" * (256 * 1024 + 1),
        "package.json": '["langchain"]',
    })
    report = scan.scan(root)
    assert report["truncated"] and report["scanned"] == 1
    assert not report["areas"]
    for folder in [Path("/"), Path.home(), root / "index.py", root / "..", root / "missing", "relative"]:
        with pytest.raises(Problem):
            scan.scan(folder)


def test_graph_budget_repeated_technologies_and_partial_scan(project, monkeypatch):
    root = tree(project, {f"{i}/agent.py": f"""from vllm import LLM
import sglang, langgraph, langchain, agents, crewai, langfuse, openinference, llama_index
import torch, trl, peft, transformers, ray, triton, accelerate, deepspeed, ollama
LLM(model="Qwen/Qwen3-8B", tensor_parallel_size={i + 1})
""" for i in range(10)})
    monkeypatch.setitem(scan._RULES, "files", 8)
    report = scan.scan(root)
    assert report["truncated"] and report["scanned"] == 8
    nodes = labels(report)
    assert facts(nodes["vLLM"])["Tensor parallel"] == "Multiple values"
    assert any("Values differ for tensor parallel" in item["detail"] for item in report["findings"])
    assert report["areas"] == ["agent", "inference", "training"]


def test_script_launches_reference_real_files_and_recognized_options(project):
    report = scan.scan(tree(project, {
        "train.sh": "llamafactory-cli train recipes/sft.yaml",
        "recipes/sft.yaml": "stage: sft\nfinetuning_type: lora\n",
        "serve.sh": "python -m sglang.launch_server --tp=8 --pp 2 --model-path Qwen3-4B",
    }))
    nodes = labels(report)
    assert report["trainingPath"] == "recipes/sft.yaml"
    assert facts(nodes["LlamaFactory"])["Evidence"] == "Configuration · Launch command"
    assert facts(nodes["SGLang"])["Tensor parallel"] == "8"
    assert facts(nodes["SGLang"])["Pipeline parallel"] == "2"
    assert dict(source=nodes["train.sh"]["id"], target=nodes["sft.yaml"]["id"], label="references") in report["edges"]


def test_python_package_imports_and_relative_siblings(project):
    report = scan.scan(tree(project, {
        "main.py": "from pkg import runner",
        "pkg/runner.py": "from .worker import run",
        "pkg/worker.py": "def run(): pass",
    }))
    nodes = labels(report)
    assert dict(source=nodes["main.py"]["id"], target=nodes["runner.py"]["id"], label="imports") in report["edges"]
    assert dict(source=nodes["runner.py"]["id"], target=nodes["worker.py"]["id"], label="imports") in report["edges"]


def test_dockerfile_json_launch_and_container_image_options(project):
    report = scan.scan(tree(project, {
        "Dockerfile": 'FROM nvidia/cuda:12.4\nCMD ["vllm","serve","Qwen/Qwen3-4B","--dtype","float16"]',
        "run.sh": "docker run --gpus all lmsysorg/sglang:latest --tp 4 --model-path Qwen/Qwen3-4B",
    }))
    nodes = labels(report)
    assert facts(nodes["SGLang"])["Tensor parallel"] == "4"
    assert facts(nodes["vLLM"])["Precision"] == "float16"
    assert nodes["CUDA"]["files"] == ["Dockerfile", "run.sh"]
    assert nodes["Qwen"]["files"] == ["Dockerfile", "run.sh"]


def test_detail_index_covers_files_outside_the_map_and_bounds_total_evidence(project):
    bodies = {f"module_{i}.py": "from helpers import serve\n" + "\n".join(
        f"def worker_{j}(): serve()" for j in range(50)) for i in range(48)}
    bodies["helpers.py"] = "def serve(): pass"
    report = scan.scan(tree(project, bodies))
    assert len(report["modules"]) == len(bodies)
    assert sum(len(m["events"]) for m in report["modules"]) <= 2048
    for module in report["modules"]:
        if module["path"] == "helpers.py":
            continue
        assert module["partial"] and module["references"] == ["helpers.py"]
        assert any(e["kind"] == "call" and e["toName"] == "serve" for e in module["events"])


def test_detail_index_preserves_setting_values_by_file_but_never_raw_flags(project):
    report = scan.scan(tree(project, {
        "start.sh": "vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2 --api-key PRIVATE",
        "alt.sh": "# alternative\nvllm serve Qwen/Qwen3-8B --tensor-parallel-size 4",
    }))
    assert "PRIVATE" not in json.dumps(report)
    assert [(f["path"], e["line"], e["value"]) for f in report["modules"] for e in f["events"]
            if e["label"] == "Tensor parallel"] == [("alt.sh", 2, "4"), ("start.sh", 1, "2")]
