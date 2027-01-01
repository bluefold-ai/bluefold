"""The module inspector must cite real settings, never source fragments or arbitrary literals."""

import json

import pytest

from bluefold import project_parameters as parameters
from bluefold import project_scan_signals as scanner


def events(name, text):
    source = scanner.inspect(name, text, set())
    rows = [row for row in source.events if row["kind"] == "setting"]
    assert "PRIVATE" not in json.dumps(rows)
    assert all(row["component"] in {key[1] for key in source.signals} for row in rows)
    assert all(row["detail"] and 1 <= row["line"] <= len(text.splitlines()) for row in rows)
    return rows


def summary(rows):
    return [(r["line"], r["component"], r["label"], r["value"]) for r in rows]


def test_recipe_evidence_lines_include_training_method_and_nested_settings():
    rows = events("train.yaml", """# stage: ppo
stage: dpo
model_name_or_path: /PRIVATE/Qwen3-8B
finetuning_type: lora
lora_rank: 8
training_args:
  per_device_train_batch_size: 2
  learning_rate: 5e-6
  gradient_accumulation_steps: 4
credentials:
  learning_rate: 0.02
  max_steps: 100
""")
    assert summary(rows) == [
        (2, "LlamaFactory", "Method", "DPO"),
        (4, "LlamaFactory", "Tuning", "LoRA"),
        (5, "LlamaFactory", "LoRA rank", "8"),
        (7, "LlamaFactory", "Batch per device", "2"),
        (8, "LlamaFactory", "Learning rate", "5e-06"),
        (9, "LlamaFactory", "Gradient accumulation", "4"),
    ]
    assert "chosen and rejected" in rows[0]["detail"]
    assert "rank 8" in rows[2]["detail"]
    assert "8 examples per device" in rows[-1]["detail"]


def test_json_per_component_and_invalid_values():
    rows = events("serve.json", """{
    "vllm": {"tensor_parallel_size": 4, "dtype": "PRIVATE"},
    "sglang": {
        "tp_size": 2,
        "disable_radix_cache": true,
        "context_length": "PRIVATE",
        "max_running_requests": 0
    },
    "notes": {"tensor_parallel_size": 128}
}""")
    assert summary(rows) == [(2, "vLLM", "Tensor parallel", "4"),
                             (4, "SGLang", "Tensor parallel", "2"),
                             (5, "SGLang", "Prefix caching", "disabled")]


def test_compose_keeps_literal_token_locations_separate_from_other_service():
    rows = events("compose.yml", """services:
  worker:
    image: lmsysorg/sglang:latest
    command:
      - --tp-size
      - "4"
      - --model-path
      - PRIVATE
  primary:
    image: vllm/vllm-openai:latest
    command: >
      --api-key PRIVATE
      --max-num-batched-tokens 8192
      --enable-prefix-caching
  unrelated:
    command: --max-num-batched-tokens 16
""")
    assert summary(rows) == [
        (5, "SGLang", "Tensor parallel", "4"),
        (13, "vLLM", "Batched tokens", "8192"),
        (14, "vLLM", "Prefix caching", "enabled"),
    ]


def test_command_lines_preserve_conflicting_declarations_and_literal_continuations():
    rows = events("run.sh", """vllm serve /PRIVATE \\
  --tensor-parallel-size 2 \\
  --dtype=bfloat16 --api-key PRIVATE \\
  --gpu-memory-utilization .875
echo "vllm serve --dtype float32"
vllm serve /PRIVATE --tensor-parallel-size 4 # --tp 8
python -m sglang.launch_server --tp=8 --pp 2 --model-path PRIVATE
trl dpo --learning_rate 0.0001 --per_device_train_batch_size 2
""")
    assert summary(rows) == [
        (2, "vLLM", "Tensor parallel", "2"),
        (3, "vLLM", "Precision", "bfloat16"),
        (4, "vLLM", "GPU memory fraction", "0.875"),
        (6, "vLLM", "Tensor parallel", "4"),
        (7, "SGLang", "Tensor parallel", "8"),
        (7, "SGLang", "Pipeline parallel", "2"),
        (8, "TRL", "Method", "DPO"),
        (8, "TRL", "Learning rate", "0.0001"),
        (8, "TRL", "Batch per device", "2"),
    ]
    assert "87.5%" in rows[2]["detail"]
    assert "16 ranks per replica" in rows[5]["detail"]


@pytest.mark.parametrize(("name", "text"), [
    ("Dockerfile", 'FROM example\nCMD ["vllm","serve","PRIVATE","--dtype","float16"]'),
    ("Makefile", "serve:\n\tvllm serve PRIVATE --dtype=float16"),
    ("run.bash", "set -eux\ndocker run --gpus all vllm/vllm-openai:latest --dtype float16"),
])
def test_docker_and_make_commands(name, text):
    assert summary(events(name, text)) == [(2, "vLLM", "Precision", "float16")]


def test_python_kwargs_require_known_constructors_and_static_literals():
    rows = events("fn.py", """from trl import DPOConfig as Config
from peft import LoraConfig
import vllm as engine
from other import LLM
params = Config(
    learning_rate=3e-5,
    max_steps=steps,
    secret="PRIVATE")
adapter = LoraConfig(r=8)
model = engine.LLM(model="PRIVATE",
    max_model_len=8192, dtype="torch.bfloat16")
unrelated = LLM(dtype="float16")
other = Config(learning_rate="PRIVATE")
""")
    assert summary(rows) == [
        (5, "TRL", "Method", "DPO"),
        (6, "TRL", "Learning rate", "3e-05"),
        (9, "PEFT", "Tuning", "LoRA"),
        (9, "PEFT", "LoRA rank", "8"),
        (11, "vLLM", "Context length", "8192"),
        (11, "vLLM", "Precision", "bfloat16"),
        (13, "TRL", "Method", "DPO"),
    ]


def test_budget_and_malformed_input():
    text = "\n".join(f"vllm serve PRIVATE --tp {n}" for n in range(1, 81))
    assert [row["line"] for row in events("launch.sh", text)] == list(range(1, 33))
    signals = {("inference", "vLLM"): ("configures", {})}
    assert not parameters.analyze("serve.yml", "engine: vllm\ntp_size: !tag 1", signals)
    assert not parameters.analyze("serve.yml", "engine: vllm\ncredentials: &opts {tp_size: 4}\nvllm: *opts", signals)
    assert not parameters.analyze("serve.py", "import vllm\nvllm.LLM(", signals)
    assert not parameters.analyze("serve.sh", "vllm serve --tp 2", {})


def test_do_not_combine_conflicting_values_or_separate_launches():
    rows = events("serve.sh", """vllm serve x --tp 2 --tp 4 --pp 2
vllm serve x --tp 8
vllm serve x --pp 3
""")
    assert [r["value"] for r in rows] == ["2", "4", "2", "8", "3"]
    assert all("replica" not in r["detail"] for r in rows)


def test_dtype_and_fraction_reject_computed_values_and_non_torch_attributes():
    rows = events("serve.py", """import torch as t
import vllm
vllm.LLM(dtype=t.bfloat16, gpu_memory_utilization=0.9)
vllm.LLM(dtype=vendor.bfloat16, gpu_memory_utilization=1.01)
vllm.LLM(dtype=secret(), gpu_memory_utilization=True)
""")
    assert summary(rows) == [(3, "vLLM", "Precision", "bfloat16"), (3, "vLLM", "GPU memory fraction", "0.9")]


def test_serving_flags_keep_locations_for_matching_runtime_configuration():
    rows = events("serve.sh", """vllm serve tiny --api-key PRIVATE \\
  --enable-chunked-prefill --gpu-memory-utilization .85 \\
  --attention-backend FLASH_ATTN --enforce-eager
""")
    assert summary(rows) == [
        (2, "vLLM", "Chunked prefill", "enabled"),
        (2, "vLLM", "GPU memory fraction", "0.85"),
        (3, "vLLM", "Attention backend", "flash_attn"),
        (3, "vLLM", "Eager execution", "enabled"),
    ]
