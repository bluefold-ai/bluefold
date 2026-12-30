# Build a LLaMA-Factory training recipe

Choose **Home → Post-training → Build recipe** or open **Build recipe** from **New run**. The builder exports settings for [LLaMA-Factory 0.9.5](https://github.com/hiyouga/LlamaFactory/releases/tag/v0.9.5). Generate and review a bundle locally, then run it on your own Linux CUDA host. Generation leaves the current run untouched. Yoomi does not launch the trainer, fetch weights, upload examples or send a request to an agent.

## Choose the objective

| Objective | Required columns in each JSONL file | What the trainer learns |
| --- | --- | --- |
| SFT | `prompt`, `response` | A reference response to a prompt |
| DPO | `prompt`, `chosen`, `rejected` | A preference relative to a reference policy, with optional label smoothing |
| IPO | Same preference pairs | A margin based on length-normalized log probabilities |
| ORPO | Same preference pairs | Reference answer and odds-ratio preference loss together |
| SimPO | Same preference pairs | A target margin between length-normalized scores |
| Reward modeling | Same preference pairs | A score for ranking responses |
| KTO | `prompt`, `response`, `kto_tag` | Binary feedback on one response at a time |

The builder follows the [upstream objective definitions](https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/src/llamafactory/hparams/finetuning_args.py) and [Alpaca dataset format](https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/data/README.md). Each prompt and answer is plain text. For KTO use JSON booleans and include both labels. For pairs, check that both answers address the same prompt and that the preferred answer is in `chosen`. Nested conversations require conversion before use.

## Review the job

1. Set a model ID in `owner/model` form and choose a chat template that matches its tokenizer. For reproducible runs, replace `main` with the 40-character model commit under **Adapter and schedule** or **Schedule and reproducibility**.
2. Choose LoRA, [4-bit QLoRA](https://github.com/hiyouga/LlamaFactory/blob/v0.9.5/examples/train_qlora/qwen3_lora_sft_otfq.yaml) or full fine-tuning. QLoRA needs compatible bitsandbytes support. Check that the selected target modules exist in the model. Full tuning also needs memory for optimizer state and gradients.
3. Use **Dataset columns and validation** to map the fields in your own files. **Validate each epoch** requires a separate `validation.jsonl` with the same schema. Keep final test data out of both files.
4. Select **Generate recipe**. Inspect the launch command, GPU IDs and settings, then choose **Download ZIP**. The ZIP contains `train.json`, `dataset_info.json`, `schema.example.jsonl` and a README. The example is synthetic. Training data stays on your host.
5. Use a fresh directory to avoid accidentally resuming an older checkpoint. Supply `train.jsonl` and any validation file alongside `dataset_info.json`. In an environment with `llamafactory==0.9.5` and compatible PyTorch, review the [CLI examples](https://github.com/hiyouga/LlamaFactory/tree/v0.9.5/examples) before running the generated command. Model download may require provider access. Check that you have permission to use the model.
6. Open the output folder in [Watch](post-training.md#open-your-own-run). Compare validation quality, elapsed time and peak GPU memory under fixed conditions.

The nominal batch is the GPU count times the batch per GPU times the number of accumulated microbatches. With 2 GPUs, 2 pairs per GPU and 8 accumulated microbatches, one full update uses 32 pairs. Data parallelism replicates model weights across devices. A training row count enables an estimate of optimizer updates, rounded up per epoch. Filtering and sampler behavior can change the actual count. SFT packing can mix attention across examples and changes how rows fill sequences, so the builder omits this estimate for packed data.

## Python API

```python
import base64
from pathlib import Path
from yoomi import api

recipe = api.training_recipe({
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "template": "qwen3_nothink",
    "method": "simpo",
    "tuning": "qlora",
    "beta": 1.0,
    "gamma": 0.5,
    "devices": 2,
    "microBatch": 2,
    "accumulation": 8,
    "validation": True,
    "columns": {"prompt": "question", "chosen": "winner", "rejected": "loser"},
})
print(recipe["files"]["train.json"], recipe["command"])
with Path(recipe["filename"]).open("xb") as output:
    output.write(base64.b64decode(recipe["archive"], validate=True))
```

The available methods are `sft`, `dpo`, `ipo`, `orpo`, `simpo`, `rm` and `kto`. Strategies are `lora`, `qlora` and `full`. The [API](api.md) checks parameter ranges and incompatible combinations. The host must still verify available memory, template compatibility, training data and environment dependencies.
