# Post-training integrations

Open **Post-training → Watch** to inspect a training run, compare tracker histories or check a PEFT adapter. Use trusted local files. The panels read selected data into memory and leave the files unchanged. No tracker login, credential discovery or upload is needed. Only **Read local run** makes requests to a tracking server.

## Compare TRL reward functions

In **Inspect rollouts**, enter a local [TRL GRPO completion table](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py), for example `~/output/completions/completions_00042.parquet`. Select **Read columns**. Choose a primary reward and optionally a second one, then select **Analyze file**. The selector lists numeric candidates, including possible extra statistics. Check the intended scoring functions before comparing. Loopomi excludes step, advantage and common identifiers.

- A repeated group shares one exact prompt and step. Structured chats become JSON text with roles preserved.
- **Opposite rankings** means a pair scores higher on A and lower on B. Sorting direction matters. Inspect the rubric before changing reward weights.
- **Any ties** means at least one pair has equal values on A or B. A group can exhibit ties and opposite rankings on different pairs.
- The existing ranges, flat counts and duplicate-answer conflicts use A. Opening a group rechecks the whole file and both selected fields before displaying text. The code handoff uses counts and suggestions without prompts, answers or column names.

TRL rewards can be inapplicable to individual answers. For Parquet, a null or NaN score leaves that answer out of the analysis. With two rewards, only answers scored by both contribute to groups, rankings and previews. Coverage shows each reward's scored count against all rows. An answer missing both scores counts as one skipped row. Check whether omitted answers disproportionately represent a particular task. Infinite scores and files without any jointly scored answers are rejected. A change to an excluded row also invalidates the preview stamp. JSONL still requires a finite score on every row.

Use 1 to 20,000 completions, integer steps and at most 4 MiB of prompt and answer text per row and opened group. Files must be self-contained and fit within 128 MiB on disk and in reported uncompressed row groups, with up to 256 leaf columns and 1,024 row groups. Use training examples only.

Native Parquet requires optional PyArrow in the Loopomi runtime. From the checkout, run `uv run --extra parquet loopomi open`. If your installation lacks PyArrow, convert one reward with the [JSONL helper](post-training.md#use-a-trl-completion-table).

For [logged training metrics](https://huggingface.co/docs/trl/main/en/grpo_trainer#logged-metrics), choose **Show reward components** in Watch to add up to 12 named `rewards/<name>/mean` and `rewards/<name>/std` tags to the charts. Additional tags can be selected individually. User-defined components stay out of the automatic diagnosis, agent review and saved run.

## Compare MLflow and W&B

In **Tools → More tools → MLflow and W&B**, open a baseline and an optional candidate independently. Each side accepts any of the sources below. Opening another file or switching its source clears that side. Choose a run and a metric. The chart shows at most 120 points per series. It matches training or validation phase, metric identity and unit. Final deltas require a common final step. The W&B event counter is kept separate from explicit training steps. Confirm that step units, datasets, seeds, budgets, model revisions and evaluation protocols are comparable. Check quality separately on independent examples.

### MLflow

- Choose a standalone SQLite backup (`.db`, `.sqlite` or `.sqlite3`). Close the writer or use SQLite's backup feature first. Snapshots with a WAL or rollback journal are rejected. Select one active run. Model-linked measurements from [MLflow 3](https://mlflow.org/docs/latest/ml/tracking/) appear separately when present. Short fingerprints distinguish model IDs and dataset name/digest pairs. A missing digest leaves the version unknown.
- To read a running local tracker, choose **Local MLflow API**, enter the exact run ID, verify that your server listens at `http://127.0.0.1:5000`, then select **Read local run**. Loopomi uses [Get Run and Get Metric History](https://mlflow.org/docs/latest/api_reference/rest-api.html) with pagination. It sends the run ID, supported metric keys and server pagination tokens. It never follows redirects, uses proxies, supplies credentials, lists other runs or downloads model files. Model links appear only if provided in metric history. Limits are 64 requests, 16 MiB total response bodies and a 12-second budget for starting requests, with a two-second socket timeout.

### W&B

Use a single-run JSONL history or CSV with a step field and metrics. A wide chart export can contain `Step,first - train/loss,second - train/loss`. The selector separates run prefixes and ignores chart envelopes such as `__MIN` and `__MAX`. Keep one time axis across metric rows. Priority is `train/global_step`, `global_step`, `step`, `Step`, then `_step`. A run summary is insufficient for a history comparison.

For an unsampled history, export a selected run outside Loopomi in your own authenticated [W&B environment](https://docs.wandb.ai/models/track/public-api-guide). Replace the path with your run ID and choose the metrics you want to export.

```python
import json
import wandb

run = wandb.Api().run("entity/project/run_id")
fields = {"_step", "train/global_step", "train/loss", "eval/loss", "train/rewards/accuracy/mean"}
with open("history.jsonl", "x", encoding="utf-8") as output:
    for row in run.scan_history():
        print(json.dumps({k: v for k, v in row.items() if k in fields}), file=output)
```

Tracker limits include 500 MB per file, 200 runs, 200,000 readings, 256 recognized metric tags and 500 model-linked measurements. Run labels, IDs and selected metric names are visible locally. Raw parameters, artifacts, prompts and unrelated properties are omitted.

## Check a PEFT adapter

In **Tools → PEFT adapters**, enter the local folder containing [adapter_config.json and adapter_model.safetensors](https://huggingface.co/docs/peft/main/en/developer_guides/checkpoint). Choose **Check adapter**. Loopomi reads at most 1 MiB of configuration and an 8 MiB [safetensors header](https://github.com/huggingface/safetensors#format), without reading tensor values or loading pickle files. It checks byte coverage, ordinary linear LoRA A/B pairs, floating-point dtype agreement and configured rank. A custom rank pattern requires manual review. Other tensors receive byte checks only. The base model and revision indicators describe configuration metadata. They do not verify compatibility or availability.

**Edit adapter code** creates a reviewable instruction containing numeric findings and generic guidance. The adapter path, module names, model name, revision and weights are omitted. Validate loading and practice quality separately.
