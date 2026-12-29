# Replay reward weights on training rollouts

Use **Post-training → Inspect rollouts → Try reward mix** to explore a synthetic accuracy and style scorer. A model can earn more style points for a polished wrong answer. Check which recorded answers would win at different weights before spending a training budget.

1. Start with 50% weight on style. Three groups lose their score spread. Open **Lost spread → Group 1**. The two answers now tie, although accuracy and style prefer different answers.
2. Set the weight of B to **75%**. Choose **Changed winner**. The style reward now overturns the original accuracy winner in three groups.
3. Open **Spread by training step**. Use the table to compare the original and mixed rewards at matching steps. At 50% weight, both groups at step 20 become flat.
4. Review the group scores and the answer lengths. In the example, increasing style weight to 75% favors longer answers in all six groups. A high proportion can be legitimate when stronger answers need more explanation.
5. Choose **Draft scorer check** to take a proposed test into Code. Attach the scorer you want to review. The instruction includes aggregate evidence and hypothetical weights. It excludes source paths, reward column names, prompts and answers. You can review what goes to the agent before sending anything. No weights are applied automatically.

## Analyze an export

Use the [rollout inspector](post-training.md#inspect-training-rollouts) for one reward. For two rewards, select both numeric columns in a [TRL Parquet table](training-integrations.md#compare-trl-reward-functions), or enter a second top-level field name such as `style` for JSONL. The initial reward A comes from `score` for verl-style rows or `reward` for normalized rows.

```json
{"step":10,"prompt":"Capital of France?","completion":"Paris","reward":1,"style":0}
{"step":10,"prompt":"Capital of France?","completion":"The answer is Lyon.","reward":0,"style":1}
```

Both rewards should prefer larger values. Check the units and sign of any penalty before interpreting the mix. JSONL requires a finite primary score. A missing or null secondary score excludes that answer from the paired analysis. With Parquet, only rows scored by both rewards participate. Inspect the coverage counts before comparing. Missing scores can be systematic.

## What the numbers mean

The [TRL GRPO trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) supports configurable reward weights and several normalization strategies. [verl's GRPO implementation](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py) and [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) also provide group-relative advantage options. Loopomi uses a simple, transparent diagnostic for fixed logged generations.

- **Raw mix** uses `(1 − w) × A + w × B` for B weights of 0%, 25%, 50%, 75% and 100%. Every setting uses the same retained answers. Even 0% uses only rows with both scores when B is selected. Reopen the file with A alone to include rows missing B.
- **With spread** counts repeated groups with at least two distinct scores. A flat group has no within-group score difference to reinforce. This can happen when all answers are correct, all are wrong, or reward components cancel. A group with inconsistent scores on identical text can still have spread.
- **Changed winner** requires that the original and replayed sets of top-scoring answer indices be disjoint. An answer that remains tied for first prevents a switch. **Lost spread** and **Gained spread** track transitions between flat and non-flat groups relative to A. Existing conflict and range labels continue to describe A.
- **Length** compares the average character count among the highest-scoring responses with the average among the lowest-scoring ones. Each non-flat group counts once. Serialized chat messages can include formatting characters. This is a descriptive association with length, independent of any tokenizer.
- **Centered** subtracts the group's mean from each score. **Group z** then divides by the sample standard deviation, with no epsilon. A dash means the group is a singleton or has zero spread. The original trainer may have applied per-objective normalization, batch scaling, masking or additional penalties. These scores cannot recover exact policy gradients.
- **Trend** shows the percentage of repeated groups with spread per observed step. For more than 120 eligible steps, the chart samples up to 120 points including both ends. Summary counts cover every group.

Group membership uses exact prompt text and step. Separate generations of the same prompt within one step are pooled. Compare the reconstructed groups to the original trainer's generation IDs when available. Replaying fixed answers measures a change to scoring. Verify a policy change in a controlled run against independent practice questions.

## Reproduce the comparison in Python

```python
from loopomi import api

options = dict(example=True, compare_reward="style", signals=True)
audit = api.training_rollouts(**options)
for mix in audit["signals"]:
    print(mix["weightB"], mix["active"], mix["switched"], mix["lost"])
group = api.training_rollouts(**options, group=1, stamp=audit["stamp"])
print(group["signals"][2])  # The 50% blend
```

To use a file, replace `example=True` with `path="rollouts.jsonl"`. For Parquet, also supply the primary `reward` column. The initial audit returns aggregate counts and group IDs. Inspecting a group requires the same inputs and a current stamp before any answer text is returned.
