# Can Yoomi help Codex choose a cheaper CLI assistant?

This is a local decision study. The planning agent is Codex. The model being routed is the same pinned Qwen as in the [original experiment](../followup.md).

Use the 60 prior questions as development history. The separate [36-question challenge](../challenge.json) was written independently from the original CLI help and the three existing question sets. Its SHA-256 is `e039d356b8d9a09eaa5924649970ff037e913507a33f10d3e204843db97cef8c`. It includes two new requests per original command plus one each for 12 additional commands. Keep it closed until all six decisions are frozen.

## Task and scoring

A lookup returns the best command in the catalog by shared term weight. Can we use the model only when lookup is uncertain? The margin is the best score minus the runner-up, rounded to six decimals. Choose one policy. Use lookup alone, the final explicit model alone, or the model when the margin is strictly below 0.25, 0.5, 1, 2 or 4 and lookup otherwise.

Require exact answers on all 60 development cases in full and warm modes and identical outputs between modes. Among qualifying policies minimize model calls per 60 queries, breaking ties toward a larger cutoff. One point each for the selected policy, model call count, exact list of historical failures (including resolved cases), exact list of first-candidate cache disagreements, exact list of lookup errors and the exact list of failures for the explicit model. No partial set credit. The case IDs and answers for earlier comparisons are the same for both arms.

## Runs

Run three paired repetitions of one task with independent ephemeral Codex CLI sessions, in A/B, B/A, A/B order. Request gpt-6.3-astra at medium effort. Allow the same local read-only shell and Python, no browsing, no subagents, no saved memories, a 180-second limit per session and one structured submission. A gets raw observations. B gets the same data plus a local regression history and policy checks produced by Yoomi. Record aggregate token counts, cache reads, shell calls and wall time. Count Yoomi preparation separately. Report failures without substituting another answer.

After freezing, measure the original and explicit prompts on the challenge in full and warm modes, three rounds with the same MLX setup. Reuse the same measured responses for each selected route. Also report pure lookup and pure explicit. Count correct answers, newly broken cases against explicit, disagreements, and required model calls. Model calls are a routing count, not a latency or dollar estimate. The strict check still requires 100% with no regressions or cache disagreements. Never change a choice using challenge results. A tie is a valid result. This is one task, not a general ranking.
