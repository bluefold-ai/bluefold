# Measure a refund agent

[Compare two refund rules in your browser](https://bluefold-ai.github.io/bluefold/#stability) or [reproduce the simulation offline](../../docs/eval.md#try-a-fix-offline). Both rules use the same eight cases. The simulation injects a timeout on the second run when the agent retries a missing receipt.

| Rule | Run 1 | Run 2 | Run 3 | Passed every run | Change review |
| --- | ---: | ---: | ---: | ---: | --- |
| Retry once | 8/8 | 6/8 | 8/8 | 6/8 | Blocked |
| Return unknown | 8/8 | 8/8 | 8/8 | 8/8 | Incomplete evidence |

**Retry once** passes 22 of 24 checks. On the second run, the agent reports RF-013 and RF-018 as settled without a receipt. **Return unknown** passes all 24 checks, but the [review](../../docs/eval.md#share-a-change-review) still calls for real executions. [What would you test next?](https://github.com/bluefold-ai/bluefold/issues/1)

## Compare the same eight cases

This separate [version comparison](https://bluefold-ai.github.io/bluefold/#example) uses recorded results. In the app, choose **Open sample project** in an empty **Monitor**, then open **Evidence → Regression**. Choose **1.7** as the baseline and **1.8** as the candidate. Expand **Scoring rules**, apply a two-second deadline, then change it to three seconds. No agent connection or model download is required.

| Measure | 1.7 | 1.8 |
| --- | ---: | ---: |
| Answers matching the reference | 6/8 | 7/8 |
| Correct within 2 seconds | 4/8 | 4/8 |
| Correct within 3 seconds | 6/8 | 7/8 |
| Tokens per pass | 971.3 | 832.6 |

Open RF-018. The correct answer arrives after two failed lookups in 1.8. In this example “unknown” is the expected status when the lookup service is unavailable. RF-012 is the opposite case. A receipt confirms settlement, so the same answer fails. Each version uses 5,828 tokens including failures. No price was recorded.

## Check the work behind the answer

Reset the limits. Choose **Score a new version**, name it **audit**, select [checks.jsonl](checks.jsonl) and choose **Score answers**. The numbers and independent checks in this file are simulated. All eight answers match the expected text. RF-018 fails a separate check and RF-012 has insufficient evidence. The candidate has six passes, one failure and one unverified case. Its total spend is $0.14, including failed and unverified work. At $0.02 per request, four pass within the limit.

The audit file contains only verdicts and measurements. It shows how the candidate scored. To claim a fix, run the same check on both versions and supply its [identity and evidence](../../docs/api.md#external-checks-and-state-evidence). A separate test runner could read the ledger after a refund and fail duplicate transfers even if the reply was correct. Keep the raw ledger private.

The [three-case walkthrough](../../docs/eval.md#walk-through-a-regression) uses the same `return-format@1` check in the baseline and both candidates. It only verifies that the response is `accepted` or `unknown`. The reference answer for each case determines which of the two is correct. To see how a passing verdict can hide a skipped write, try the [SQLite example](../verified-save/).

## Test consistency

Choose **Check repeatability**. Use [trials.jsonl](trials.jsonl) and three attempts per case. This file contains a separate set of 24 synthetic results, independent of both the browser demo and the audit above.

- Single attempt gives 87.5% across the eight cases.
- At least one of three attempts passes on every case, giving 100%.
- All three attempts pass on five cases, giving 62.5%.

If a case has more than the selected number of attempts, Loopomi averages over the possible groups of that size without replacement. Every eligible case has equal weight. Cases with no trials, unverified trials or too few trials are reported separately. Changed, missing or excluded cases can bias conclusions. Keep a fixed suite and inspect the coverage.

## Apply this to training

Compare a fixed recipe, Codex and Claude Code on the same task families with the same base model, data split, hardware and compute limit. Keep evaluation inputs separate from Train. Use reviewed examples from other cases for SFT or DPO. After training, test the model directly and run the full agent separately. Use fresh test outputs with the same reference cases. Report exact matches, external checks and cost for each configuration. A higher model score alone cannot establish that the agent used its tools correctly.
