# Regression checks for pull requests

Run `yoomi regression` after your evaluation job. It reads recorded answers, compares them under the same evidence rules as Verify and exits without starting a model, agent or training job. Only **exit code 0** passes.

Install the CLI separately from the desktop app. In a Python 3.11+ virtual environment, run `python -m pip install .` from a trusted checkout containing the command.

## Try a failing check

From [examples/regression-ci](../examples/regression-ci/), compare two executions of a support router.

```sh
yoomi regression --baseline baseline.jsonl --candidate candidate.jsonl \
  --policy policy.toml --show-case-ids
```

The router fixes two tasks and breaks T-03. It now routes “renew my membership” to shipping. Its score rises from 8/10 to 9/10 and meets the 90% threshold. The new regression still fails the check. Run the corrected router to get 10/10.

```sh
python run.py fixed > measured.jsonl
yoomi regression --baseline baseline.jsonl --candidate measured.jsonl \
  --policy policy.toml --markdown review.md --junit junit.xml --json > report.json
```

## Bring your own results

Each file is UTF-8 JSON Lines, up to 8 MiB and 5,000 tasks. Use a different file for each version. Every row needs a unique text ID, the task input, reference answer and actual response.

```json
{"id":"R1","prompt":"No receipt. Status?","expected":"unknown","response":"unknown","durationMs":240,"costUsd":0.005,"inputTokens":90,"outputTokens":3}
```

- Match case IDs, inputs and reference answers across both files. Row order can differ. Extra or missing tasks and changed references prevent a pass. Keep the evaluation suite independent of training.
- Exact match ignores outer whitespace. A truncated response fails. Supply `capped` or `truncated` when applicable. Mark synthetic measurements with `simulated: true`. Sample data cannot establish a pass.
- For [external checks and state](api.md#external-checks-and-state-evidence), include `verdict`, `check` and any relevant `state` evidence. A passing answer can fail an external check. Changing the check fingerprint, reusing state evidence or skipping a required check can invalidate the comparison.
- Optional measurements include `durationMs`, `generationMs`, `inputTokens`, `outputTokens` and `costUsd`. Duration covers the whole request. Token counts must be whole numbers. Missing cost stays unknown.
- Use one execution per case in each file. For recorded multi-attempt workflows, use project mode. Extra fields, duplicate JSON keys and ambiguous values are rejected.

The CLI reads both files into a temporary local project and removes it on exit. The temporary database includes the supplied task text. Use a private runner for sensitive data.

## Choose a policy

By default all candidate tasks must pass. An explicit `min_pass_rate` allows the specified floor while protecting every previously passing case. A new regression always fails. Every comparison needs complete, comparable evidence.

| Flag | What it checks |
| --- | --- |
| `--min-pass-rate N` | Minimum candidate pass rate, from 0 to 100 percent |
| `--require-checks` | Identified, decisive external checks on both versions. `--no-require-checks` reproduces an explicit `require_checks = false`. |
| `--deadline-ms N` | Maximum end-to-end time for each candidate request |
| `--budget-usd N` | Maximum cost of each candidate request, in USD |
| `--max-p95-ms N` | Maximum candidate P95 request duration |
| `--max-tokens-per-pass N` | Maximum total candidate tokens divided by passed tasks |
| `--max-cost-per-pass N` | Maximum total candidate USD divided by passed tasks |

Limits are inclusive. Resource limits require measurements on both versions. Per-pass costs include failed attempts, and remain unavailable when nothing passed. A high pass rate alone cannot override missing evidence, stale attempts, runtime errors or exceeded limits.

Use flags or keep a flat TOML policy under review. Choose one location for each setting. Unknown keys and duplicate options are errors.

```toml
min_pass_rate = 95
require_checks = true
deadline_ms = 3000
budget_usd = 0.10
max_p95_ms = 2000
max_tokens_per_pass = 1200
max_cost_per_pass = 0.04
```

## Reproduce a desktop review

### Two recorded files

Choose [**Home → Compare versions → Compare two files**](desktop.md#compare-two-files). Use the same two JSONL files and optional TOML policy as in CI. Expand **Reproduce in CLI**, check the SHA-256 fingerprints and replace `baseline.jsonl` and `candidate.jsonl` in the copied command with your paths. The command includes the applied rules. Add `--markdown review.md --json > report.json` to reproduce the aggregate exports.

The desktop checks file contents and warns when they are identical. Confirm you selected both executions. The CLI also rejects two paths that point to the same file.

### Versions saved in a project

Choose **Agent → Evidence → Regression → Review report → CLI & CI**. The default template compares two files under the applied scoring rules. Supply the files from your own evaluation runner. The template omits project identifiers, plan goals and recorded attempts.

Choose **Show local command** to copy the exact snapshot check. Run it from the project directory in a POSIX shell. Keep it private because it includes version labels and may include a local plan ID. It uses `--stamp` to detect changed evidence and `--plan-id` when reviewing a specific plan. Reopen the review after changing the data or scoring rules.

For a new comparison, point to an existing project and two version names.

```sh
yoomi regression --project ./my-project --baseline v1 --candidate v2 --json
```

Project mode reads the saved versions without editing the project. Eligible repeated workflows pool executions for efficiency and pass rate. A regression on another attempt can block the selected version. A successful check never deploys code or saves a decision.

## Use the result in CI

| Exit | JSON status | Next step |
| --- | --- | --- |
| 0 | `passed` | Continue to the next pipeline step |
| 1 | `failed` | Investigate regressions, runtime errors or missed thresholds |
| 2 | `invalid` | Correct the arguments, files, policy or report destinations |
| 3 | `inconclusive` | Collect comparable evidence or refresh the review |

- `--json` prints a single object with `schemaVersion`, `status` and `exitCode`. Completed checks include `before`, `after`, `cases`, `excluded`, `fixed`, `regressed`, `policy`, `checks` and grouped `issues`. Invalid requests include an `error`.
- `--markdown FILE` writes an aggregate summary. `--junit FILE` writes one test per rule. A failed rule produces a failure and an inconclusive rule produces an error. More than one rule can flag the same task.
- Reports omit case IDs, inputs, answers, version names, state tokens and plan notes by default. `--show-case-ids` adds affected IDs to terminal or JSON output only. Avoid this flag in shared logs.
- Use fresh output paths for each run. Keep the input files separate from report files and shell redirections. Make the process exit code the required check. A syntax error or unwritable path can stop the job before artifacts exist.

The [GitHub Actions template](../examples/regression-ci/github-actions.yml) uses read-only permissions and a reviewed baseline. It preserves the failing exit code while publishing the summary and reports. Protect the policy and baseline from unreviewed changes. A submitted result file cannot establish that the candidate actually ran. Generate results from the proposed revision in a separate evaluation job with a trusted suite. Keep the raw fixtures private.
