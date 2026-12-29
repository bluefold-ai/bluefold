# Catch a regression hidden by a higher pass rate

A support router selects one tool for each message. The original rule splits words on spaces, so it misses `refund?` and `ship?`. The proposed change finds both using substring matching. It also finds `ship` inside `membership` and sends a renewal request to shipping.

| Version | Passed | Change from baseline | Gate at 90% |
| --- | ---: | --- | --- |
| Baseline | 8/10 | — | Reference |
| Candidate | 9/10 | Fixes T-01 and T-02, breaks T-03 | Fails with exit 1 |
| Fixed | 10/10 | Fixes T-01 and T-02, preserves T-03 | Passes with exit 0 |

## Run locally

Install Loopomi from a trusted checkout containing the regression CLI with `python -m pip install .` at the repository root. Change to `examples/regression-ci`. The following comparisons run offline.

```sh
loopomi regression --baseline baseline.jsonl --candidate candidate.jsonl --min-pass-rate 90
```

The first command intentionally fails even though the candidate meets the pass-rate threshold. The fix matches whole words and ignores punctuation. Run it on the same tasks and save reports for CI.

```sh
python run.py fixed > results.jsonl
loopomi regression --baseline baseline.jsonl --candidate results.jsonl \
  --min-pass-rate 90 --markdown review.md --junit junit.xml --json > report.json
```

[run.py](run.py) accepts `baseline`, `candidate` or `fixed`. The checked-in files record actual executions of these three Python rules on ten example messages. The reply check verifies that the chosen tool exists. Loopomi also checks whether it is the expected tool. There are no model calls or estimated costs.

The repository check uses the same [policy](policy.toml) on each run. Use `--policy policy.toml` in place of `--min-pass-rate 90` to also require an identified external check on every task. Add `--show-case-ids` locally to find T-03. See the [CLI reference](../../docs/regression.md) for budgets and exit codes.

## Check pull requests

[github-actions.yml](github-actions.yml) is a template for a Loopomi checkout whose base branch already contains this CLI and the fixtures. Copy it to `.github/workflows/`. It installs the trusted base, reads the proposed `fixed.jsonl` as data and publishes only the reports. To exercise the failure path, point the proposed file at `candidate.jsonl`. The summary and artifacts run after a failure without changing its exit status.

For your own project, replace the install step with one that pins a reviewed Loopomi commit containing this command. Set the repository variable `LOOPOMI_SHA` to the full commit ID once it is available on GitHub.

```yaml
- name: Install a reviewed Loopomi revision
  env:
    LOOPOMI_SHA: ${{ vars.LOOPOMI_SHA }}
  run: |
    [[ "$LOOPOMI_SHA" =~ ^[0-9a-f]{40}$ ]] || exit 2
    python -I -m pip install "loopomi @ git+https://github.com/bluefold-ai/bluefold.git@${LOOPOMI_SHA}"
```

Replace the fixture paths with your own baseline and freshly measured candidate. Keep the baseline, task definitions and grading rules under review. Submitted files alone cannot prove that the agent ran. For a required release check, produce the candidate in an isolated evaluation job using the reviewed suite, then pass its output to this job. Keep private task files out of logs and artifacts.
