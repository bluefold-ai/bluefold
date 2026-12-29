# Did the agent really save the item?

All three runs reply `saved`. Only one commits the write. Use the Python environment where you [installed Loopomi from source](../../CONTRIBUTING.md#set-up). The example uses SQLite from the standard library and needs no model or credentials.

Run the example from the repository root.

```sh
python examples/verified-save/run.py
```

| Run | Write | Fresh read | Rule used for the verdict | Verdict | Compared with baseline |
| --- | --- | --- | --- | --- | --- |
| baseline | Skipped | `old` | Read back this run’s item | Fail | — |
| committed | Committed | This run’s item | Read back this run’s item | Pass | Fixed |
| reply-only | Skipped | `old` | Check the reply says `saved` | Pass | Unknown, check changed |

Both candidates improved their reported grade. Only **committed** passed the original test. The weaker rule in **reply-only** gets no credit for a fix, even with an identical check name and a passing verdict.

## Inspect the evidence

To keep a Loopomi project, give the script a new folder. It refuses to reuse an existing folder.

```sh
python examples/verified-save/run.py ./save-comparison
```

Open that folder in Loopomi. Under **Evidence → Regression**, choose **baseline**, then compare each candidate. Inspect the three JSONL files to see exactly what the script sent. Each file contains a single result. The example uses a synthetic task, so a case-level fix still leaves the release review incomplete.

The harness starts every run with `old` in a separate temporary database. It chooses a fresh item so yesterday’s value can never satisfy today’s check. After the writer closes, a second connection reads the value. Even for **reply-only**, the harness records the observed state so you can distinguish a changed check from a changed database.

- `check.fingerprint` identifies the rule. It stays the same across fresh targets. The example uses short names for the two rules.
- `state.fingerprint` identifies the observed value. The two skipped writes have the same fingerprint.
- `state.runId` identifies an execution. Every run gets a new ID.
- `simulated: true` identifies the sample task. `state.source: "live"` means this script actually queried SQLite.

For your own evaluation, keep the checker independent of the agent. Derive its fingerprint from the rule, configuration and expected behavior. Keep raw state and secrets outside the result file. Loopomi compares the evidence the harness supplies. It cannot authenticate an external read or detect a harness that misrepresents its check.

[Verification fields](../../docs/api.md#external-checks-and-state-evidence) · [Evaluate your own agent](../../docs/eval.md#start-with-your-own-results)
