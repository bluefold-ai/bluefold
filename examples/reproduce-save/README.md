# Reproduce a missing SQLite write

The agent says `saved` even when the database still contains `old`. Reproduce that failure, add one write, then check the stored value through a new connection. This example runs offline with Python’s standard library. It needs no model or account.

## Register the test workflow

Review [workflow.py](workflow.py). On macOS, Linux or WSL 2, add this entry to `~/.bluefold/workflows.json` or `$BLUEFOLD_HOME/workflows.json`. Keep any existing entries. Replace both paths with absolute paths on the computer running Loopomi.

```json
{
  "save-item": {
    "name": "SQLite save",
    "command": ["/absolute/path/to/python3", "-I", "/absolute/path/to/loopomi/examples/reproduce-save/workflow.py"]
  }
}
```

Only register programs you trust. This script creates a separate temporary database and a fresh target for each call. A fresh process alone cannot reset a shared database or undo a real action.

## Run the test

1. In a new project choose **Home → Import agent results**. Select [baseline.jsonl](baseline.jsonl), enter `baseline` as the version and choose **Evaluate baseline**. Open the failed `save-item` trace.
2. Choose **Replay & reproduce → Run again**. Select **SQLite save** under **Workflow**. Choose **Review inputs**, approve the single call and choose **Run test**. Look for **Failure reproduced**. The control returns `saved` and fails the same read-back check as the original. The imported baseline contains no recorded steps.
3. Return to the trace and choose **Plan a change**. Set **What to change** to **Workflow** and enter exactly `Commit before reply.` in **Proposed change**, including the period. Choose **Save change**.
4. Open **Replay & reproduce → Run again** on the original trace. Select **SQLite save** and enable **Test saved change**. Review both calls, approve and choose **Run test**. Look for **Passed with the change** and inspect **Rerun vs change**.

| Fresh run | Recorded steps | Reply | Read-back check |
| --- | --- | --- | --- |
| Rerun | Agent run → Read → Message | `saved` | Failed |
| With change | Agent run → **Write** → Read → Message | `saved` | Passed |

The first difference is the added **Write** at step 2. Both reads completed successfully. The check passes only when the committed value equals the target for that execution. The task is synthetic (`simulated: true`) and each observation comes from a real SQLite query (`state.source: "live"`).

Reopen **Run history** to inspect the pair. Choose **Verify full suite** to test the change across the regression cases. This one-case exercise leaves the original suite and its release decision untouched.

[Compare two saved runs](../../docs/eval.md#replay-and-reproduce-one-case) · [Workflow step format](../../docs/api.md#workflow-steps) · [Try a weaker check](../verified-save/)
