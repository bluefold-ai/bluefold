# Test a harness patch

Use a test workflow to apply one approved setting to each task in a saved regression suite. Loopomi scores the answers locally. Your program implements the change and reports what it applied.

## Try a retry limit offline

The [refund example](../examples/harness_workflow/refund.py) uses only the Python standard library. It simulates an HTTP 503 on the first read for RF-016 and on every read for RF-013 and RF-018. No provider or real account is involved.

1. Add this entry to `~/.bluefold/workflows.json` or `$LOOPOMI_HOME/workflows.json`. Preserve any existing entries and replace both paths with absolute paths on the computer running Loopomi. Use WSL 2 on Windows.

   ```json
   {
     "refund-retry": {
       "name": "Refund retry experiment",
       "command": ["/absolute/path/to/python3", "-I", "/absolute/path/to/examples/harness_workflow/refund.py"],
       "harness": true
     }
   }
   ```

2. Open RF-018 in version **1.7** of a fresh sample project. In **Diagnose**, find **Retry after failure**. Save a harness optimization with a retry limit of **0** and a goal of **100%** correct answers.
3. Choose **Run workflow**, select the refund example and enter a new version. Review the patch and all eight inputs before approving the run. Choose **Compare with baseline**.

With zero retries, seven tasks pass. RF-016 regresses because the first lookup fails and the program has no second chance to read the receipt. Try the same example with a limit of one in a fresh sample project. All eight tasks pass. Limits of two or three add failed reads without recovering any more receipts.

The example and the recorded sample use different fallback behavior. To isolate the retry limit, compare runs of the example against each other. Its timing includes Python startup and does not measure a real service.

For a controlled comparison, keep the example program and all eight input cases fixed. Repeat each setting three times. A deterministic replay gives the following totals across the three rounds.

| Extra attempts allowed | Tasks passed | Tool calls | Failed calls |
| --- | ---: | ---: | ---: |
| 0 | 21 / 24 | 24 | 9 |
| 1 | 24 / 24 | 33 | 15 |
| 2 | 24 / 24 | 39 | 21 |
| 3 | 24 / 24 | 45 | 27 |

One retry preserves every passing answer with the fewest calls in this fixture. Repeating a deterministic example checks the plumbing. Measure your own failures before choosing a retry policy.

## Adapt all five settings

The [shipment example](../examples/harness_workflow/agent.py) shows how to implement every operation in a request-scoped test agent. Use a Python environment with this source version of Loopomi installed. From the repository root, try a transient timeout followed by a successful read.

```sh
echo '{"task":"Status reads: timeout, shipped","instruction":"Reuse matching reads","patch":{"schema":1,"op":"reuse_read_only","value":true}}' | python -I examples/harness_workflow/agent.py
```

The second consumer reuses the confirmed result. The program returns `shipped` with two tool calls and one error. Omit the patch and use an empty instruction to see three calls. With `limit_retries` set to zero, the same task returns `unknown`. The model and reviewers are simulated. The example reports no provider costs or token measurements.

## Connect your own test program

Start from the [workflow setup and limits](eval.md#run-a-workflow). Set `"harness": true` only after your program supports structured patches. A regular plan still sends only `task` and `instruction` and expects the ordinary workflow response.

For a harness plan, read one JSON object from standard input. The instruction describes the patch. Apply the structured setting **once** in a fresh test instance, keeping the remaining configuration fixed. Loopomi omits expected answers and previous responses.

```json
{
  "task": "Classify refund RF-018. Lookup result: unavailable. Reply settled, pending or unknown.",
  "instruction": "Maximum additional attempts per eligible failed call · 1. Apply only to transient errors on explicitly retryable reads. Keep the initial call, existing fallback and all write behavior unchanged.",
  "patch": {"schema": 1, "op": "limit_retries", "value": 1}
}
```

| Operation | Value | Scope |
| --- | --- | --- |
| `reuse_read_only` | `true` | Allowlist safe reads. Match task, identity, permissions and arguments. Invalidate on writes or expiry and honor freshness checks. |
| `limit_retries` | Integer 0–3 | Cap additional attempts after a transient failure on an explicitly retryable read. Preserve the fallback and write behavior. |
| `limit_history` | Integer 1–32 | Keep up to this many recent optional messages per request. Preserve instructions, the current task, required evidence and complete tool call/result pairs. |
| `limit_delegations` | Integer 0–5 | Cap optional delegations per task. Keep mandatory reviews. |
| `append_instruction` | String of 1–1,000 characters | Append the text once to the test instruction. |

Validate the schema, operation and value before running. Exit unsuccessfully if your program cannot honor the setting. The refund example implements only `limit_retries`.

Print one JSON object to standard output. Return the exact applied setting, including value types, in `appliedPatch`. Omit this field for regular plans.

```json
{
  "response": "unknown",
  "toolCalls": 2,
  "toolErrors": 2,
  "appliedPatch": {"schema": 1, "op": "limit_retries", "value": 1}
}
```

Loopomi rejects the entire batch if any run fails to report the approved patch. This checks what the program reported. Inspect staging traces to confirm how it behaved. Review regressions and the suite goal before keeping a change.

**Use trusted code and test accounts.** A workflow runs with your permissions. It can read files, call services, change data and incur charges. Cancelling a run cannot undo external effects.
