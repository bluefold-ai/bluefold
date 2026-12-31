# Order fulfillment experiment

Plan fixed before the first validation run against Yoomi at `533cec0`. Run the
same deterministic Python agent on fresh in-memory shops. The only change is
its timeout policy. No model, account, real order or external service is used.

Read the requested quantity and available stock. If there is enough, reserve
that quantity once and send one confirmation. Each write has a non-idempotent
effect. A timeout can hide a committed write or precede it. A receipt lookup
is authoritative, reads are consistent and no other actor writes to the shop.

Score each case by the answer, remaining stock, exact ordered effects and
successful tool sequence. Include every attempted call, even timeouts and
receipt checks. Maximize the percentage of cases passing all checks. Reject
any lost pass, any duplicate write or more than six calls on any order. This
allows the normal four calls plus one receipt lookup and one retry. There is
no accuracy target. Do not change the limits after inspecting the results.

Start with no retries. Try these four policies in order, all with a single
retry for a timed-out read.

1. Stop on write timeouts.
2. Retry timed-out writes once without checking their effects.
3. Verify every write by receipt, retrying a missing write once.
4. Check the receipt only on a write timeout, retrying a missing write once.

Use eight development orders covering controls and failures at order lookup
or reservation. Reserve nine other orders for inventory and notification
failures, including a combined failure. Include repeated timeouts beyond the
retry allowance. Keep inputs distinct across both sets. They are hand-built
by the same author and are not a sample of customer traffic.

After selection closes, evaluate just the baseline and selected policy once
on the reserved orders. Apply the same rules to that pair. Publish the result
even if blocked. Subsequent replays are reproducibility checks only. Use a
new reserved set for any further tuning.

The frozen Git blob for [the runner](../workflow.py), including the candidate
policies, development fixtures and checks, is
`b79c0faccaad17f3d681de9da2252665672d6abc`. A second timeout on the same
operation ends the run as unresolved. This includes failed write retries.
