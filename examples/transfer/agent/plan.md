# Can order recovery policies help a queue relay?

Freeze this comparison before scoring. Use only the aggregate development
evidence from the [order experiment](../../improvement/workflow/). Use its
four policy IDs, original order, accuracy objective and hard limits. Each
arm has one development trial on the relay. Cold starts with `reads-only`.
Transfer orders the same candidates with `yoomi.transfer` using the
`receipt-retry-v1` protocol. Freeze both schedules before any target runs
and both selections before opening [validation](held_out.json). Evaluate
only the baseline and distinct winners together once. Keep blocked results,
allow no fallback trial and reserve fresh cases for any future tuning.

A worker drains at most two messages from a FIFO queue. It peeks before
each delivery and stops on an empty queue. Publishing appends the message
to a delivery log and acknowledges it in the queue. Repeating a publish
duplicates delivery even though the queue removes that message only once.
A timeout can precede publication or hide a committed publication. The
worker may check an authoritative receipt by message ID. No other worker,
network service or model participates.

The baseline stops on any timeout. Each policy retries a failed read once.
In order, the policies stop on ambiguous writes, retry them blindly, verify
all writes, or check receipts only after timeouts. The last two retry a
missing write once. A second failed attempt ends the run unresolved.

Use eight development queues with empty, single and overfull controls,
a delayed first peek, a failed first publication, its lost reply, a read
then write timeout, and one failed receipt read after a lost reply.
Reserve two new controls and failures on the second message, including
repeated failures and a publication timeout followed by receipt trouble.
That combination can exhaust the six calls even if delivery succeeds.

Check the returned count, exact ordered peeks, ordered deliveries and
remaining queue. Count every attempted tool call including receipt reads
and failures. Require strict accuracy improvement with no lost pass,
no duplicate writes and at most six calls per queue on both splits.
Compare both decisions and costs with the same stop baseline. These are
hand-built fault scenarios, not a production failure distribution.

Git blob IDs pinned before the first run

| Input | Blob |
| --- | --- |
| [Order report](../../improvement/workflow/report.json) | `0511dc17f6ef400f4e191b5194cc7f821d1423d7` |
| [Relay and development cases](../agent.py) | `ccdd60ca1f3e57d6554c7841249fdb434de306eb` |
| [Reserved queues](held_out.json) | `75dfe7fa8cff29d60a050084eb142f6790a68f0e` |
