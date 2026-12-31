# Order fulfillment → FIFO relay

**Only the cold trial qualified for review.** The transferred policy completed
three more reserved queues but exceeded the six-call limit on one of them.
Both preserved every baseline pass and neither duplicated a delivery.

| Trial | Development | Held out | Held-out calls | Peak per queue | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Stop on timeout | 3/8 | 2/9 | 34 | 4 | Baseline |
| Cold · retry reads | 4/8 | 3/9 | 37 | 5 | Review |
| Transfer · check receipts on timeout | 8/8 | 6/9 | 47 | 7 | Blocked |

The [order agent](../../improvement/workflow/) supplied development decisions
for four recovery policies. Its selected policy, `reconcile`, moved ahead of
`reads-only` in the transfer order. Both arms had one trial. The [relay](../agent.py)
ran each policy against fresh local queues, with the same cases, scoring and
limits. Both development selections closed before the joint validation check.
No source case, tool state or validation score determined the order.

In `receipt-delayed`, the worker took two calls to deliver the first message.
It peeked at the second message, then publication timed out before delivery.
The first receipt lookup timed out too. The next lookup confirmed the message
was missing. Republishing succeeded on call seven. The queue passed the
delivery checks, but this peak cost blocked the policy. No second candidate
was tried after validation.

Run from the repository root with Python 3.11 or later. These commands execute
the simulation and check it against the [saved report](report.json). No model
or external service is needed.

```sh
python -m examples.transfer.agent
python -m pytest -q tests/test_transfer_agent.py
```

The [frozen plan](plan.md) specifies the retry rules. Each [reserved row](held_out.json)
lists a queue ID, starting depth and faults on the second message. `lost` hides
a successful publication. All other faults precede the operation. The examples
assume a single worker and accurate receipts. Use fresh validation data for any
further tuning.
