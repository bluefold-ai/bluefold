# Which writes can an agent safely retry?

Run from the checkout root with Python 3.11 or later. This executes a local
order agent and its tools from scratch. No live service or model is needed.

```sh
python -m examples.improvement.workflow
python -m pytest -q tests/test_improvement_workflow.py
```

**Decision for review.** Checking a receipt after a write timeout improved
held-out completion from 2 to 7 of 9 orders. All earlier passes survived.
The agent used 40 calls instead of 26 and stayed within six per order.

| Policy | Development passes | Calls | Peak per order | Duplicate writes |
| --- | ---: | ---: | ---: | ---: |
| Stop on timeout | 2/8 | 18 | 4 | 0 |
| Retry reads | 4/8 | 25 | 5 | 0 |
| Also retry writes blindly | 5/8 | 30 | 5 | 1 |
| Verify every write | 6/8 | 39 | 8 | 0 |
| Check receipts on timeout | 6/8 | 32 | 6 | 0 |

For example, in `reserve-lost-reply` the shop reserves two units before
the reply disappears. Blind retry leaves four units in stock. Checking
the receipt first leaves the correct six. Both agents report success. The [runner](../workflow.py) checks the final stock,
ordered effects and tool trace alongside the reply.

The [reserved inputs](held_out.json) list the order ID, quantity, starting
stock and timeouts in order. A bare tool name fails before its effect.
`notify-after` hides the reply after committing a notification. Only the
baseline and winner see those cases. Both fail when inventory or notification
times out twice. The latter leaves a reservation without a confirmation.
This simulation assumes reliable receipts and has no rollback or concurrency.

See the [plan](plan.md) for the frozen search and [report](report.json) for
the first result on Python 3.12.12. These hand-built cases exercise recovery
logic. They do not estimate production reliability. To adapt the experiment,
replace `Shop.call` and `passed` together, preserve paired starting states
and reserve fresh cases before comparing policies again.
