# Follow-up control for label length

The first development run never emitted TRANSFER at six steps. At 24 steps it emitted that label 18 times, using five tokens per reply. CARD and CASH used three tokens. A token limit can therefore penalize a change in the mix of labels even when no extra explanation is generated.

Before fitting another model, fix one more comparison. Use A, B, C and D for the same four intents in the original order. Substitute the codes in the training targets and instructions, with no other change to the [first protocol](plan.md). Compare each new fit only against this encoding’s own 6-step baseline. Use the same development tickets to diagnose the effect of the encoding. This is exploratory, and the prompt and targets both change.

The first search rejected both candidates and never used the independent CSV for scoring. Keep that split reserved for a qualifying winner. No further changes or retries after this control. If neither candidate qualifies, keep all 80 test tickets unused. Check observed token counts rather than assuming equal costs.
