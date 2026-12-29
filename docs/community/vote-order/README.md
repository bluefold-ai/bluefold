# Does vote order change the score?

We replayed Qwen2.5 1.5B Instruct answers on 16 math problems. For each problem, we took the first three or five samples and counted votes in both directions. The most frequent parsed integer wins. A tie goes to the first of the tied answers. Unparsed outputs abstain.

![Reversing the first three samples changed the score from 8/16 to 5/16. Reversing the first five changed it from 8/16 to 10/16.](00-vote-order.png)

| Samples per question | Tokens in either order | What changed | Inspect a tie |
| --- | ---: | --- | --- |
| [3 samples](01-three-samples.png) | 10,273 | Q08, Q10 and Q15 went from correct to incorrect. | [Q08 in the replay](https://bluefold-ai.github.io/yoomi/paper/?k=3&q=Q08#order) |
| [5 samples](02-five-samples.png) | 17,220 | Q07 and Q12 went from incorrect to correct. | [Q07 in the replay](https://bluefold-ai.github.io/yoomi/paper/?k=5&q=Q07#order) |

Both comparisons use the [same recording](../../../site/paper/recording.js). They show how the [tie-breaking rule](../../../site/paper/experiment.js) affects these questions. One small recording cannot establish which order works better in general.

[Run the experiment locally](../../../examples/paper-to-experiment/README.md) · [Draft posts and image descriptions](Posts.md)
