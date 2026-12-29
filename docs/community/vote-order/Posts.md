# Vote order experiment · Draft posts

Attach the PNG files directly. The default link preview describes a different experiment.

## X · Single post with 00-vote-order.png

I reversed the order of Qwen's answers on 16 math problems.

3 samples per problem → 8/16 dropped to 5/16
5 samples per problem → 8/16 rose to 10/16

Our scorer picks the first tied answer. Try the replay in Loopomi.
https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order

## Alternative two-post thread

### X · Attach 01-three-samples.png

Our LLM eval went from 8/16 to 5/16 when we reversed three recorded Qwen outputs per question.

Same 10,273 tokens. No new model calls.

Our scorer takes the first answer among the tied leaders.

Replay it in Loopomi
https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order

### X · Reply with 02-five-samples.png

With five samples, reversing the order moved the score the other way, from 8/16 to 10/16.

One small recording, two different swings. Would you count a tie as an abstention?

Star Loopomi to keep the open-source eval tools handy.
https://github.com/bluefold-ai/bluefold

## LinkedIn · Attach 01 and 02 in order

How much of your LLM score comes from a tie-breaker?

While building Loopomi, we replayed Qwen2.5 1.5B Instruct outputs on 16 arithmetic problems. We took the first three outputs for each problem and reversed them before voting. The score dropped from 8/16 to 5/16. Same responses, same 10,273 tokens.

Look at Q08. One output failed to parse. The other two answers were 70 and 56. With one vote each, the first valid answer won. Reversing the list turned a correct answer into a miss.

With five samples per question, the score moved the other way, from 8/16 to 10/16. This tiny replay tells us how sensitive our scoring rule is. It can't tell us which order is better in general.

We built Loopomi so you can see exactly which cases changed. Try switching from 3 to 5 in the browser. No install or GPU needed.

https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order

If you'd like to run your own evals, you can star the open-source project here.
https://github.com/bluefold-ai/bluefold

## r/LocalLLaMA · Use the current Project Showcase thread

I'm a maintainer of Loopomi, an open-source desktop app for inspecting model and agent evals. I wanted to see which answers changed when I changed the scoring rule, without paying for another inference run.

Here's a browser replay of Qwen2.5 1.5B Instruct on 16 arithmetic questions, recorded with llama-cpp-python. Reverse the first three samples per question and the score drops from 8/16 to 5/16. On Q08, one output failed to parse, so 70 and 56 tied. Our scorer takes the first answer among the tied leaders. Switch to five samples and the overall score moves in the opposite direction.

You can inspect every changed answer in the [replay](https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order), download the data, or run the [Python example](https://github.com/bluefold-ai/bluefold/tree/main/examples/paper-to-experiment) offline. The [source](https://github.com/bluefold-ai/bluefold) is public.

How do you handle ties in your own local evals? I'm considering reporting both the score and the number of cases where a tie could change correctness.

## Image descriptions

- 00 · Each column is one math problem. Reversing the three recorded samples for each problem turned Q08, Q10 and Q15 into misses. Reversing five samples instead fixed Q07 and Q12. Ties go to the first tied answer.
- 01 · Loopomi scores the same three recorded outputs per question in two orders. The score falls from 8/16 to 5/16. On Q08 the winning answer changes from 70 to 56.
- 02 · With five samples per question the score increases from 8/16 to 10/16 when the order is reversed. The Q07 winner changes from 75 to 105. Both orders use 17,220 tokens.

## Replay links

- [Three samples, Q08](https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order)
- [Five samples, Q07](https://bluefold-ai.github.io/bluefold/paper/?k=5&q=Q07#order)
- [Browser scoring code](https://github.com/bluefold-ai/bluefold/blob/main/site/paper/experiment.js)
