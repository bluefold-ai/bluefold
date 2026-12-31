# Which close calls merit a specialist?

P10 missed a two-way confusion on its last evaluation. That set now belongs to development. Start from the [P10 text control](../expert-loop/), verify its weights and predictions, and use all 1,536 development rows. In exploratory work on those rows, three inner folds missed a known two-way confusion that four and five folds caught. Use four for this study. Never pin an expert to a particular command name.

## Training

Keep four outer folds grouped by source. Within each training split, use four grouped inner folds to collect predictions on unseen groups. Train those probes with the 228 seed examples and no generated pairs. Only count a mistake when the top score is positive and the correct command places second within 50% of the top score. Require at least three real development examples per label and at least two qualifying mistakes per pair. Rank two-way confusions first, then by mistake count and alphabetical order. Train at most 24 specialists.

Generate up to two balanced pairs per expert using the frozen [action catalog](../pair-loop/actions.json) and wording from its training mistakes. Never put these new rows into the primary or another specialist. If generation lacks support, retain the original training rows only. Regenerate the older P8 examples within each outer split as before. Abort on normalized overlap with held-out prompts.

Compare a text refit with word and fragment experts at 25% and 50% routing gaps. Run all four expert configurations again without the new examples, holding the expert list fixed. Keep one specialist per request and the same vote threshold as P10.

## Selection and acceptance

Rank the four augmented candidates by held-out correct, then worst fold accuracy, then menu order (word, fragment, wider word, wider fragment). Require actual expert use in cross-validation, generated examples in the full fit, at least one development fix, no development regressions and warm mean and p95 at most 25 µs. Freeze the best eligible challenger, plan, training examples and weight digests before opening the [new questions](fresh.json). Evaluate even a challenger that trails a control in cross-validation for diagnosis. Do not switch to a different candidate on this cohort.

Use the same 120 independent synthetic English requests for the previous reference, plain refit, selected candidate and its counterpart without new examples. Measure ten alternating warm passes excluding training, loading and command execution. Require 100% on development and new requests with mean and p95 at most 25 µs on each. Require strict gains over the refit in both cross-validation and independent evaluation, an independent gain over the previous reference and no lost independent passes against any control. A tie with the unaugmented experts provides no evidence of a benefit from extra examples. Record the decision, replay and stop repeat trials. Leave the default assistant unchanged.

An independent author prepared five new requests per command for 24 commands. Reserved JSON SHA-256 `305ac76f213ec04130e41ad27ef21966f488eef750cc6ecc8359987a5fd35ad8`.
