# Can past expert wins help route the next request?

Move both P12 cohorts into development and keep each source together. Rebuild the previous text refit and verify its predictions on all 1,992 rows, including its development misses. Use the existing seeds and fold-specific P8 supplements. Reserve two new English evaluations before training.

## Learn inside each training split

In each of four outer folds and in the final fit, repeat P12 discovery using only that training portion. Reconstruct earlier rounds in source order. After four initial groups, train on the prefix and score the next two groups, then expand the prefix. Each historical case contributes at most once. Use the original seeds and documented actions for these probes. Exclude derived P8 supplements from probes. Cache historical results locally by training and evaluation content, groups and recipe. Do not reuse a global list across folds.

Track successful and harmful overrides and review counts for each pair at 10%, 25%, 40%, 50% and 75% relative score gaps using the standard 25% vote. Retain previously helpful specialists even when they fall off the current shortlist. Prefer the narrowest loss-free gap recovering the most errors. Default to 25% for sparse evidence, narrowing or dropping an expert when historical losses require it. Keep the support floor of three per label, at most 24 specialists, one review per input and two positive content words for an override. Refit weights on training data only.

Compare the plain text refit, adaptive routing with standard or cautious (50%) votes, and their controls without generated contrasts. Select only trained adaptive challengers by grouped accuracy, worst fold and menu order. Require active reviews, development fixes with no losses, and warm mean and p95 within 25 µs. Freeze selection, weights, routes and controls before scoring either evaluation, even if a control leads. No reselection.

## Validate once

Score 120 general requests (five per command) and 54 matched pairs (six per previously identified confusion). Check normalized separation from each other and training. Compare against the previous text reference, the expanded text refit, the same routes without contrasts and the same trained specialists with a fixed 25% gap. Also score the fixed-gap policy with revived experts switched off. Attribute gains separately. Report accuracy, pairs with both answers correct, overrides, regressions, abstentions and timing. Use ten alternating warm passes excluding loading, training and command execution. Inspect routed requests separately.

Require a strict cross-validation gain over the text refit, 100% accuracy, improvement over both text references on each cohort, no lost passes versus any control and warm mean and p95 within 25 µs. Require a gain over fixed routing on at least one cohort to credit adaptive gaps. A failed gate blocks adoption. Keep the default unchanged.

General SHA-256 `23914333d31b3397ae77af22f0cefb090c455b2b51561ee6ebd72f4aa8fd1adf`

Targeted SHA-256 `1cc60978b08dc516d33e79f0a28569bc0fb962c8eee745834d9ca7110f110372`

## Development amendment before either evaluation

The [initial development run](initial.json) found no eligible candidate. The standard vote lost HARD-054 and HARD-071 when refitting on the full development set. The cautious vote still lost HARD-071. No evaluation was run.

Add a training-only safety check to the same search. For each outer training portion and the final fit, check the refitted specialists against correct answers of their own text primary. A harmful override rules out its gap and wider ones for that pair. Recalculate the best remaining limit using historical scores, removing a pair if no safe limit remains or a revived pair loses all support for its revival. Repeat if removing a pair changes the selector. This check can only restrict an intervention. Keep all original selection and evaluation criteria. Freeze the amended model before either evaluation. Report the first failed attempt alongside the second, since the development results informed this amendment.
