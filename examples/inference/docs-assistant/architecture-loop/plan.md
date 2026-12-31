# When should Yoomi change the CLI classifier?

Reconstruct the frozen P8 classifier and check its previous predictions. Move its 120 reserved questions into development for 1,296 total. Keep the 228 fixed seeds. In each of four folds grouped by source, rebuild the P8 focused pairs from the older training groups only, excluding the new PAIR group from pair generation. Supply identical training data to every architecture in that fold. Check normalized overlap against every generated batch before scoring the reserved set.

## Fixed menu

1. Refit the P8 text classifier as a control.
2. Learn a local vector for each word and bigram from its training label distribution. Compare requests with normalized label centroids.
3. Learn a latent semantic space from the training term matrix using the leading 256 modes and fit ridge regression in that space.
4. Run the text classifier first, then consult the label vectors on close calls.
5. Use the same two-stage rule with the latent semantic model.

A close call has a top-two gap at most 25% of the positive top score, or tied scores. Override only if the reviewer independently prefers the runner-up with a unique positive score. Record routes, changed answers and regressions on held-out folds. Both vector models are trained locally. No pretrained embedding service or reserved prompts enter training.

## Selection and verification

Rank by total held-out correct, then worst fold accuracy, then menu order. Evaluate the best eligible alternative even when it trails the refit, for a direct comparison. It must improve the previous model on development without losing a pass, meet the 25 µs warm mean and p95 limit, and exercise any second stage on held-out requests. Freeze the choice and model digests before evaluating 120 new synthetic English requests, five per command. Do not select a different winner after evaluation.

To recommend a change require a strict cross-validation gain over the matched refit, a strict gain on the new requests over both the previous classifier and its refit, no loss of prior or refit passes, 100% accuracy on development and new requests, and mean and p95 at or below 25 µs on both. Measure ten alternating warm passes on the reserved set, including routing and any review, excluding training, loading and command execution. Keep the default assistant unchanged. Replay the frozen experiment and verify that a restart trains no new trials.

Reserved JSON SHA-256 `f015407daafde212eb99469350307bda009805dabe79aa85eb700f264b1d9db9`. The independent author checked for normalized duplicates against 1,877 earlier inputs including generated pairs.
