# When should a pair of commands get its own classifier?

Use [P9's plain text refit](../architecture-loop/) as the previous experimental reference. Check its frozen weight digest and predictions. Move P9's last 120 questions into development for 1,416 total. Compare an identical text refit with four specialist variants. Keep the 228 seeds and regenerate P8's training pairs from the older sources in each outer split, excluding PAIR and ARCH from generation.

## Discover pairs and train specialists

Use four outer folds grouped by source. In each training portion, run three more grouped folds of the text classifier to discover mistakes where the runner-up was correct. Include the fixed seeds only on the training side. Exclude all generated examples from discovery. Never use outer test errors or reserved questions to pick a specialist. Redo discovery on all development groups for the final fit.

Rank unordered command pairs by these mistakes, breaking ties alphabetically. Keep up to 24 pairs with at least three real training examples on each side. Each binary classifier sees only its two labels. Compare word and adjacent word features with a model using words and within-word character fragments. Use smoothed log frequency ratios, with at most 128 cues for either label.

Try each expert type with a maximum top-two gap of 25% or 50% of a positive winning score. Only the expert matching those two labels can vote. Keep the first choice when the score is nonpositive, an expert is absent or its net vote is less than a quarter of the total absolute evidence. Abstain on a tie or no evidence.

## Selection and acceptance

Rank by held-out correct, worst fold accuracy, then menu order (word, fragment, wider word, wider fragment). Measure all configurations on development. Freeze the highest ranked specialist that actually ran in cross-validation, fixed previous mistakes, lost no development passes and met the latency budget. Even if the refit leads in cross-validation, evaluate the eligible challenger for diagnosis. Freeze the selection, expert list and weight digests before opening 120 new synthetic English requests, five per command. Never swap candidates on that cohort.

Require strict gains over the matched refit in cross-validation and on independent questions. Require an independent gain over the previous model, no lost passes against either control, 100% development and independent accuracy and warm mean and p95 classification latency at most 25 µs on each. Measure ten alternating passes on new questions including routing and expert work. Exclude fitting, loading and command execution. Keep the default assistant unchanged. Verify replay and stop repeat trials.

Reserved JSON SHA-256 `d23de55901eb5970341d9c59adf390a4e9052980f661ca905d0b63fd3fb4d4c7`. The independent author found no normalized duplicates within the new set or against 1,999 distinct earlier inputs, including fold-specific generated samples.
