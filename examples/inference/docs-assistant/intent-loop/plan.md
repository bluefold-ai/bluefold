# Can an expert separate a current request from background?

Use the P11 text refit as the previous experimental reference. Its reserved and diagnostic questions now belong to development, bringing the total to 1,764. Verify all reference predictions and the primary digest. Keep the original seed and regenerate the older P8 supplements separately in each training split. Keep the entire previous diagnostic set together as one source group.

## Training and selection

Inside four grouped outer folds, repeat P11's discovery using four grouped inner folds. Generate matched requests from supported actions with shared background, varying both tense and clause order. Fit a small linear clause selector from these role annotations. Each specialist learns word, action and object cues for only its two commands. Do not change the primary classifier with generated intent examples.

Compare a plain refit and two whole-query P10 word experts at 25% and 50% routing gaps with three intent configurations. Include their three matched controls without generated contrasts or clause selection. Use 25% routing with 25% and 50% vote thresholds, then 50% routing with a 25% vote threshold. Require two distinct positive content words to override. Keep the first choice on ambiguous clause selection, insufficient evidence or a weak vote.

Rank the three trained intent challengers by held-out correct, worst fold accuracy and menu order. A candidate must have generated examples and active reviews, fix previous development mistakes without losing passes and meet the 25 µs mean and p95 classification budget. Freeze the best eligible challenger, its control and all training records before either evaluation. Measure the challenger even if a control leads cross-validation. No second selection.

## Two independent evaluations

Use the same four models on both new English sets. The [general set](fresh.json) contains 120 synthetic requests, five per command. The [targeted set](challenge.json) contains 54 matched pairs across the nine previously identified command pairs. Each adjacent pair shares a situation and changes the desired action. Report individual accuracy, pairs with both answers correct, overrides, agreements, abstentions and losses against each control. Check normalized separation from training and between cohorts. Score with ten alternating warm passes outside training, loading and actual command execution. Time expert calls separately.

Retain the existing quality target of 100%, a 25 µs warm mean and p95 limit and zero lost passes. Require a strict cross-validation gain over plain retraining, independent gains over the previous reference and plain retraining on both sets and no lost passes versus the matched control. The two cohorts have different sampling rules. Never pool them to decide adoption. Block on a failed gate and leave the default unchanged.

General SHA-256 `020e0e74123e857207ab6223e7ddecad2cce8d5f190c399b9e822fb7508e8143`

Targeted SHA-256 `2925217cb43b9204b7a7ab9fefaa91a86f88c91af038c9f948662f412538ec39`
