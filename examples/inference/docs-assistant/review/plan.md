# One-pass review

Preserve the lexical classifier and 0.4 cutoff. Compare Qwen3 pooling and ridge penalties, with optional reuse of lexical scores and earlier training examples. No extra encoder calls. Keep the previous 72 questions out of fitting and use them only for development selection. Require zero regressions on 456, then maximize fixes. Favor simpler classifiers on ties. Test once on 72 synthetic questions authored with knowledge of prior failures before selection. Use alternating warm timings on identical requests. Check accuracy, mean time and tail latency. No release.
