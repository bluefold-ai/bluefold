# Diagnostic challenge after the primary evaluation

All four models answered 120/120 on the [reserved questions](fresh.json). No expert ran. The original promotion decision stands. Keep every program, expert, example, weight and threshold frozen at the [original selection](selection.json).

Ask an independent author for six questions on each side of the nine selected pairs, 108 total. Include shared terminology, previous actions and confusing context. Only the requested action should determine the label. Check pair coverage and normalized separation from all development, seed, generated and reserved questions before scoring. Do not filter questions by predictions.

Compare the same four models, using ten alternating warm passes. Inspect how often the true label comes second, how often the selected pair is present, which cases reach an expert, and how many answers change relative to both the refit and experts without extra examples. Time the routed subset separately. Record all outcomes without changing selection or triggering adoption. The challenge intentionally concentrates on known pairs. It cannot estimate normal traffic accuracy.
