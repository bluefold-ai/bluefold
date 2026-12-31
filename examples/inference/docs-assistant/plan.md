# CLI assistant follow-up protocol

Freeze [24 new questions](holdout.json) before changing the instructions. An independent writer used the CLI help and the original questions to cover the same 12 commands twice each. The SHA-256 of the file is `3495bb40347c773b4551f8278d6e8d1fb19189add6fad62d52e01bdf26ca6175`. This tests new wording on known commands. It cannot establish accuracy on all commands.

1. Reproduce the 9/12 baseline on [the development set](questions.json). Use Yoomi to diagnose a failed case, plan a prompt change and score each trial against the baseline. Keep the model, decoding, CLI vocabulary and scoring fixed. No command execution, per-question overrides or answer postprocessing.
2. Try clarifying the rule for selecting an action and, if needed, rewriting the help as a compact action index. Use only the 12 development cases to iterate. Require all 12 correct with no regressions, identical full and cached output IDs, and a warm median first-token time less than half the candidate's full prefill median. Report cache construction separately. Freeze the selected prompt before opening the held-out questions.
3. Compare original and frozen prompts once on the held-out set. Use the same three timing rounds and both cache modes for each. Count each question once. Report fixes, regressions, outstanding errors and both latency medians even if the candidate fails. Apply the same cache checks and Yoomi's strict release gate. Keep the baseline if any check fails. Any further tuning needs a fresh holdout.

## Second round

The first candidate failed. On NEW-05 the full run said `commit` and the cached run said `regression`. The user and model inputs matched. At the first token, changing the prefill boundary reversed the order of two nearly tied logits. The answer outside the command vocabulary suggests a more explicit output instruction may help.

Keep the first result. Move those 24 examples into development alongside the original 12. Try a general instruction to copy a valid command and keep the catalog entries, retrieval, model and both timing paths fixed. Check all 36 on both paths. Require the same correctness, token parity and speed checks as before. Freeze the next candidate before evaluating a [fresh independent set](holdout2.json) once against the original. Its SHA-256 is `fbf52e80030cc567787caeeffd783671236965fdb0bbe538b43942b779169f86`. Show the top retrieval match by itself as a control.
