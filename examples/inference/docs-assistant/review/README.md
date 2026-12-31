# Can Qwen3 review the same requests more accurately?

The new classifier corrected all four outstanding development errors without losing a pass. It fixed two more on 72 new synthetic questions. **Two mistakes remain.** The default release check still blocks the change.

| Cases | Correct, previous → candidate | Qwen3 calls per version | Mean warm latency | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| 456 known | 452 → 456 | 66 | 1.82 → 1.81 ms | 12.16 → 12.14 ms |
| 72 fresh | 68 → 70 | 47 | 8.23 → 8.09 ms | 16.29 → 15.98 ms |

The [previous lexical classifier](../confidence/) and 0.4 threshold stayed fixed. On each escalated request, two linear classifiers share one frozen Qwen3 forward pass. The winner gives equal weight to the mean representation of the question and the final token representation. No extra generation or model call is required.

We reserved [72 questions](fresh.json) before selection. The same assistant authored them with knowledge of the previous failures. The four earlier misses shaped the [20 contrast examples](contrast.json) and the search, but their exact texts stayed out of training. The selected classifiers used the original 228 synthetic pairs, 384 earlier questions and two copies of the 20 contrast examples. The lexical stage still uses the original 540 examples. The [selection recording](selection.json) includes the finalists, weight digest and timings. Development accuracy includes training and selection cases.

We froze the selected weights before evaluating the fresh questions. The [measurements](measurements.json) alternate order on each request with resident models on an Apple M4 Pro. After a warmup pass we measured two development passes and five fresh passes. Treat the small latency difference as comparable performance. The old and new routes escalated the exact same requests.

The new route recovered registration of an existing model directory and job setup before approval. Both versions missed downloading a checkpoint in advance and generating sample records for a tutorial. The candidate answered `check` for both. All generated commands remained suggestions.

## Reproduce the scorecards

From the repository root with Yoomi installed, replay into a new project. The second command exits 1 because of the two unresolved cases.

```sh
E=examples/inference/docs-assistant
python "$E/review_route.py" replay-528
python -m yoomi regression --project replay-528 --baseline prior-new --candidate review-new --show-case-ids
```

The replay checks the [report](report.json) and creates a 528-row queue in `next.jsonl`. The first two entries are the failures. Labels are kept in a separate file.

With the [local MLX setup](../model-study/#refit-on-apple-silicon), add `--rebuild` to the first command to regenerate and verify the weights. Try `python "$E/ask.py" --variant review-456 --weights replay-528/review.npz --inspect "Can I query the model in my shell?"`. For a new search, use `review_route.prepare(folder, model_dir)` then `review_route.run(project, folder, archive)` in a disposable checkout. Use pathlib paths to a new feature folder, Qwen2.5 snapshot, new project and previous confidence.npz. The search rewrites the selection recording. Reserve fresh questions before tuning further.
