# Compare changes across agents, post-training and inference

Set a goal, choose what must stay true and give Yoomi a trial budget. By default every passing case stays protected. Yoomi returns a decision for review and leaves deployment to you.

## Start with a predictor

This example cleans up inconsistent status labels. It runs locally from this checkout on Python 3.11 or later. Replace the first function with your current predictor and each builder with a function that returns a new predictor.

```python
from yoomi.experiment import Case, Goal, run

report = run(
    str.strip,
    {"normalize": lambda: lambda text: text.strip().lower()},
    development=[Case("d1", " Open ", "open"), Case("d2", "closed", "closed")],
    validation=lambda: [Case("v1", "PENDING", "pending"), Case("v2", "hold", "hold", required=True)],
    goal=Goal(target=100),
    budget=1,
)
assert report["decision"] == "review"
assert report["progress"]["validation"]["targetGap"] == 0
```

For a fitted model, run `python -m examples.improvement.custom`. The [request router](custom.py) builds two indexes on CPU. A limit of six comparisons per request selects the smaller index at 4/6 correct on development. Nine allows the larger one at 6/6. Three leaves the baseline in place and keeps validation closed. The two winners use different small validation sets. This demonstrates the effect of a limit on selection.

## Choose what counts as success

| What you want | Goal |
| --- | --- |
| Improve accuracy by at least 3 percentage points with no extra calls | `Goal(min_gain=3, max_increase_pct={"calls": 0})` |
| Keep accuracy at 100% while bringing calls under a cap, even if accuracy is already perfect | `Goal(target=100, maximums={"calls": 6}, satisfy=True)` |
| Reduce latency by at least 5 ms, allowing one ordinary regression and requiring 98% accuracy | `Goal("p95Ms", "minimize", min_gain=5, minimums={"accuracy": 98}, max_regressions=1)` |

- **Default search.** Improve the current best strictly. A target stops the search when met and must also be met on validation. A positive `min_gain` requires that much improvement over each split's original baseline, even when the baseline already meets the target. It uses the units of the chosen metric.
- **Meet requirements.** With `satisfy=True` the first candidate meeting the target and all constraints qualifies. This also permits a worse primary value within target if fixing another constraint. The same rule applies on validation. Set a target and omit `min_gain`. A compliant development baseline needs no trials.
- **Protect cases.** The default preserves every current pass, including earlier fixes. A positive `max_regressions` switches to counting losses against the original baseline of each split. The allowance resets on validation and never compounds across trials. Mark critical cases `required=True` to insist they pass regardless of the allowance. The predictor API reserves `requiredFailures` for this check. Every candidate must still pass at least one case.

## Connect a workload

- **Inputs.** Use a unique text ID and JSON-compatible input for every `Case`. Predictors get an input copy. Only the check gets the expected answer. Repeated IDs and identical JSON inputs are rejected within or across splits. Keep equivalent requests, training examples and related groups separate yourself.
- **Scoring.** The default check uses Python equality. For structured responses, provide a boolean `check(prediction, expected)` and `metrics(predictions)` returning named numbers such as peak calls or p95 latency. The latter receives a tuple in case order. Report each metric on both arms. [Batch jobs](#use-your-own-evaluator) may supply their own measurements directly.
- **Search.** Each named builder runs at most once. After the initial candidates, an optional `propose(state)` can return a fresh `(name, builder)` pair or `None` to end proposals. If a historical recommendation fails, other recommendations wait until local alternatives and proposals run out. Omit the candidate mapping to plan directly from the baseline. The planner gets a copy of the goal, remaining budget, baseline, current metrics, selected name, failing development IDs and trial history. It never receives validation results. [See an adaptive message delivery example](../../tests/test_experiment.py).
- **History.** For optional cross-project ordering, pass [a project history](#when-to-reuse-experience) to `run`. Use `history.plan(builders, goal=goal)` to preview the order. Use a new protocol for changes to grading, critical-case policy or method meaning. [How matching works](../transfer/#what-gets-remembered).
- **Validation.** Supply a zero-argument loader for fresh cases. It runs only after a winner qualifies. The same fitted predictor is reused. Without a loader a qualified winner stays at `needs_validation`. See `progress` for remaining failures, missed limits, the gap to the primary target and counts of development rejection reasons. Always check `decision`, even if the gap is zero.

Use trusted, synchronous callbacks with no external side effects. They run in your process. Build independent predictors. Yoomi rejects direct reuse of a callable model instance or its bound methods. Separate closures can still share mutable state or overwrite a checkpoint. Retain any artifacts you need and set time and cost limits in your runner. The trial budget counts candidate evaluations on development. Baseline and validation work are additional.

## When to reuse experience

Run `python -m examples.improvement.applicability` to try [three date parsers](applicability.py) on synthetic imports. The example runs on CPU with a temporary history file.

- **First import.** Two US invoice projects favored a month-first parser. A booking project disagreed but shared only one of three attributes, so it contributed no votes. Yoomi tried the month-first parser first and reached 3/3 on fresh invoices with one development trial.
- **Changed conditions.** UK invoices still matched two of three attributes. The recommended parser failed to improve locally. Yoomi skipped the second month-first variant and spent the last trial on the untried day-first parser. The final check compared that winner with the baseline on independent cases and found 3/3 correct, up from 1/3.

For your own workload, describe each project with a few comparable text attributes known before evaluation. Use the same private file for participating projects.

```python
from yoomi.experiment import History

history = History(
    "ink", "iso-date-v1", "date-history.json",
    context={"field": "invoice date", "format": "csv", "region": "US"},
)
# Pass history=history to run() on both source and target projects.
```

With `context`, the defaults ask three questions before Yoomi reorders a trial.

- **Are the projects comparable?** The protocol and full goal must match. Similarity counts matching attributes divided by all distinct attribute names across both projects. The default minimum is 60% (`min_similarity`). Records expire after 90 days (`max_age_days`).
- **Is the track record convincing?** Each method needs decisive development outcomes from at least two other projects (`min_projects`). At least 75% of all matching trials of that method must qualify (`min_agreement`). An improvement short of the target counts toward the denominator but supplies no decisive vote.
- **Has this already failed here?** A recent failure in the same project and context vetoes a recommendation. If a recommended method fails development or misses the target during the run, `report["fallback"]` records what happened and the new order. Validation stays closed until selection ends.

Compare `report["plan"]["applicability"]` and `report["plan"]["evidence"]` with the actual trials in `report["history"]`. Similarity and agreement describe past observations. They cannot guarantee a gain on new data. Put essential compatibility requirements in the protocol, and keep validation results out of the context. Omitting `context` retains the earlier [protocol and goal matching](../transfer/#what-gets-remembered).

## Run the cross-workload check

Three different workloads used the [same search engine](../../yoomi/improvement.py) unchanged. Each supplies its own actions, measurements and limits. Run the following from the repository root with Python 3.11 or later. It executes the local order workflow and rescores the recorded training and inference evidence. Add `--json` for full reports.

```sh
python -m examples.improvement
```

| Workload | What the search tried | Evidence and decision |
| --- | --- | --- |
| [Multi-step order agent](workflow/) | Four recovery policies for a local shop with simulated timeouts | Checking receipts after uncertain writes raised held-out completions from **2/9 to 7/9**, with no duplicate writes. Calls rose from 26 to 40, within six per order. **Review.** |
| [Model post-training](finetune/) | Six real SmolLM2 adapter fits across two label encodings | With intent names, 24 steps raised development hits from **39/80 to 64/80** but lost 3 passes and used 32 more tokens. Short codes equalized token counts but still lost passes. **Keep the baseline.** Neither search consumed the reserved split. |
| [Inference](serving/) | Two lengths of cached prefix on SmolLM2, Apple M4 Pro | Held-out median warm time to first token fell from **40.331 to 12.1235 ms**. All 24 token sequences matched. Setup took 36.971 ms separately. **Review.** |

A review decision leaves the current system unchanged. These checks show that the same selection rules can work across different tasks. Each policy, training recipe and cache still needs evidence on its intended workload.

[Compare a default first trial with a trial chosen from another project’s history](../transfer/).

## Replay three earlier experiments

Run from the repository root with Python 3.11 or later. The replays read saved answers and timings offline.

```sh
python -m examples.improvement.assistant
python -m examples.improvement.recordings
```

| Change | Objective and limits | Result |
| --- | --- | --- |
| [CLI Assistant search](assistant.py) | Raise accuracy to 100% without more model calls | 84 → 96 correct on 96 development questions. On 48 held out, 26 → 31 with 7 fixes and 2 regressions. **Blocked.** |
| [SmolLM2 training](../post-training/banking77/) | Compare 12 and 24 training steps on the same 80 tickets | 62 → 64 correct, 9 fixes and 7 regressions. **Keep the baseline.** |
| [Qwen2.5 prefix cache](../inference/prefix-cache/) | Minimize warm time to first token with exact token parity and 100% accuracy | On an Apple M4 Pro, the median fell from 142.135 to 13.008 ms over 72 timings per mode. All 24 replies matched. Cache setup cost 141.918 ms separately. **Needs independent validation.** |

The [training and cache adapters](recordings.py) derive the scores from the recorded cases. The [CLI study](../../docs/cli-assistant-study.md) replays one previously selected search change. These recordings cannot establish a gain on a new workload.

To inspect the same 144 questions in the [desktop app](../../docs/desktop.md#goal-based-experiments), run `python -m examples.improvement.assistant --desktop > cli-cases.json`. Import the file, leave project history off, set the accuracy target to 100, trial budget to 1 and **Max rise %** for `calls` to 0. The two regressions on validation block the revision even though it solved all 96 development questions.

### Train a new CLI classifier on desktop

Run `python -m examples.improvement.assistant --training > cli-training.json`. In [**Train models**](../../docs/desktop.md#train-models), import the file, leave **Generate candidates** on and choose **Start training** with the import defaults. This fits a new CPU classifier on the [archived study splits](../inference/docs-assistant/model-study/plan.md). It uses 228 training examples, 216 development questions and 96 reserved questions. The baseline is a word classifier trained on the same 228 examples. The original assistant and its stored predictions do not participate.

In this retrospective exercise, raising the vocabulary limit from 512 to 1,024 improved the development total from 155/216 to 159/216. It fixed ten answers but lost six previous passes. A two-trial budget stops here and keeps the baseline. With the default eight trials, Yoomi proposes a repair on trial three.

| Model | Development | Fixes kept | Baseline passes lost | Reserved |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 155/216 | — | — | 54/96 |
| Wider vocabulary | 159/216 | 10 | 6 | Skipped |
| Disagreement review | 165/216 | 10 | 0 | 58/96 |

On disagreements the reviewer compares the two labels using how often each term appears in training rows for each label, weighted by inverse document frequency. It switches only when the new label has stronger support. This keeps the ten fixes and recovers all six passes. The model stores 512 baseline features, 743 challenger features and 743 evidence entries. Its prediction function uses no case IDs or development answers. On the reserved split the selected model fixed four answers with zero regressions. These results describe this small classifier on archived data. Use new cases for a fresh evaluation.

For your own predictors, return `yoomi.experiment.Repair(name, build, source)` from the proposal callback, where `source` names a rejected trial with fixes and regressions. If you measure models yourself, call `search.consider(name, measurement, repair_of=source)`. The [same per-case requirements](../../docs/api.md#train-models) apply to both. Your builder decides how to repair the model.

To actually refit the CLI Assistant’s lexical classifier on CPU, install the development dependencies and NumPy, then run the following check. It uses saved baseline replies. The candidate fixes all three development misses but trades three old passes for three new ones on 72 reserved questions.

```sh
python -m pytest -q tests/test_improvement_assistant.py -k refit
```

## Research a plateau

`yoomi.auto_research.diagnose(report)` looks at development results only. It counts consecutive rejections, checks binding limits and separates remaining failures another trial solved from those every trial missed. If most misses were solved somewhere, test whether a router or a different workflow can recover them. For persistent misses, consider representations, training or the base model. A resource constraint suggests measuring the inference path before profiling kernels.

`auto_research.plan(report)` lists the hypothesis, test, risk and supporting references for each method after three consecutive rejections or exhaustion of ordinary candidates. You can also pass `Search.feedback()` and set `exhausted=True` when the proposer runs out. Set `library=True` to match the local Research library or `public=True` to search the paper index with fixed topic phrases. Search never sends the case data or the report. The sources provide context for a fixed set of experiments. A match says nothing about whether an approach works on your cases.

For a new round, register just the local builders you trust. Use the current development winner as the new reference. The [CLI Assistant study](cli_research.py) uses this pattern.

```python
from yoomi import auto_research

report = auto_research.run(
    current_predictor,
    {"selective": build_disagreement_router, "rerank": build_reranker},
    previous=previous_report,
    development=development_cases,
    validation=load_fresh_cases,
    budget=2,
)
```

The allowed method names are `tfidf`, `ridge`, `selective`, `rerank`, `catalog`, `encoder` and `profile`. The runner intersects the plan with your builders, skips previously attempted research methods and respects the mapping order and budget. For structured outputs supply the same `check` and `metrics` as before. The new round uses the same goal settings, with relative limits measured against the new reference. The independent check opens at most once, after selection. A passing decision still needs human review.

Keep the grading protocol and development set fixed. New experiment reports contain a development fingerprint and hashed validation IDs and inputs. Research checks these against the supplied report and carries previous exclusions forward. Treat the report as private. For non-JSON references the fingerprint omits the expected values. Older reports and native feedback without fingerprints only support comparing case counts and failures. Start a new study if an older report already used validation without recording its split. Independent runs cannot detect overlap with reports you omit. Never reuse a published test set as fresh evidence.

### Run the CLI Assistant study

From the repository root, run the CPU control or the full local study. The CPU path fits TF-IDF centroids and adds ridge when NumPy is available.

```sh
python -m examples.improvement.cli_research --output dist/cli-controls.json
python -m examples.improvement.cli_research --reranker "$RERANKER_PATH" --public --validate --output dist/cli-study.json
```

For the second command use an Apple silicon Mac with NumPy, MLX, mlx-lm and tokenizers. Set `RERANKER_PATH` to a trusted local [Qwen3-Reranker-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/6e9e69830b95c52b5fd889b7690dda3329508de3). Omit `--public` to work offline. Add `--library` to look for related saved excerpts. Without `--validate` the runner leaves the [reserved requests](cli-unseen.json) closed.

The study fits on 228 requests and reconstructs eight ordinary trials on 216 development requests. The research round protects every pass of the selected classifier. For each prompt the shortlist contains its prediction plus the two highest-ranked different ridge labels. A local reranker compares each candidate's six training examples with the request. Selective routing only reranks disagreements. The catalog variant also considers one extra label from the live [CLI help retriever](../inference/docs-assistant/assistant.py). No generated command runs. The script ignores archived predictions.

**Result on one Apple M4 Pro.** Five rejections followed the last ordinary gain. Other trials had passed 32 of the remaining 51 errors. The study tried five methods using the same development set. The two CPU controls lost previous passes and were rejected. Every accepted method preserved all previous gains.

| Method | Correct / 216 | Fixed | Regressed | Reranker calls | Mean ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repaired classifier | 165 | — | — | 0 | 0.015 | 0.019 |
| TF-IDF centroids | 199 | 41 | 7 | 0 | 0.43 | 0.60 |
| Ridge | 200 | 41 | 6 | 0 | 0.47 | 0.63 |
| Rerank disagreements | 207 | 42 | 0 | 52 | 21.90 | 90.94 |
| Rerank every shortlist | 210 | 45 | 0 | 216 | 89.65 | 98.03 |
| Add live catalog lookup | 213 | 48 | 0 | 216 | 95.41 | 119.26 |

Only the catalog variant reached the final check. On 76 separately authored synthetic requests, two per command, it improved from 66 to 73 correct. It fixed nine, lost `u028` (offline installation) and `u042` (remote server management), and still missed `u010` (training logs). **Yoomi blocked the change** under the zero-regression rule. Keep the repaired classifier. These questions are now public and should be treated as regression cases.

Timing covers warm single-request prediction including retrieval and scoring, with MLX 0.33.0, mlx-lm 0.32.2 and a 128 MiB cache for unused MLX buffers. An earlier uncapped run was stopped during development under memory pressure. The table reports the complete capped run. Latency was measured, with no speed threshold in this study. The winner's validation p95 rose from 0.019 to 118.64 ms.

## Learn when to rerank

Start with [paired predictions](../../docs/api.md#selective-reranking) for the same requests. Record the fast answer, the answer after reranking, the expected label and cheap signals available before calling the reranker. Mark any additional cases that must pass with `required`. Try the built-in synthetic support example without a model.

```python
from yoomi import api

report = api.run_routing(**api.route_example())
print(report["rules"], report["decision"])
```

For your own predictor, supply a list of development records and loaders for known regressions and fresh cases. The search compares one or two signal thresholds. Within the call limit it maximizes correct answers, then minimizes extra cost and calls. Only development determines thresholds. Known failures can disqualify a rule before one final policy faces fresh validation. Every correct fast answer must stay correct on all three splits.

```python
from yoomi import routing

report = routing.run(development, regression=load_known, validation=load_fresh,
                     max_call_pct=50)
if report["decision"] == "review":
    # After reviewing the results, bind the approved rule to trusted callbacks.
    predict = routing.bind(report["policy"], fast, rerank, max_calls=50, max_cost=150)
```

Return `routing.Fast(response, signals, context=shortlist, cost=len(shortlist))` from `fast(value)` if each candidate scored costs one unit. The optional `context` travels to `rerank(value, quick)`, which returns a label. On a bypass the reranker never runs. Keep the signals and cost units consistent with your recordings.

The percentage checks each replay split separately. Future traffic can differ. Optional absolute budgets apply across all threads sharing one bound predictor. Each attempt reserves a call and its declared cost before dispatch, including failed attempts. If either budget would be exceeded, the predictor returns the fast answer with `called=False` and `limited=True`. Test any such fallback on your workload before rollout.

### Replay the CLI routing study

Use the local snapshot and Apple silicon setup from the [CLI study](#run-the-cli-assistant-study). The [routing runner](cli_routing.py) measures full reranking and separately times a live predictor that skips the expensive call. Omit `--validate` to keep the final split closed. Import the recordings into [Route requests](../../docs/desktop.md#route-requests) for a local replay. Recordings include the request text.

```sh
python -m examples.improvement.cli_routing --reranker "$RERANKER_PATH" --validate --output dist/p23/cli.json --replay dist/p23/recordings.json
```

After fitting on 228 requests, Yoomi compared 152 ways to route the development requests. The cheapest rule preserving all 213 development passes used 94 calls but missed three required answers on the 76 previous checks. The next eligible rule kept the fast answer when both ridge and catalog lookup agreed with it. Otherwise it reranked three or four candidates. It recovered both earlier losses, `u028` and `u042`.

| Split | Fast correct | Always rerank correct | Routed correct | Reranked requests | Pairs scored / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 165 | 213 | 213 | 105/216 | 362/695 |
| Known checks | 66 | 73 | 75 | 32/76 | 112/244 |
| Fresh synthetic check | 90 | 104 | 107 | 68/114 | 239/377 |

**Blocked.** On the [114 new requests](cli-routing-check.json), three per command, routing fixed 19 fast errors but lost two correct answers, `route-check-046` and `route-check-097`. The default 50% limit allowed 57 calls. The live measurement used no absolute budget. Against full reranking the mean fell from 101.54 to 63.27 ms and p95 rose from 127.84 to 128.97 ms in one M4 Pro run. Pair counts measure extra scoring work. No policy was exported. Treat these published requests as regression checks and use new ones for any further validation.

### Estimate the benefit of a call

Enable [expected gain](../../docs/api.md#expected-gain) with `routing.run(..., strategy="gain", evidence=paired_folds, loss_weight=2, cost_weight=0.01)`. Omit `evidence` to learn rates on development. For an approved gain policy, `routing.estimate(policy, quick)` gives the estimated chances of a fix and a loss, the net score and the proposed call before live budget checks. Use the same pre-call signals and units as in training.

The [CLI adapter](cli_gain.py) rebuilds the fast classifier, retrieval features and shortlist documents for each of six folds. Each practice request is scored once with the other five examples per command available. The 228 recordings contain 89 fixes and three losses. Without those folds there are no examples of losses in the 216 development cases. The model uses how many cheap predictors agree with the fast answer, its word score margin, the joint margin when ridge agrees, and training similarity between the top two ridge labels when either is the fast answer.

```sh
python -m examples.improvement.cli_routing --gain --loss-weight 2 --cost-weight 0.01 --max-call-pct 50 --reranker "$RERANKER_PATH" --validate --output dist/p24/cli.json --replay dist/p24/recordings.json
```

This example charges two points per lost pass and 0.01 per candidate scored. The 50% call limit, every fast pass and every correct full-reranking answer remain hard requirements. The 76 and 114 earlier checks now form a single 190-case regression set. They ruled out the leading two-signal model. The selected four-signal model required a net score above 0.10. The new [114 synthetic requests](cli-gain-check.json) were checked once after selection.

| Split | Fast correct | All correct | Previous rule correct / calls | Gain correct / calls | Pairs scored / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 165 | 213 | 213 / 105 | 213 / 77 | 263 / 695 |
| Known checks (190) | 156 | 177 | 182 / 100 | 184 / 68 | 234 / 621 |
| Fresh check (114) | 99 | 108 | 109 / 68 | 109 / 31 | 109 / 383 |

**Blocked by one regression.** On the new requests the previous disagreement rule and the gain policy produced identical answers. The previous rule was replayed on the paired recordings. The gain policy made 37 fewer calls and kept every full-reranking pass. It fixed 11 fast errors and changed one correct `carry-on` to `improve` on `gain-check-020`. It estimated 13.74 fixes and 0.79 losses. The measured net gain was 7.91 points. A positive total cannot override the lost pass.

In one Apple M4 Pro run, warm mean latency was 29.61 ms for gain routing and 99.16 ms for full reranking. P95 was 120.29 and 125.23 ms respectively. To replay the decisions without the model, import the recordings under **Route requests**, enable **Estimate reranking gain** and set **Cost weight** to 0.01. Use fresh cases for any new independent check.

### Verify a proposed replacement

Turn on [answer verification](../../docs/api.md#verify-reranked-answers) with `verify=True` in `routing.run` or `api.run_routing`. For each paired recording, including any separate gain evidence, supply the score of the proposed answer minus the score of the fast answer in `advantage`. Use scores from the same reranker pass. Keep this number out of the pre-call signals.

Yoomi chooses the highest score floor that preserves every positive-margin correction on development. It then evaluates call policies using the outcomes after verification. At prediction time, only the cheap signals and cost can trigger a call. A different answer needs a score advantage at least as large as the learned floor. A missing score, tie or smaller advantage keeps the original answer and still uses one call.

```python
from yoomi import routing

def rerank(value, quick):
    scores = score_candidates(value, quick.context)
    winner = max(scores, key=scores.get)
    return routing.Reranked(winner, scores[winner] - scores[quick.response])

report = routing.run(development, regression=load_known, validation=load_fresh,
                     strategy="gain", evidence=paired_folds, verify=True,
                     max_call_pct=50, loss_weight=2, cost_weight=0.01)
if report["decision"] == "review":
    # Review before using the combined policy on live requests.
    predict = routing.bind(report["policy"], fast, rerank, max_calls=50)
```

The CLI always includes the fast answer first on the shortlist. A single scoring pass supplies the best answer and its advantage over that first entry. The runner compares the same calls before and after verification and checks the live result against each recording.

```sh
python -m examples.improvement.cli_routing --gain --verify --loss-weight 2 --cost-weight 0.01 --max-call-pct 50 --reranker "$RERANKER_PATH" --validate --output dist/p25/cli.json --replay dist/p25/recordings.json
```

To replay the recordings locally in **Route requests**, enable both **Estimate reranking gain** and **Verify reranked answers**. Use a loss weight of 2, a cost weight of 0.01 and the 50% call limit. Omit `--validate` to keep the [new synthetic cases](cli-acceptance-check.json) closed when developing a policy.

The new study learned an advantage floor of 0.6875 from 216 development requests and a separate pre-call net gain threshold of 0.20. The 304 previous checks vetoed an earlier routing candidate. The table isolates the post-call check by keeping calls identical within each row.

| Split | Fast correct | All reranked correct | Before check | After check | Calls | Candidate pairs scored / full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 165 | 213 | 213 | 213 | 70 | 238 / 695 |
| Known checks (304) | 255 | 285 | 293 | 294 | 91 | 316 / 1,004 |
| Fresh check (114) | 78 | 104 | 106 | 106 | 50 | 182 / 390 |

**Blocked by two missed calls.** Verification preserved `carry-on` on the previous failure `gain-check-020`. The proposed `improve` led by only 0.3125. On the fresh synthetic requests the policy fixed 28 fast errors, lost no fast passes and met the 50% call budget. All 32 proposed changes passed verification. Two requests, `accept-check-058` and `accept-check-110`, skipped reranking even though the full control answered correctly. Both were required. The policy stayed blocked. Both requests fell in the same gain group. The fast classifier had passed all eight evidence cases in that group. The two new requests had agreement between predictors but very small score margins.

In one Apple M4 Pro run, the combined policy averaged 46.56 ms per fresh request with p95 of 118.90 ms. Reranking all averaged 102.67 ms with p95 of 127.68 ms. Future studies should keep these cases for regression checks and validate on new inputs.

### Check confidence when evidence is scarce

Use [confidence reliability](../../docs/api.md#confidence-reliability) with gain routing and separate evidence. Supply a pre-call `confidence` between 0 and 1 on every recording and live `routing.Fast` prediction. The CLI example uses the ridge classifier's top-two gap divided by the sum of the absolute scores (zero when both scores are zero). This measures ambiguity in the ridge ranking. A large gap can favor a different answer from the fast classifier. Agreement is a separate signal.

```sh
python -m examples.improvement.cli_routing --gain --verify --reliability --record-candidates --loss-weight 2 --cost-weight 0.01 --max-call-pct 50 --reranker "$RERANKER_PATH" --validate --output dist/p26/cli.json --replay dist/p26/recordings.json
```

For desktop replay, open the recordings in **Route requests**. Enable **Estimate reranking gain**, **Check confidence reliability** and **Verify reranked answers**. Set the cost weight to 0.01. The optional `--record-candidates` flag adds the shortlists for [error diagnosis](../../docs/api.md#diagnose-remaining-errors) with any strategy.

The study used 228 out-of-fold predictions to estimate rates. It selected a confidence cutoff of 0.06556 (rounded), a net gain threshold of 0.20 and a verification floor of 0.6875. The previous policy is replayed on the same inputs. Both columns show correct answers and reranker calls.

| Split | Fast correct | All reranked correct | Previous correct / calls | New correct / calls | Candidate pairs scored / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 165 | 213 | 213 / 70 | 213 / 71 | 241 / 695 |
| Known checks (418) | 333 | 389 | 400 / 141 | 402 / 149 | 522 / 1,394 |
| Fresh check (114) | 82 | 104 | 105 / 42 | 105 / 42 | 142 / 375 |

**Blocked on two required cases.** Eight extra calls recovered both previous misses without losing a pass. On [114 new synthetic requests](cli-reliability-check.json), three per command, two estimates changed but neither changed a call. The policy preserved all 82 fast passes and fixed 23 errors. It skipped two useful calls, `reliable-check-006` and `reliable-check-019`. Both belonged to a group with a previous loss. The other seven errors lacked the expected command in the shortlist. Shortlists reconstructed after evaluation reproduced the same decisions. Use these cases as regression checks from now on.

In one Apple M4 Pro run, mean latency was 39.42 ms for the new route and 102.55 ms for full reranking. P95 was 123.59 and 127.69 ms respectively. No policy was exported.

## Use your own evaluator

This small example uses synthetic timings. Replace each callback with a benchmark, a training job or an agent run that returns a `Measurement`. The objective can be any measured number. The engine computes `correct`, `total` and `accuracy` (percent) from boolean case results.

```python
from yoomi.improvement import Goal, Measurement, optimize


def check_winner(name):
    assert name == "batch-2"
    return (
        Measurement({"new-1": True, "new-2": True}, {"p95Ms": 90}),
        Measurement({"new-1": True, "new-2": True}, {"p95Ms": 75}),
    )


report = optimize(
    Measurement({"a": True, "b": True}, {"p95Ms": 100}),
    {
        "batch-4": lambda: Measurement({"a": True, "b": False}, {"p95Ms": 50}),
        "batch-2": lambda: Measurement({"a": True, "b": True}, {"p95Ms": 80}),
    },
    goal=Goal(
        metric="p95Ms", direction="minimize", target=80, minimums={"accuracy": 100}
    ),
    budget=2,
    validate=check_winner,
)
assert report["history"][0]["lost"] == ["b"]
assert report["decision"] == "review"
```

- **Choose a baseline.** Use stable case IDs with identical inputs, references and scoring rules for both arms. Check completeness before building the mapping. The engine rejects missing or unpaired grades. Your adapter must detect duplicates, changed checks and shared inputs under different IDs.
- **Set limits before running.** `minimums` and `maximums` are inclusive. `max_increase_pct={"p95Ms": 5}` allows a 5% increase over the original baseline for that split. The allowance never compounds. Supply each required metric on both arms in consistent units. Use `blockers=("Output tokens changed",)` for extra checks.
- **Select on development data.** Candidates run in order under [the chosen policy](#choose-what-counts-as-success). Use `search.feedback()` for a snapshot of development results during adaptive search.
- **Verify once.** Keep validation data out of builders. Retain the actual selected artifact and evaluate it with the baseline on separate cases. `validate(name)` runs once, after selection closes. A failure ends the experiment. If the results inform another change, reserve a new validation set.

For adaptive proposals, use `Search(baseline, goal=goal, budget=8)`. Check `search.stop` before each job, pass its measurement to `search.consider(name, measurement)` and retain the candidate when the returned entry has `accepted=True`. Call `search.finish(validate)` once. The [desktop rule replay](../../bluefold/auto_improve.py) and [Python strategy selector](../../yoomi/strategies.py) use this development search and retain their own validation checks.

## Read the decision

| Decision | Meaning |
| --- | --- |
| `keep_baseline` | No candidate qualified, or the baseline met the target. |
| `needs_validation` | A development winner is ready for independent evaluation. |
| `blocked` | The development target was missed or the winner failed independent checks. |
| `review` | The winner passed both stages. A person can review the evidence. |

The JSON report includes the goal, budget, stop reason, trial history, selected name and validation evidence. `fixed` and `regressed` compare with the original baseline. `lost` also catches reversals of earlier fixes. Keep the case IDs and any custom rejection reasons private if they identify sensitive data.

### Expand uncertain shortlists

The fixed CLI shortlist contains the fast answer, the next two distinct ridge choices and, when different, a command from the live help catalog. A correct command outside that list cannot win. With [dynamic candidate recall](../../docs/api.md#dynamic-candidate-recall), a planned call can instead include the next two unseen ridge commands. Both alternatives keep the fast answer first. The predictor uses the normalized gap between the top two ridge scores before running the reranker.

```sh
python -m examples.improvement.cli_routing --recall --loss-weight 2 --cost-weight 0.01 --max-call-pct 50 --max-extra-cost-pct 25 --reranker "$RERANKER_PATH" --validate --output dist/p27/cli.json --replay dist/p27/recordings.json
```

`--recall` enables gain estimation, confidence reliability, answer verification and shortlist recording. Omit `--validate` to stop before the independent check. To replay offline, load `recordings.json` under **Route requests** and enable **Estimate reranking gain**, **Check confidence reliability**, **Expand uncertain shortlists** and **Verify reranked answers**. Use the weights and limits above.

The study trained the classifier on 228 requests and made six-fold predictions on those requests to estimate gains. It tried a finer grid of dispatch thresholds on 216 development cases. All 532 earlier checks could veto a policy. The fixed and dynamic controls used the resulting dispatch rule, so the difference between them isolates the effect of expanding a list. Both corrected the previous skipped calls on `reliable-check-006` and `reliable-check-019`.

The selected policy widens a planned call at a ridge gap of 0.11409 or lower (rounded). This cutoff is separate from the 0.06556 cutoff for pooling sparse evidence. It keeps the 0.20 dispatch threshold and 0.6875 verification floor. The [114 synthetic validation cases](cli-recall-check.json) cover three new requests per command and were opened once after selection.

| Split | Fast correct | Fixed correct | Always wider correct | Dynamic correct | Calls / expanded | Pairs fixed / dynamic / wider |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 165 | 213 | 213 | 213 | 75 / 18 | 256 / 292 / 406 |
| Known checks (532) | 415 | 509 | 513 | 514 | 203 / 78 | 704 / 860 / 1,110 |
| Fresh check (114) | 91 | 105 | 106 | 106 | 39 / 15 | 139 / 169 / 217 |

**Blocked on one required case.** On the fresh check the expected command appeared in 110 shortlists, up from 109. Expansion recovered `log` for a request about a third-party trainer's error output (`recall-check-032`). No fast or fixed-list pass was lost. Four remaining errors lacked the correct candidate and three had a wrong ranking. On `recall-check-014`, a request for training history, the original list already included `runs`. The estimated gain of 0.18581 fell below 0.20, so the router kept `log`. Full reranking picked `runs`, which made the case required. No policy was exported.

Expanding 15 of 39 calls cost 21.6% more candidate scores than the fixed route and 22.1% fewer than expanding every call. In one Apple M4 Pro run the fixed route averaged 34.20 ms with p95 of 116.99 ms. Dynamic recall averaged 40.85 ms with p95 of 158.78 ms. Unconditionally reranking the original lists on all 114 requests averaged 93.26 ms with p95 of 117.76 ms. These are single-run timings. The always-wider comparison replays paired recordings on the same 39 calls. Use new validation cases after any further tuning.

### Optimize candidates and P95

Use [joint search](../../docs/api.md#joint-candidate-and-routing-search) to fit a dispatch rule and an answer verification threshold for each candidate generator. The CLI example uses a local MLX snapshot of Qwen3-Reranker-0.6B. Set `RERANKER_PATH` to its directory. Omit `--validate` to leave the independent check closed.

```sh
python -m examples.improvement.cli_joint --reranker "$RERANKER_PATH" --validate \
  --max-p95-ms 120 --max-call-pct 50 --max-extra-cost-pct 25 \
  --cost-weight 0.01 --loss-weight 2 \
  --output dist/p28/cli.json --replay dist/p28/recordings.json
```

To replay offline, import `recordings.json` in **Route requests**. Enable **Estimate reranking gain**, **Check confidence reliability**, **Optimize candidates and P95** and **Verify reranked answers**. Set the limits and weights above. The replay includes the original requests and measured timings. It does not rerun the model.

The search compared the original fixed and dynamic lists with two alternatives that reuse the model's instruction prefix. Neither caches user text. Both fill short lists to four when the normalized ridge gap is at most 0.12. The hybrid adds another distinct TF-IDF prediction at that point. The compact generator reserves that fifth slot for gaps up to 0.05. Above 0.30, both can prune the list to the fast answer, runner-up and catalog match. We measured each backend because prefix reuse can change scores.

On one Apple M4 Pro run, only compact passed development and known checks. It dispatched above an estimated net gain of 0.12 and required a score advantage of at least 0.5625 to switch answers. The 228 out-of-fold examples supplied gain estimates. The 646 known checks included the previous 114 validation cases. After selection we opened [114 new synthetic requests](cli-joint-check.json) once.

| Split | Fast correct | Joint correct | Calls | Scores fixed / wide / compact | Replay P95 | Live P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 165 | 213 | 80 | 272 / 308 / 265 | 101.93 ms | 95.04 ms |
| Known checks (646) | 506 | 621 | 256 | 893 / 1,079 / 937 | 107.37 ms | 104.32 ms |
| Fresh check (114) | 92 | 106 | 40 | 142 / 174 / 149 | 109.25 ms | 104.07 ms |

The three score counts hold dispatch constant. On the fresh set, fixed and wide replay each got 106 correct at P95 of 123.02 and 170.19 ms. Separately, replaying the previous policy with its own gate got 105 correct in 36 calls and 158 scores. The joint route preserved all of those passes and recovered `recall-check-014` on the known set. These timings include bypasses and depend on the device and workload.

**Blocked despite meeting the speed target.** Six errors lacked the correct command and one had a ranking error. On required case `joint-check-108` the fast model returned `split`. The compact list included `check`, which won the full rerank, but the router skipped that call. No evidence row matched this combination of signals. No policy was exported. Reserve new questions for any subsequent tuning.

### Detect an exhausted route and design new experiments

Run this comparison from a source checkout with the archived `cli.json` and `recordings.json` for each of P23 through P28 under `dist/p23` to `dist/p28`. Each round must use the same development IDs, inputs, grading references and required cases. Fresh scores from different rounds are not comparable.

```sh
python -m examples.improvement.cli_plateau --root dist --output dist/p29/cli.json
```

All six rounds got 213 of the same 216 development requests right. The same three failed each time. Even perfect selection among the recorded fast answers and the four P28 reranking outputs could have got only 213 right. Two errors had the right command available but ranked it incorrectly. One lacked the command altogether. This upper bound ignores costs and applies only to those recorded outputs. The two separate historical audits found ceilings of 621/646 and 108/114. Neither audit drives the research plan.

The next command runs the [research program generator](../../docs/api.md#research-after-a-plateau) and a paired CLI Assistant comparison. Run on Apple silicon from unfrozen CPython with the MLX environment described above, NumPy, tokenizers and ONNX Runtime (tested with 1.23.2). Point `BGE_PATH` at a directory containing [model.onnx](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx) and [tokenizer.json](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json) from the same revision. The loader checks both files. Supply a trusted local `llama-completion` binary (tested with llama.cpp b13876), a Qwen3-8B GGUF for planning, and the previous local Qwen3 reranker snapshot. The output directory must be new.

```sh
python -m examples.improvement.cli_discovery --root dist --output dist/discovery \
  --encoder "$BGE_PATH" --reranker "$RERANKER_PATH" \
  --llama "$LLAMA_COMPLETION" --planner "$PLANNER_GGUF" --public --validate
```

Omit `--public` for offline planning with bundled sources. Public mode sends fixed research queries only. The planner receives summary counts and reference titles or notes. A separate local prompt generates descriptions from command help and up to three training examples per command. These texts provide experimental features, never reference answers. The program generator combines class prototypes, nearest training examples, catalog descriptions and generated descriptions. It rejects recipes outside the numeric grammar. The second round tests switching the document for an already scheduled ranking call. The local planner does not run at inference time.

Only development outcomes select the two stages. Omit `--validate` to leave [114 reserved requests](cli-research-check.json) closed. With it, one frozen comparison measures the selected system and P28 on the same requests, even when historical vetoes prevent promotion. The original full-list reference is scored separately for new required cases. The live path must preserve every P28 pass, every fast pass and every required case, stay within each split's call, scoring and P95 budgets and improve on the independent split to reach review. There is no automatic deployment. These requests are now public and should only be used for reproduction or regression checking.

| Split | P28 correct | Changed documents | Final correct | Fixed / lost | Calls | P28 P95 | Final P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 213 | 214 | 215 | 2 / 0 | 80 | 96.23 ms | 105.90 ms |
| Historical (760) | 727 | 726 | 727 | 5 / 5 | 296 | 104.98 ms | 108.15 ms |
| Independent (114) | 103 | 103 | 102 | 0 / 1 | 69 | 113.04 ms | 118.04 ms |

**Blocked.** On one M4 Pro run, 16 numerical programs and 15 document comparisons recovered two persistent development misses. Only two development requests used the selected document switch. The semantic override changed one development answer. On the independent split it changed a correct `verdict` into `release`. Both systems used 69 reranking calls, over the limit of 57. The trial kept dispatch identical so this limit could not be rescued by either change. The 120 ms P95 limit passed on all three splits. Timings include the new encoder and exclude offline planning, warm-up and independent reference grading.

### Train a semantic specialist and verify CLI work

The CLI Assistant study now learns from paired requests, tries the selected commands in disposable projects and checks what the CLI actually produced. Use the local dependencies above and the P28 `recordings.json` and P30 `measurements.json` archives. Supply [model.safetensors](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/model.safetensors) and the matching tokenizer in `BGE_TRAIN_PATH`. Both BGE loaders check the pinned files. This source example uses Apple silicon, MLX, NumPy, tokenizers and ONNX Runtime. It adds no desktop dependencies.

```sh
python -m examples.improvement.cli_semantic --root dist --output dist/semantic \
  --encoder "$BGE_TRAIN_PATH" --onnx "$BGE_PATH" --reranker "$RERANKER_PATH" \
  --llama "$LLAMA_COMPLETION" --writer "$PLANNER_GGUF" --validate
```

Use a new output directory. Omit `--validate` to keep both reserved suites closed. The [Python modules](../../docs/api.md#learn-from-confusable-actions) accept your own classes, examples, writer, verifier and encoder. The CLI run used these steps.

1. Mine rival commands by leave-one-out voting on 228 training requests. Generate four pairs per edge from command descriptions with local Qwen3-8B. Check each side against the rival and a third nearby class with Qwen3-Reranker-0.6B. Both margins must exceed 0.5. Of 204 pairs, 17 lacked confirmation, 12 were duplicates or near duplicates and one failed format checks. The remaining 348 examples cover all 38 commands. The checks reduce noise but cannot guarantee the proposed labels.
2. Tune the last two BGE blocks (3,548,928 parameters) and keep the original examples as class centers. Use the paired examples only for a margin loss. Save the two blocks in `specialist.safetensors` and class vectors in `head.json`, reload both and check development predictions. These are research artifacts. Generation and teacher verification are offline training costs.
3. Accept the specialist when the gap between the two highest cosine scores exceeds the largest development error gap rounded up to a hundredth (0.10). Otherwise run the unchanged P28 experimental route. Compare with a separate live execution of P28 in alternating order. Reproduce archived decisions on all known requests before the [190 independent synthetic requests](cli-transfer-check.json). The full-list rerank used for required cases is outside the timing loop.
4. In [16 separate workflows](cli-task-check.json), predict every explicit clause before execution. The harness splits on `. Then `, supplies file roles and flags, and allows 12 local commands. Each task gets an isolated project. A wrong choice, wrong exit code or failed file or state check stops that task. Tests include JUnit failures, TensorBoard readback and expected refusals that must leave files unchanged. The model does not generate shell commands, infer arbitrary arguments or replan from the project state.

On development, frozen BGE scored 198/216 with the original examples and 176/216 with the expanded set. Tuning on the originals reached 202. Using every row for the class centers and cross entropy gave 189 with or without the extra pair loss. Using separate weights for originals and pairs, original-only centers and the pair loss reached 208. A subsequent development-only control with the same 108 update steps and zero pair weight reached 206. The six-epoch treatment and route were fixed before the paired comparisons. The control never selected a model.

| Split | P28 | Specialist alone | With fallback | Fixed / lost | Reranks | Mean ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (216) | 213 | 208 | 214 | 1 / 0 | 80 → 28 | 30.05 → 15.31 | 99.27 → 98.57 |
| Historical (874) | 830 | 780 | 836 | 9 / 3 | 365 → 185 | 36.58 → 22.04 | 107.20 → 100.24 |
| Independent (190) | 151 | 139 | 156 | 6 / 1 | 120 → 84 | 56.41 → 43.74 | 114.95 → 117.55 |

**Blocked.** In this single M4 Pro run, 82 independent requests bypassed P28. The candidate met the 120 ms P95 limit, 50% rerank limit and 25% extra scoring limit on every split. It lost three historical passes and one independent pass. Four historical and eight independent protected cases failed, including those losses. Timings cover command selection only. One generated request was close to historical `u011`, which both routes passed.

Both routes completed 14/16 tasks and 5/7 multi-step tasks. They chose 23 and 22 correct commands respectively, with 22 and 21 steps actually verified. Both read a log instead of listing saved runs on `work-03`. On `work-11` the candidate read the log without importing the run. That command exited successfully but failed the task. P28 imported the run and failed on the next step. No policy was deployed. Use these now-public requests for regression tests and reserve new examples for future decisions.

### Compare pilots with exhaustive checks

Run `python -m examples.improvement.pilot_benchmark --pairs 9 --output dist/p35/live.json` to fit eight fixed text classifiers against the same baseline on CPU. Each pair alternates execution order. Both arms train from scratch on 228 examples and use only the 216 development cases. The script checks for agreement on the decision, selected method and score. Its elapsed and process CPU clocks include the baseline fit. This measures evaluation savings without claiming an independently verified gain.

## Replay the staged CLI Assistant study

Run the [staged experiment](../../docs/api.md#stage-a-python-experiment) on saved predictions from a source checkout with `dist/p23/recordings.json`, `dist/p31/measurements.json` and `dist/p31/screened.json`. Keep the original archive field order. The replay reads the shared files as text and decodes only the development arrays and the P31 historical array. It never decodes the reserved validation rows.

```sh
python -m examples.improvement.cli_study --root dist --output dist/study/cli.json
```

Omit `--output` to print JSON. The audit found development coverage for 24 of 38 training labels. The expected command appeared as a whole word in 136 of 348 generated examples and none of the 228 originals. This difference warrants checking for shortcuts.

- **P23** always reranked for this comparison and scored 213/216. Perfect selection between the recorded fast and reranked answers could reach only 213. The runner skipped the routing builder before fitting. This bound concerns answer quality only.
- **P31** used the specialist with fallback and passed 14 of 16 pilot cases. Reusing those readings, it improved on P28 from 213 to 214 correct out of 216. Historical accuracy rose from 830 to 836 correct out of 874, but the candidate lost three passing cases and failed four protected cases. These counts can overlap. The regression check blocked validation.

The two studies used 2,396 prediction lookups. Times measure local replay. No model ran and no independent improvement was counted. Costs per improvement remain null.

## Diagnose the CLI Assistant on a balanced benchmark

The earlier development set omitted 14 of the 38 commands the models can predict. The [new requests](cli-benchmark/development.json) cover all 38, with two direct and two contrastive requests per command. Contrastive requests include a plausible competing action. Each label spans four different scenarios. The 152 prompts are synthetic, in English, and contain no whole-word mention of their target label. Three [unsupported requests](cli-benchmark/unsupported.json) for `auto-improve` are scored separately in the frozen comparison. They never trigger command execution.

### Try your own assistant

From a source checkout, export public inputs, produce a JSON array with one `{"id":"dev-001","prediction":"servers"}` entry per input using your assistant, then score the file locally.

```sh
python -m examples.improvement.cli_benchmark_reader > requests.json
python -m examples.improvement.cli_benchmark_reader --predictions answers.json > scores.json
```

The reader exports 195 requests. In addition to the 152 single-command cases, there are 25 clauses in 16 original workflows and 18 new single-step workflows covering the omitted commands. Report the two workflow sets separately. The evaluator supplies arguments, paths and disposable project data. It checks real CLI output and file changes. Six new cases require a specific rejection and unchanged files. A wrong route in the new set stops before dispatch. This measures command selection with fixed arguments. It leaves autonomous planning, argument generation and recovery untested.

Pass the same `--routes routes.json` to both commands for selective review. Each route has a public request ID and two predictions, `baseline` and `specialist`. The export omits requests where both agree. Scoring keeps those agreements and takes the reviewer's choice from the full CLI vocabulary elsewhere. It also accepts a complete set of recorded predictions to simulate selective review. Compare `submitted` with the number of lookups before inferring how much review was actually done. Execution timers exclude external inference.

### Reproduce the frozen comparison

This local study requires the original P31 `gate.json`, `head.json`, `specialist.safetensors`, `measurements.json` and `screened.json` in `dist/p31/`, and the prior 32-request diagnostic at `dist/strategy-review/probe32.json`. The [protocol](cli-benchmark/protocol.json) pins the input archives and reranker. Use the P31 BGE weights and Apple silicon environment above. Choose a new output directory.

```sh
python -m examples.improvement.cli_benchmark --root dist --output dist/recheck \
  --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH"
python -m examples.improvement.cli_benchmark --root dist --replay dist/recheck
```

Replay recomputes summary counts from the recorded decisions and workflow verdicts. It requires the archived JSON inputs but no model weights. The live run first verifies twelve archived decisions. It measures both routes in alternating order, forces reranking on each compact list, then adds the specialist's top three options while keeping the same verification floor. Only the original routes enter the workflow comparison. The largest remaining error category determines the suggested pilot. Only the two-answer catalog [pilot](cli-benchmark/pilot.json) has an automatic runner here.

The prior validation rows have already been published and count as history. A separately authored reserve remains private. An optional curator-only `--reserve FILE` checks the reserved file's digest, balance and split separation without sending its rows to any predictor. Both modes are diagnostic only. Use fresh independent evidence after passing the [staged checks](../../docs/api.md#stage-a-python-experiment).

| Development diagnostic | Correct out of 152 | Reranker calls | Scored pairs |
| --- | ---: | ---: | ---: |
| P28 | 122 | 104 | 394 |
| P31 with fallback | 120 | 68 | 261 |
| Always rerank compact list | 125 | 152 | 516 |
| Always rerank expanded list | 124 | 152 | 704 |

P31 corrected two answers and lost four. Both routes completed 14/16 original tasks and 10/18 new ones. Expansion raised candidate recall from 138 to 145 but introduced two losses for one fix. The exploratory catalog reviewer corrected four P28 errors and lost ten passes. It stopped at development.

A separate follow-up used an assistant with CLI documentation and a fresh context. It received only 50 disputed development requests and 13 disputed workflow clauses, with no proposed answers. The combined route reached 140/152, 16/16 and 15/18. Both local predictions agreed on the three remaining wrong commands. This follow-up used the same model family for drafting requests and reading them, after the development results were known. It gives no independent estimate of production accuracy, latency or cost.

## Compare a reviewer and seven policy search methods

These are two separate experiments. The [reviewer](cli_review_trial.py) allocates a fixed set of Qwen3-8B answers. The [search experiment](policy_trial.py) fits text classification heads over one frozen BGE representation or builds a tool-using policy in a simulated store. Their starting models and evaluation sets differ.

### Review the same 195 public requests

Use the P36 `routes.json` in `dist/p36/`, llama.cpp b13876, and the local Qwen3-8B Q4_K_M GGUF identified by `MODEL` in the script. To compute the specialist's margins for workflow steps, provide the earlier frozen BGE and reranker inputs from the [balanced benchmark](#diagnose-the-cli-assistant-on-a-balanced-benchmark) or put the saved margins in `dist/p37/cli-gaps.json`.

```sh
python -m examples.improvement.cli_review_trial --server "$LLAMA_SERVER" --model "$QWEN_GGUF" \
  --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" --output dist/local-review
python -m examples.improvement.cli_review_trial --replay dist/local-review
```

The script locks the 38-command menu and allocations before collecting one constrained letter per request over loopback. It executes the five named sets of workflow choices locally. It computes an exact random expectation assuming every clause must be correct, and simulates 1,000 stratified allocations. Each limited strategy selects 50 of 152 development requests, 4 of 25 original steps and 9 of 18 added steps. The risk score adds 0.1 for disagreement and subtracts the specialist's margin. Times reflect the selected requests from a shared recording with a common cached prefix. They exclude model startup, the original predictions and workflow execution. Supply a new `--output` alongside `--replay` to rerun the offline workflows without the reviewer.

### Search and freeze before assessment

Use Python 3.12 on Apple silicon with the pinned P31 BGE weights, NumPy, MLX, tokenizers, Optuna (tested with 5.1.0) and the optional [GEPA 0.1.4 selector](gepa_trial.py). Use an isolated environment. Download the two public CSV files following [bank_transfer.py](bank_transfer.py). See [Banking77](https://huggingface.co/datasets/PolyAI/banking77) for source and CC BY 4.0 attribution. Keep `test.csv` out of the search environment if you control custody of test data. Every label is retained, conflicts and normalized duplicates are removed, and any test utterance also seen in the raw training CSV is excluded. There are no customer IDs.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.improvement.policy_trial search --folder dist/policy-race \
  --encoder "$BGE_TRAIN_PATH" --cache .venv/features --bank .venv/qa37/bank
# Record the printed SHA-256 before opening the evaluation split.
python -m examples.improvement.policy_trial assess --folder dist/policy-race \
  --encoder "$BGE_TRAIN_PATH" --cache .venv/features --bank .venv/qa37/bank --digest "$FREEZE_SHA"
```

Use a fresh folder. The freeze records source digests, development logs and one winner for every method and seed. Assessment refuses changed records or a second execution in that folder. This guard prevents accidents. For independent evaluation use separate data custodians, a trusted feature cache and an external grader. The public CLI split is a retrospective control. The separate private P36 reserve is never loaded.

Each method starts at the same baseline and evaluates 16 distinct configurations for each of 20 seeds. Each search has identical five-second wall and CPU limits. The first limit reached invalidates the run if it exceeds a time cap. All methods completed their 16 proposals in this study. The measured time covers search and scoring on shared features. Embedding, training all common heads, and final assessment are accounted for separately. The simulator caps each episode at five tool attempts. Actual costs may differ under identical caps.

- **Random**, **greedy** and **Optuna TPE** give an unguided control, a single-parent local search and an established categorical optimizer. Greedy follows the best measured parent, as in [autoresearch](https://github.com/karpathy/autoresearch). It uses bounded modules here.
- **GEPA** draws parents with the upstream per-instance Pareto selector. The common proposer replaces one component. We do not run GEPA's reflection LLM or full optimization loop. Rebuilding the selector state from the journal costs extra time.
- **Feedback** and **GEPA with feedback** prioritize modules responsible for failures. **Yoomi** adds complementary parent selection and occasional recombination to the feedback-guided greedy approach. Each method is scored by critical failures first, passes second, then tool cost. Only the feedback-aware methods use the attribution hints. A reference answer never enters inference.
- [Text policies](policy_text.py) vary ridge regularization, neighbor voting, prototypes, label descriptions, rank fusion and confidence gating. The search space has 432 configurations. [Refund policies](refund_env.py) vary lookup, eligibility, retry, reconciliation and reply logic across 324 configurations. Inspired by [Hyper-τ](https://github.com/sierra-research/hyper-tau-bench), the outer builder gets only development evidence. A separate simulator checks committed state and response on 14 held-out combinations. These are synthetic local tasks, independent of the official benchmark data.

Read `assessment.json` with the paired seed and case records in `*-outcomes.json`. Each `vsYoomi` delta is Yoomi fitted on the target task minus the named row. In the bank report, `cli_*` transfers the CLI configuration and refits the common heads on banking data. The paired bootstrap resamples cases after averaging over seeds. Its interval is conditional on those seeds and is exploratory. A trial can improve average accuracy and still lose earlier correct answers. `protectedGains` counts strict target gains without new lost passes or critical errors on either split. No deployment is performed.

On 3,050 deduplicated Banking77 test cases, Yoomi and feedback-only search both averaged 93.66%, TPE 93.63% and random search 93.52%. No text method met the zero-lost-passes rule. On 14 synthetic refund cases, feedback-only search averaged 13 completions, Yoomi 12.8 and TPE 12. These small comparisons support keeping failure feedback and measuring the incremental benefit of more complex search separately.

## Check development metrics and reflect on routing errors

These two studies use the same public CLI workflows with original and [alternate wording](cli_replication.py). Each panel contains 43 steps across 34 tasks. Another author wrote the alternate requests from the fixtures without seeing per-item model predictions. Treat the two phrasings of one workflow as repeated measurements. The fixtures and user goals are shared. Neither study reads the private CLI reserve or changes a deployed route.

### Does the development score predict completed tasks?

The [metric trial](cli_metric_trial.py) samples 64 distinct text policies and the baseline from the earlier 432 configurations. It freezes four development metrics, their winners and the policies before running workflow inference. Each metric picks the highest score, preferring the baseline and then the alphabetically first ID on ties. The primary question is whether accuracy predicts completing a task under **both** wordings. Separate scores on direct requests, contrast requests and groups with every answer right are diagnostics.

Use the same BGE, MLX and tokenizers environment as the policy search. Use empty output directories and a trusted cache. The first command checks all steps for all policies and executes the baseline and each distinct winner on both panels. The second executes every distinct fixture and command sequence across the panels. A single execution can verify many identical decisions because the model supplies only command names and each fixture starts in a fresh project.

```sh
python -m examples.improvement.cli_metric_trial --folder dist/metric-check \
  --encoder "$BGE_TRAIN_PATH" --cache .venv/metric-cache --workers 3
python -m examples.improvement.cli_metric_execution --folder dist/metric-check --execute
# Check saved predictions, task execution and metric statistics without the GPU.
python -m examples.improvement.cli_metric_trial --folder dist/metric-check --verify
python -m examples.improvement.cli_metric_execution --folder dist/metric-check
```

Inspect `report.json` under `audits.both.metrics`. Each audit compares rankings across candidates as well as the fixes and losses of the metric's winner. It resamples 34 paired workflows, keeping the candidate panel fixed. Do not promote a configuration chosen after seeing these outcomes.

### Compare two reflection templates inside GEPA

Install [GEPA 0.1.4](https://pypi.org/project/gepa/0.1.4/) in an isolated project environment. Use the same offline llama.cpp b13876 server and Qwen3-8B Q4_K_M file as the reviewer above. Both arms call the full upstream `gepa.optimize` loop, with its Pareto parent selection, reflection model, mutation and validation. The control uses the upstream default template. The Yoomi template asks for reusable rules that distinguish confused commands and preserve correct behavior. The fixed model, menu, teacher system prompt, batch order and caps are shared. This comparison isolates the template's contribution within GEPA.

[Search](cli_reflection_trial.py) splits the 152 development requests by scenario into 103 for reflection and 49 for validation. Each of three paired seeds has four reflection calls on batches of eight, up to 160 generated tokens per proposal, a 4,096-token context, one output token per route, at most 309 scored routes and a 300-second search cap. A short instruction is requested, but the token limit is the enforced bound. Strict minibatch improvements receive full validation. The recorded costs exclude the one ungraded warmup per run, server startup and independent assessment. Actual inference counts can differ across arms.

```sh
python -m examples.improvement.cli_reflection_trial --folder dist/reflection \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
# Save the printed freeze SHA-256 as FREEZE_SHA before proceeding.
python -m examples.improvement.cli_reflection_check --folder dist/reflection \
  --digest "$FREEZE_SHA" --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
python -m examples.improvement.cli_reflection_check --folder dist/reflection \
  --digest "$FREEZE_SHA" --verify
```

For a secondary check on the existing disagreement route, append `--root dist --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH"` to the assessment command. It requires the original P31 model artifacts and P36 route archive, MLX and mlx-lm. It first reproduces the original workflow routes, then uses the reviewer only where the two local predictions disagree. Recordings simulate this allocation without additional reviewer calls.

[Assessment](cli_reflection_check.py) replays GEPA against the recorded calls before reading any task scores. It checks source digests, matched training batches, prompt hashes, model outputs and costs. It evaluates distinct selected instructions on both wordings, deduplicates identical action sequences within each panel and keeps seed ties in the means. The primary result is the average number of alternate-wording workflows completed. The paired intervals resample tasks conditional on the three observed seeds. Offline verification requires the pinned GEPA version and the matching source tree, with no model server or GPU. The digest and one-time lock are local reproducibility checks. Independent acceptance requires a separate data custodian and new tasks.

In the first local run, the text policy with the highest development score increased correct answers from 93 to 106 out of 152. It completed 18 of 34 workflows on both wordings, down from 19. All four metric diagnostics were inconclusive. Executing the 153 distinct task and command combinations confirmed all projected results.

On the separate Qwen routing study, the upstream template selected a changed prompt on one of three seeds. The Yoomi template retained the original on all three. Mean completions on alternate wording were 17.33 for upstream and 16 for Yoomi, out of 34. The difference came from one prompt. On original wording both averaged 20. The Yoomi template yielded code-like text for every proposal. Generated text was never executed. New user tasks and additional search seeds are needed before drawing conclusions about the methods.

## Protect answers and run an independent workflow check

The [protected search](../../yoomi/protected_search.py) freezes the P28 primary route, P31 specialist, the original Qwen review instruction, the 38-command menu and the one-letter output grammar. A local change specifies a primary command, a different specialist command and which model should resolve that disagreement. The original answer stands everywhere else. Each rule can trigger additional computation even if the request ultimately keeps the original command.

Use the P36 model environment and archives, including the original `dist/p31/measurements.json`, BGE training snapshot and Qwen reranker. Use the same offline llama.cpp server and GGUF as the previous reflection experiment. The archive must match the [benchmark protocol](cli-benchmark/protocol.json). Keep each run in a new directory.

```sh
python -m examples.improvement.cli_guard43 --folder dist/protected \
  --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
python -m examples.improvement.cli_search43 --folder dist/protected
# Record the printed digest as FREEZE_SHA before opening the new tasks.
python -m examples.improvement.cli_check43 --folder dist/protected --digest "$FREEZE_SHA" check \
  --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
# Offline replay of model records, search, workflow evidence and acceptance.
python -m examples.improvement.cli_check43 --folder dist/protected --digest "$FREEZE_SHA" verify
```

[Data collection](cli_signals43.py) records every local model decision once and asks the fixed reviewer about disagreements. The [search](cli_search43.py) protects 1,280 historical decisions, 152 development requests and the 86 steps on the two public panels. The [workflow ledger](cli_ledger43.py) runs each distinct fixture and action sequence in an isolated project. The two wordings of a task share one goal. Search adds up to eight rules under an estimated routing-time cap of 110% of baseline, retaining each previous fix. It charges P28 on every request, the specialist for every targeted primary prediction and the reviewer only on matched reviewer rules. These are sums of measured warm inference calls. They exclude initialization, fixture execution and controller overhead. The full acquisition cost, including unused predictions, is recorded separately.

[Acceptance](cli_check43.py) tests only the frozen candidate and its baseline. A separate author created [20 new requests](cli_acceptance43.py) from engineering tests and third-party file fixtures before seeing candidate predictions. The CLI harness supplies arguments and checks outputs, files and expected refusals. These are synthetic tasks with independent goals, not observations of live users. Both prediction vectors are recorded before grading. A one-time lock prevents accidental repeated assessment. After reading these results, use a new panel for future independent checks.

The first run increased workflows completed under both wordings from 18 to 24 of 34, with 11 corrected decisions and none lost. On independent tasks both policies completed 17 of 20. The candidate changed one incorrect command to a different incorrect command and used more computation. The decision was to keep P28.

## Learn intent differences from previous errors

The [local teacher](cli_teach44.py) mines recurring mistakes across 1,280 historical decisions and 152 development requests. It proposes contrasting pairs and reclassifies each request with the action order reversed. Both members must pass both checks. The resulting labels are model judgments. The same model can repeat the same mistake in either order.

[Training](cli_fit44.py) uses a frozen BGE encoder, 228 practice examples and 1,280 public historical examples. Four linear heads isolate the effects of adding [English action and context cues](cli_cues44.py), screened synthetic examples or both. The combined head is the treatment. Previous workflow panels and the retired 20-task acceptance set are available for rule selection. Only the new panel is held out.

Use the same model environment and archives as the preceding study, with NumPy available. Keep the original P43 folder. The teacher file and the new study directory must have different paths.

```sh
python -m examples.improvement.cli_teach44 --folder dist/p43 \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF" --output dist/teacher44.json
python -m examples.improvement.cli_fit44 --folder dist/p44 --previous dist/p43 \
  --teacher dist/teacher44.json --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
python -m examples.improvement.cli_search44 --folder dist/p44
# Record the printed digest as FREEZE_SHA before opening the new tasks.
python -m examples.improvement.cli_check44 --folder dist/p44 --digest "$FREEZE_SHA" check \
  --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
python -m examples.improvement.cli_check44 --folder dist/p44 --digest "$FREEZE_SHA" verify
```

[Search](cli_search44.py) starts from the eight P43 rules and permits up to eight additional intent thresholds. It protects every correct decision and passing workflow across 1,538 decisions and 88 workflow executions. The semantic classifier only runs for source labels implicated in eligible confusions. Switching requires an observed confusion, no prior regression for that transition and a sufficient score margin. Each new threshold must fix at least two decisions outside the fitting rows. Development includes examples used by the teacher. These data measure retention and guide selection.

[Acceptance](cli_check44.py) records all three prediction vectors before the first grade. It requires zero losses against both earlier policies and an improvement over P28 within 110% of P28 routing time. Timings sum warm calls, including semantic predictions that leave the answer unchanged. They exclude initialization, controller overhead and CLI execution. Offline verification checks stored predictions, costs, search and grading records. It does not run fresh inference.

In the first study, P44 retained the previous gains and fixed all three errors on the retired panel. On [40 new synthetic requests](cli_acceptance44.py) all three arms completed 28 workflows. The semantic rule corrected one read and broke one export, with 3.70% extra routing time over P28. Yoomi retained P28. Use fresh tasks for any further acceptance.

## Learn structured intent from single-field contrasts

Two requests can mention the same reports and ask for different results. A user might want the first report's accuracy or a comparison between the two reports. [Contrast generation](cli_contrasts45.py) holds three of the action, object, current state and goal fixed. It varies the fourth field and records character spans for supervision. The two requests count as one complete pair only when both succeed.

[Training](cli_frame45.py) uses 236 pairs from hand-written templates, also rendered with shared distracting context. It holds out one entire template family per field for 48 development pairs. These pairs measure command selection only. A second candidate adds 21 pairs from a [local teacher](cli_synthesis45.py) in this run. Checks in both label orders use the same teacher and can share its errors. A sentence-only classifier trained with the same pairs provides a control. At inference, the classifier sees the request without field annotations or information about its partner.

[Calibration](cli_trial45.py) chooses up to eight directed corrections. It counts the time spent checking unchanged answers. The 128 historical CLI workflows include both retired acceptance panels. They guide selection along with the development pairs. Freeze the winning candidate before opening the [48 new synthetic requests](cli_acceptance45.py). [Acceptance](cli_check45.py) saves all three sets of predictions before checking CLI effects in isolated projects. It requires more complete pairs than P28, no lost answers or workflows against either P28 or P44, and at most 110% of P28 warm routing time.

For live training, use the preceding model environment, NumPy and the original P44 archive pinned in [cli_routes45.py](cli_routes45.py). Use an unused output directory. Record the printed digest as `FREEZE_SHA` before the single acceptance run.

```sh
python -m examples.improvement.cli_synthesis45 --folder dist/p44 \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF" --output dist/teacher45.json
python -m examples.improvement.cli_trial45 --folder dist/p45 --previous dist/p44 \
  --synthesis dist/teacher45.json --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
python -m examples.improvement.cli_check45 --folder dist/p45 --digest "$FREEZE_SHA" check \
  --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" \
  --server "$LLAMA_SERVER" --model "$QWEN_GGUF"
```

Offline verification needs the matching source tree, the P45 recording and the original digest. It replays calibration, routing and scoring from stored measurements without loading the models or executing the workflows again.

```sh
python -m examples.improvement.cli_check45 --folder dist/p45 --digest "$FREEZE_SHA" verify
```

| Policy | Historical workflows | Development pairs | New workflows | Complete new pairs | Warm routing time for 48 requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| P28 | 92/128 | 31/48 | 31/48 | 8/24 | 3.952 s |
| P44 | 104/128 | 31/48 | 32/48 | 9/24 | 4.089 s |
| P45 | 111/128 | 32/48 | 33/48 | 10/24 | 4.139 s |

Both training variants tied on development quality. The template variant had lower recorded routing time. Its standalone structured classifier completed 16 development pairs, versus 17 for the sentence-only control. The selected policy recovered one MLflow export over P44 but inherited two losses against P28. The predeclared rule kept P28. Time excludes startup, orchestration, training and workflow execution. Use new tasks for subsequent acceptance.

## Train and check a local action model

[The CLI study](cli_check50.py) combines teacher comparison, execution-checked demonstrations, single-token LoRA training, alignment and protected route selection. [The Python API](../../docs/api.md#compare-models-and-train-a-constrained-action-policy) accepts other finite action menus and trusted verifiers. A fixed workflow supplies the arguments and expected effects. The predictor only selects one of 38 commands.

1. **Compare models and context.** Give [two local teachers](cli_teacher46.py) the same menu, with and without a short command reference. The 40 P44 and 48 P45 requests are now public development data. All four comparisons use the same one-letter grammar and Qwen3 chat template. This may disadvantage Qwen2.5. Model families, sizes and quantizations differ.
2. **Verify demonstrations.** [Generate two renderings](cli_demos47.py) of each historical workflow, including the retired P43 panel. Reject the entire rendering if any prediction fails. Run the registered actions in disposable projects and check exit codes and state changes. Equivalent action sequences share execution receipts. The teacher sees only the request, menu and command reference.
3. **Fit a small student.** [Qwen3-0.6B](cli_student48.py) caches the system prompt and the activations needed for a rank-32 update to the last MLP down projection. The model predicts one constrained token. Training reuses the same frozen activations for all adapters. Ordinary supervised fine-tuning uses 228 practice, 1,280 public historical and 152 additional labeled rows. Hard-label distillation adds only successful teacher demonstrations. The verified supervision arm adds all 212 fixture-confirmed targets instead.
4. **Compare objectives.** [Two further trials](cli_training49.py) start from the same verified checkpoint. DPO pairs target actions with a teacher mistake or the highest-scoring incorrect student action. The reward trial maximizes exact expected workflow success with a KL penalty. Each fixed sequence has one verified correct action per step. This permits an exact product of conditional success probabilities under independent predictions. No free-form rollout or model-generated shell command is executed.
5. **Select and validate.** [Search](cli_joint50.py) compares the six stages with and without documentation. It tests direct use and up to eight directed corrections per policy. A correction incurs one model call for each request with an active primary label, even on abstention. P28 successes on 1,538 historical and 88 development requests are protected. Development includes 40 individual tasks and 24 pairs. Only the new [independent panel](cli_acceptance50.py) counts toward acceptance. Save all predictions before grading. Require more complete pairs than P28, no individual losses against P28 or P45, and at most 110% of P28 warm routing time.

### Replay the archived P50 study

P50 is retired. Its live check refuses new submissions. To verify the original P50 recording or repeat its preflight, use the matching source at `12789cc` in a separate checkout. The source fingerprint includes the old submission entry point. Use the [new runner](#protect-multiple-references-and-verify-new-workflows) for subsequent studies.

Use the pinned P31, P44 and P45 recordings from the preceding studies, the same BGE, reranker, llama.cpp server and Qwen3-8B GGUF, plus Qwen2.5-1.5B GGUF. [The teacher module](cli_teacher46.py) pins both GGUF checksums. The MLX run used Apple silicon, Python 3.12, MLX 0.33.0, mlx-lm 0.32.2 and the [Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). Point `STUDENT_PATH` at a clean local copy. Training expects an unused output directory. The training command rebuilds development artifacts in a new folder. For verification point the command at the existing archive and use its original digest as `FREEZE_SHA`.

```sh
python -m examples.improvement.cli_check50 --folder dist/p50-development train \
  --server "$LLAMA_SERVER" --small "$QWEN_15B_GGUF" --large "$QWEN_GGUF" --model "$STUDENT_PATH"
python -m examples.improvement.cli_check50 --folder dist/p50 verify --digest "$FREEZE_SHA"
```

Offline verification checks the matching source, saved inputs, receipts, model and adapter digests, search and grading. It uses the P50 recording alone and performs no fresh inference. Local hashes and a one-time lock help reproduce a study. Use a separate custodian and fresh cases for future acceptance.

The [preflight check](post_training_study.py) now vetoes known losses against both P28 and P45 before loading independent requests. To inspect this decision alone, run the following command with the original P45 archive available.

```sh
python -m examples.improvement.post_training_study --folder dist/p50 --digest "$FREEZE_SHA" preflight
```

The original recording below predates this check. Its selection stage guarded P28, while acceptance guarded both references. Replaying the new check would have rejected that candidate for losing four P45 development answers and 23 P45 historical answers. The original recording and independent verdict remain unchanged.

### What transferred

Adding documentation raised the 1.5B teacher from 6 to 17 and the 8B teacher from 46 to 50 correct out of 88. The 8B teacher with documentation produced 125 correct individual training steps. Only 119 in 93 complete workflows survived. The verified, preference and reward policies tied at 71/88 on development, up from 59/88. Recorded time selected the menu-only reward model for selective calls.

| Policy on fresh synthetic requests | Passed out of 48 | Complete pairs out of 24 | Warm routing time |
| --- | ---: | ---: | ---: |
| P28 | 32 | 9 | 2.861 s |
| P45 | 35 | 12 | 3.014 s |
| P50 with 11 student calls | 33 | 10 | 3.064 s |

P50 fixed one P28 error without losing a P28 success. It lost three P45 successes, so the gate kept P28. On these same new requests, standalone student scores were 3 before training, 24 with ordinary supervision, 25 with distillation, 28 with verified supervision, 19 after DPO and 28 after reward training. The base model emitted the same action 41 times under the constrained menu. This comparison is specific to the prompt and action vocabulary. Timings exclude initialization, orchestration and execution. Development estimates reuse warm measurements and charge an additional readout for adapted policies. Acceptance measures the live calls directly. The tasks use synthetic wording and some shared fixtures, so generalization to user traffic remains unmeasured.

## Protect multiple references and verify new workflows

[The study runner](study55.py) uses [the measured-action API](../../docs/api.md#optimize-against-multiple-references). It freezes selection on existing records before any new CLI requests are passed to a predictor. [The CLI adapter](assistant55.py) supplies project-specific measurements and a partial reviewer based on command contracts. [The workflow panel](workflow_panel52.py) supplies isolated projects, arguments and state checks.

1. **Check feasibility.** With a maximum of eight directed switches, starting from P28 requires 21 to preserve all P45 successes. Twelve of those transitions have no development examples. Starting from P45 requires two. Costs include every active call, even if the answer stays unchanged.
2. **Screen alternatives.** The fixed development probes cover two teacher sizes with and without documentation and a cascade that uses a student on abstentions. No probe earned a full evaluation. The local research catalog enabled TF-IDF and ridge fallbacks. The search also tested 12 existing student configurations, a guarded training trial and the partial reviewer. Only trusted local code can run.
3. **Protect prior behavior.** Four MLX trials start from the verified 0.6B adapter using cached activations. Each stops at its first check when a known success is lost. The slowest learning rate produced two more development successes while dropping one demonstration. Strict retention keeps the original weights. One step cannot isolate the effect of KL regularization.
4. **Freeze and check.** Only the 88 development requests influence ranking. Another 1,538 historical decisions can veto a change. The 48 public P50 requests provide a separate veto against all three archived arms. The selected policy got 36/48 with no lost successes. The new panel has 20 distinct fixture and action combinations, 15 families and 18 source tests. Provenance is checked at test-function granularity. Text deduplication and workflow hashes cannot rule out every semantic overlap.

### Recorded outcome

| Policy | Development cases | Complete groups | New cases | Complete new groups | Warm routing total on new cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| P28 | 59/88 | 36/64 | 16/20 | 11/15 | 1,443.8 ms |
| P45 | 65/88 | 42/64 | 16/20 | 11/15 | 1,505.7 ms |
| Selected P55 | 76/88 | 53/64 | 16/20 | 11/15 | 1,505.8 ms |

**Keep P28.** The selected policy made three review calls and abstained each time. All arms returned the same 20 commands. Five successes completed ordinary actions and eleven correctly refused invalid operations. Four requests failed at routing. None of the four needed corrections was represented in the development transitions. The task measures one command choice with fixed arguments on authored scenarios. It does not assess free-form argument generation, multi-step recovery or user traffic. Warm totals exclude model loading, setup and execution. Treat these now-public cases as regression data.

### Reproduce the study

The CLI example requires the original P31, P44, P45 and P50 local archives. The small [transfer example](transfer55.py) runs from a clean checkout without these archives or accelerator dependencies.

```sh
python -m examples.improvement.transfer55
```

The refund simulator improved from 0/14 to 13/14 on its public holdout, increasing calls from 18 to 50. The inference replay preserved all 24 answers and token sequences. The sum of mean first-token times plus one cache build fell from 962.8 to 325.1 ms. These are historical comparisons. Neither counts as a fresh acceptance success.

For offline CLI verification of P55, use revision `9e116b8` and pin both digests. Its source inventory includes every Python module in the project at that revision. Add `--execute` to repeat the isolated CLI checks without running model inference.

```sh
python -m examples.improvement.study55 verify \
  --digest 68df5da437fabeb628a00a95cfb8042af4924308d641cf5b8cbc4bab7c17b6c6 \
  --receipt 2da24a7e6e335cff0b0459f29538b32510b889dd0a215c0ef2f2db859f1daa64
```

For another study, supply an unused panel with prior examples in its history, an unused output folder, the original archives and the MLX environment above. The same local server binary is required at preparation and submission. Set `FREEZE_SHA` to the digest printed by `prepare`.

```sh
python -m examples.improvement.study55 --folder dist/next prepare \
  --server "$LLAMA_SERVER" --small "$QWEN_15B_GGUF" --model "$QWEN_GGUF" --student "$STUDENT_PATH"
python -m examples.improvement.study55 --folder dist/next check \
  --digest "$FREEZE_SHA" --server "$LLAMA_SERVER" --model "$QWEN_GGUF" \
  --small "$QWEN_15B_GGUF" --encoder "$BGE_TRAIN_PATH" --reranker "$RERANKER_PATH" --student "$STUDENT_PATH"
```

The ledger at `~/.cache/yoomi/cli-workflows.sqlite3` reserves every source, family, task and workflow before inference. Changing output directories does not reset it. Interrupted inference spends the panel. If grading is interrupted after the submission has been recorded, run `resume --digest "$FREEZE_SHA"` with the same folder, environment and ledger. Replaying evidence never changes the deployed policy.

## Acquire data and make a stop decision

**The CLI routing experiment stops here.** In a single independent comparison, P28, P45, P55, an unaugmented control and the augmented candidate made the same 22 choices. All passed 11 cases and 7 of 16 complete groups. The candidate used 4.12% more warm routing time than P28. P28 stays in place.

[The data API](../../docs/api.md#acquire-verified-data-for-missing-decisions) works with a host-supplied action menu and verified workflows. [This adapter](active56.py) runs one bounded intervention.

- Audit all 38 CLI actions and the four errors from the now-public P55 panel. Training already covered 38 actions. Development covered 25, with no support for any of the four needed switches.
- Choose 32 of 40 [authored workflows](pool56.py) before evaluating the proposed actions. Run them in isolated projects, inspect expected effects and keep 16 on each side of the train and development split. Generate 22 variants by placing a distracting prior task before the current request. They keep the original fixture and family and earn no additional workflow count. These contexts are synthetic. The original CLI receipt verifies the operation and does not independently establish language equivalence.
- The expanded development set covers 29 actions and reproduces all four error directions. Both arms see the same 115 development requests in 77 groups. Each uses the same frozen BGE encoder, an eight-switch limit and a warm routing cap of 110% of P28. Three readouts compete on each side, using nearest examples, a linear ridge head and a weighted linear head with negative targets from verified errors. The last two readouts coincide in the control because it has no new labels. The augmented fit adds 27 training inputs, including 11 variants, with 15 observed negatives. Each policy pays for every review it schedules.
- Preserve all historical successes. The P55 reference passed 85/115 and 57/77 groups. The control passed 94/115 and 65/77 groups. The augmented treatment passed 100/115 and 66/77 groups. The latter repaired two of four P55 errors on the retired panel, reaching 18/20. These are development diagnostics.
- Freeze a single treatment and control before opening [22 additional workflows](fresh56.py). The [runner](study56.py) records their predictions together, then runs the fixed commands in separate projects. The previous 20 cases and this panel differ in both source and difficulty. Their raw percentages are not a trend. On the new panel, 7 of 18 ordinary operations and all four expected refusals succeeded. Of the 11 misses, nine never reached the reviewer. It chose correctly on the two other misses, but the frozen switches did not permit either correction. The 22 cases are now public regression data.

### Replay the recorded comparison

The example needs the original P44, P45, P50, P55 and P56 study records, NumPy and the matching source checkout. Use the receipt from the independent run. Add `--execute` to repeat the pool and blind CLI checks in temporary projects. Neither command retries inference.

```sh
python -m examples.improvement.study56 verify \
  --digest eff9c55359d49a253f5d714f6a00cd1d11e8795b4ef5462d780ae2c2d0d108bd \
  --receipt a200ec5a9c45b8c5a0b6b54c4a1a95e7d81c17a9fb65a507820e23f5b4cc8aca
```

For a different study, supply a fresh panel and update its history with all public workflows and contrasts. The `prepare` and `check` subcommands require the original P31 assets and `--encoder`, `--reranker`, `--model` and `--server` in the same MLX environment. Specify an unused `--folder` before the subcommand, and pass the printed freeze to `check --digest`. Keep the same local ledger as P55. If scoring stops after the blind document is recorded, use `resume --digest` with the existing folder and ledger. The result is never promoted automatically.
