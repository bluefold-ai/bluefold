# Auto improve in the desktop app

Open **Regression → Auto improve**. Start with **Import agent results** if the project has no cases yet. Use two UTF-8 JSONL files with different version names. Each row needs an ID, prompt, expected short label and recorded response.

```json
{"id":"west-04","prompt":"What time does the train arrive?","expected":"rail","response":"bus"}
```

Use distinct IDs and prompts across development and validation. Reserve new sources for validation. Reusing a validation set to guide subsequent changes makes it development data. Each version can have up to 5,000 cases. Local training needs at least four development cases, two labels and at most 250,000 development prompt characters. External checks, simulations, incomplete answers and edited trials are ineligible.

1. Select the development version and read the failure groups. Choose **Import another version** if needed.
2. Select **Train classifier**, pick the independent version and enter the accuracy target, strategy count and millisecond limit. **Replay rules** is also available for testing corrections on saved responses.
3. Click **Start improving**. The app fits a multiclass perceptron on the expected labels. The eight configurations use words, words with character trigrams, word pairs or both, with and without automatically shortened contrast examples. Each fit stops after a clean pass or 12 passes.
4. Review the four-fold scores. IDs sharing a prefix before the final hyphen stay together when at least four such groups exist. Otherwise the app splits by case. Training uses development examples only. It ranks by held-out accuracy, then worst fold, and selects the first configuration that improves development results without losing a pass or exceeding the time limit.
5. Check the independent result. The candidate must improve validation accuracy, preserve all passes, meet the accuracy target on both sets and stay within the limit for both mean and p95. Each timing covers three warm passes of the local classifier, excluding training, loading and the original agent. No agent commands, provider requests or remote jobs run. Use the [Python runner](../examples/inference/docs-assistant/strategy/) for custom prompt, routing and model builders.

**Save report** downloads JSON with case IDs, labels and trial measurements. A selected classifier includes input terms in its weights, even when blocked. Treat the file as private. Nothing is activated. Inspect a saved candidate locally from a trusted report with the same Yoomi checkout.

```python
import json
from pathlib import Path
from yoomi.local_classifier import predict

report = json.loads(Path("yoomi-improvement.json").read_text())
if report.get("model"):
    print(report["decision"], predict(report["model"], "When is the next train?"))
```

## Generate contrast pairs

In **Train classifier**, enable **Generate contrast pairs** and choose 2, 4, 6 or 8 strategies. Each configuration runs once on the original data and once with generated pairs. This option applies to initial training only and is off by default.

Yoomi finds labels that the recorded agent confused. It extracts English requests from correct examples on both sides and reuses their wording in a shared question frame. Each training fold generates its own examples, up to two pairs per label combination and 48 pairs overall. Unsupported or conflicting wording and duplicate pairs are skipped. If no pairs qualify, only the plain configurations run. A collision with held-out or independent inputs stops the run.

Review **Plain** and **With pairs** for the four-fold totals. A paired model must beat the matching plain fit in cross-validation. If selected, it must also beat that fit on independent validation and preserve all its correct answers. The usual accuracy, regression and speed checks still apply. **Preview generated pairs** shows the final training examples and source IDs. Saved JSON includes this local text, so review it before sharing. Generation runs locally and leaves the original records intact.

The [CLI Assistant study](../examples/inference/docs-assistant/pair-loop/) also tests a command-specific action catalog and a ridge classifier.

## Compare architectures

In **Train classifier**, turn on **Compare architectures**. This option uses three strategies and turns off **Generate contrast pairs**. The text control is an averaged perceptron with words and word pairs. The semantic model learns a vector for each term from the labels it appears with, then compares the request with a typical vector for each label. A two-stage classifier starts with the text control and consults the semantic model on close calls. Training runs locally without downloading embeddings.

Read **Correct** and **Reviewed** across the same four held-out folds. The second stage runs when the top two scores tie or the gap is at most 25% of a positive top score. It changes an answer only when the runner-up is its unique positive first choice. The report counts corrected answers and lost passes separately.

To qualify, a new architecture must beat the text control in cross-validation and satisfy the usual development and latency checks. A two-stage model must have routed at least one held-out request. The text control can itself qualify. On independent validation a new architecture must also beat the text control and preserve its passes, in addition to improving on the recorded agent. A final diagnostic checks how many control errors the reviewer could correct even if every case were routed. This check runs after scoring and cannot change the selection.

The [CLI Assistant experiment](../examples/inference/docs-assistant/architecture-loop/) uses a ridge text classifier and additionally tests latent semantic analysis. Its Python runner requires NumPy.

## Train pair experts

In **Train classifier**, enable **Train pair experts**. This runs three local strategies on the same four folds. The control is a text classifier. The other two add binary experts trained on words and adjacent word pairs, or on words and character fragments. The three optional comparison modes are mutually exclusive.

Within each training split, three inner folds identify mistakes where the correct label came second. Yoomi keeps the 24 most frequently confused pairs with at least three examples per label. Each expert learns from only its own two labels. **Training label pairs** lists the full fit's pairs, example counts and inner-fold mistakes. Outer folds discover their own lists.

At prediction time the leading score must be positive, and the gap to second place must be at most 25% of the leading score. Only an expert for those two labels can change the answer. It needs a net vote for the runner-up worth at least 25% of the total absolute evidence. If no expert qualifies, the original prediction stands.

**Reviewed**, **Fixed** and **Lost** count held-out decisions relative to the text control. A challenger must actually run experts in cross-validation, beat the text control there and on independent validation, and preserve its validation passes. The usual recorded-agent, accuracy and latency checks still apply. The text control can qualify on its own. The report includes training terms and labels. Keep it private.

See the [CLI Assistant experiment](../examples/inference/docs-assistant/expert-loop/) for additional routing limits, a ridge text classifier and timings on reviewed cases.

### Fill expert gaps

Enable **Fill expert gaps** under **Train pair experts** to focus the same three strategies on repeated close calls. Within each training split Yoomi scores unseen groups in four inner folds, or three when only three groups are available. It requires a positive leading score and a correct runner-up within 50% of that score at least twice per pair. Pairs confused in both directions rank first. The final prediction threshold remains 25%.

For each selected pair, Yoomi can generate up to two examples per label. It reuses the action in a correctly classified training request, prefers terms from errors for the same label and puts both actions in a common request frame. Each generated pair trains only its own expert. No generated example enters the primary classifier. If suitable wording is missing, that expert keeps its original examples. A match with a validation or held-out prompt stops the experiment.

The report shows the number of generated examples for the final fit and for each pair. Its `directions` array counts first-label predictions that should have been the second, then the reverse. Raw generated requests are omitted. A zero count means no examples were added. A two-label averaged perceptron has opposite scores, so it cannot produce a qualifying close call. In that case the text control can still qualify.

The [CLI Assistant study](../examples/inference/docs-assistant/gap-loop/) also compares each specialist with the same specialist trained without new examples, then checks the selected model on a separate set of confusing requests.

### Focus on current request

Under **Train pair experts → Fill expert gaps**, enable **Focus on current request**. Use English short-label tasks with background details that can distract from the requested action. For example, a user might mention a completed installation before asking to watch a training run.

Yoomi generates up to eight matched pairs per selected expert from supported actions in each training split. Two requests share the same background but ask for different actions. Some put the action first. A small linear model learns which clause is the request using leading words, question forms and time cues. Each expert scores the chosen clause using words and their likely roles as actions and objects. These are English language heuristics and can miss implicit requests.

The three strategies are a text refit, intent experts and cautious experts. Both expert variants review only close calls within 25% of the top score. Changing the answer takes two distinct supporting content words and a net vote for the runner-up worth at least 25% of the total absolute evidence, or 50% for the cautious variant. A weak vote, too few cues or ambiguous clauses cause an abstention. The report separates these cases from agreements with the text classifier. Matching prompts and extracted clauses stay out of the report, though model weights still contain terms from training data.

The [CLI Assistant study](../examples/inference/docs-assistant/intent-loop/) also uses documented actions, a ridge classifier, wider routing and separate evaluations for general requests and changes of intent. Its results apply to that configuration.

### Learn routing limits

Enable **Learn routing limits** under **Focus on current request** to vary the maximum score gap by label pair. The option is off by default and applies only to initial training. The three strategies are the text refit, routed experts and cautious routed experts. The two expert strategies use the same limits and keep their respective 25% and 50% vote requirements.

Within each training split, Yoomi takes development groups in order of first appearance in the imported data. It starts with four groups, tests the experts on the next groups and then adds those groups to the training set. This replay measures how often a review fixed a mistake or lost a correct answer.

The maximum gap can be 10%, 25%, 40%, 50% or 75% of the leading score. A loss rules out that limit and any wider one. Yoomi favors the narrowest remaining limit with the most fixes. Without earlier evidence, the limit stays at 25%. Earlier wins can bring back a label pair missing from the current shortlist. If the refitted experts overturn a correct text prediction on their own training data, Yoomi tightens the limit or removes the expert. Only earlier group evaluations can earn a wider limit.

Open **Training label pairs** to inspect the final fit's limits, restored pairs and earlier counts of reviews, fixes and losses. The four-fold scores and independent validation results are separate. Yoomi caches matching replay outcomes, including label pairs, in this project's `eval/expert-routes.json`. Prompts and independent validation cases stay out of the cache. The cache stays local to the project, even if you later share research scores.

See the [CLI Assistant routing study](../examples/inference/docs-assistant/routing-loop/) for a separate evaluation.

### Distinguish what to keep

Enable **Distinguish what to keep** under **Learn routing limits** for requests that name both a change and something to leave alone. For example, “Cancel the hotel and leave the flight alone” and “Leave the hotel alone and cancel the flight” use the same words but call for different actions. This option is off by default and applies only to initial training.

Within each training split, Yoomi builds up to twelve additional pairs per expert that swap what to change and what to leave alone. It checks generated prompts against recorded inputs and both clauses against held-out inputs. A small classifier learns English phrases that mark exclusions, such as “leave” or “do not”. During review, the expert sets those clauses aside before scoring the request. Unfamiliar wording can still lead to mistakes.

The three strategies are the text refit, scope experts and cautious scope experts. Both expert strategies use the learned routing limits. An expert strategy needs both matched requests and at least one additional scope pair in the final fit to qualify. The text refit can still qualify on its own.

The report shows the additional pair count for the final fit and, under **Training label pairs**, for each expert. These counts are separate from the matched pairs. Generated prompts and extracted clauses stay out of the report. Model weights can still contain training terms.

See the [CLI Assistant scope study](../examples/inference/docs-assistant/scope-loop/) for comparisons with and without the extra training.

## Bottleneck analysis

When initial training is blocked or no strategy qualifies, open **Compare training data and features**. Yoomi runs four additional diagnostic fits per development fold. It splits each training fold into complementary halves by label, then compares a word classifier on each half and the full fold. A fourth fit adds character trigrams and word pairs to the full fold. All four predict the same held-out cases. Independent validation prompts and labels stay outside these probes.

- **Coverage** suggests testing more varied examples. Yoomi flags a missed label with fewer than two examples in its training fold. Otherwise the full fit must beat both halves overall and their average in at least three folds.
- **Representation** suggests testing richer features when the alternative improves on the full word model in at least three folds. Both gain tests require at least two additional correct answers and 0.5 percentage points overall. The larger qualifying gain takes priority.
- **Possible ambiguity** flags a baseline miss when at least 80% of the distinct words in the two requests are shared with a differently labelled training case. The missed request needs at least three distinct words. Review takes priority when at least half of the misses are flagged. Labels stay unchanged.
- **No clear bottleneck** means these checks found insufficient evidence for a direction. The probes cannot prove that the model has reached its limit.

The local report includes up to ten baseline misses and the aggregate fold scores. The category can influence research ordering. The [CLI Assistant study](../examples/inference/docs-assistant/diagnosis-loop/) uses the same probe design with a ridge classifier, fixed seed examples and a separate final evaluation.

## Research alternatives

If the first report is blocked or no strategy qualifies, choose **Research alternatives**. Yoomi matches the previous outcome against saved local reading and bundled paper notes. It displays hypotheses and links, builds up to eight new combinations of supported methods, and tests them with the same time and accuracy limits. This desktop step uses local resources only. No remote code is downloaded or executed.

If Yoomi blocks the candidate or keeps the baseline and untried methods remain, choose **Continue research**. Each round keeps the same limits. Stop when a candidate is ready for review or the available methods run out.

The validation set has now influenced the research question. Treat any gains as exploratory. Check new inputs before adoption. The exported research report includes `research.plan` and, if selected, a Python training module in `research.source`. To inspect repeated predictions efficiently, load `report["model"]` once with `yoomi.research_program.compile_model` and call the resulting function on each prompt.

The [CLI Assistant experiment](../examples/inference/docs-assistant/research-loop/) also demonstrates public paper search, a second training round with a ridge control and evaluation on a new set.

## Experiment memory

Yoomi saves research trial summaries in the project's `eval/traces.sqlite3`. Open **Strategy history** to inspect skipped methods, cross-validation results, fixes, losses, and p95 latency. Only the selected candidate has validation results. Exact matches skip repeat trials. Results from similar workloads can change the order of testing. Every selected method still has to pass the current checks.

**Share method scores locally** is off by default. Turn it on before a research round to use and contribute summaries across projects sharing the same [Yoomi home](desktop.md#local-files) on this computer. The file `classifier-methods.json` holds up to 512 entries with the method name, a hashed workload profile, cross-validation accuracy, development regression rate, and mean and p95 latency. It contains no project IDs, prompts, labels, answers or weights. Turning sharing off stops reads and writes to this file and keeps existing summaries.
