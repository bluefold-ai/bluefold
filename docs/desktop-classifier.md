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
