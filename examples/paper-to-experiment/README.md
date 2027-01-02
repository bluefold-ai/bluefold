# From paper to experiment

[Try the browser demo](https://yoomi-labs.github.io/yoomi/paper/) · [Watch the walkthrough](https://yoomi-labs.github.io/yoomi/paper/walkthrough.mp4) · [Inspect the questions](questions.json)

## Can five answers beat one?

In [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171v4), Wang et al. (ICLR 2023, Section 2) sample several solutions and aggregate the final answers. We adapted that idea to a small model and 16 original arithmetic questions.

**Our prediction** was that five sampled answers would yield more exact matches than one greedy answer while keeping every previously correct answer. We counted the input and output tokens for both methods.

| Method | Exact matches | Fixed | Regressed | Total tokens |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 3/16 | — | — | 3,499 |
| Vote of 3 | 8/16 | 5 | 0 | 10,273 |
| **Vote of 5** | **8/16** | **5** | **0** | **17,220** |
| Vote of 7 | 9/16 | 6 | 0 | 24,167 |

**Why did the score improve?** On [Q02](https://yoomi-labs.github.io/yoomi/paper/?k=5&q=Q02), the theater seats 9 × 15 − 7 = 128 people. Greedy gave 72. Two samples gave 128, one gave 72 and two could not be parsed. In the four other fixes the greedy output itself did not parse. Exact match here measures both arithmetic and format compliance. We cannot tell how many of the unparsed outputs contained correct arithmetic.

Three votes achieved the same score as five on this run, saving 6,947 tokens. On [Q07](https://yoomi-labs.github.io/yoomi/paper/?k=7&q=Q07), moving from five samples to seven broke a tie and fixed one more answer. These exploratory comparisons share samples. One small study cannot establish a general effect or replicate the paper’s benchmark scores.

### When a tie changes the score, and when it does not

In the three-sample replay, each parsed answer below appears once, so the
earliest tied answer wins. Reversing the order therefore changes the winner
in both cases, but only one of these two changes affects correctness in
this recording:

| Question | Recorded winner | Reversed winner | Reference | Effect of reversing |
| --- | ---: | ---: | ---: | --- |
| [Q08](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order) | 70 | 56 | 70 | Correct becomes wrong |
| [Q05](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q05#order) | 15 | 43 | 32 | Wrong stays wrong |

On Q08 the recorded order puts the correct 70 before 56, while on Q05
neither 15 nor 43 matches the reference answer of 32. The first sample in
each case could not be parsed, so it abstained and did not break the tie.
It still cost tokens: 240 tokens on Q08 (146 input and 94 output) and 185
tokens on Q05 (146 input and 39 output), because those tokens were used
before the parser found no final answer to count.

## Open the comparison in Yoomi

Clone the repository, then run these commands from its root in a Python 3.11+ virtual environment. Once Yoomi is installed, the default replay works offline and needs no model.

```sh
python -m pip install -e .
python examples/paper-to-experiment/replay.py ./paper-demo
```

1. In [Yoomi](https://yoomi-labs.github.io/yoomi/#download), choose **Home → Open folder…** and open the new `paper-demo` folder. The web client started with `yoomi open` works too.
2. Select **Verify change** under **Planned change**. You can also open **Monitor → Q01 · greedy · fail → Verify change**. The change plan cites the paper. Four correct answers (25%) would beat the baseline of three. The candidate clears this goal with no regressions.
3. In **Regression**, compare `greedy` with `vote-5`. Check **Evidence and usage** for total tokens. **Review report** still blocks release. Eight failures remain and runtime status is unknown.
4. Change the sample count with `--k 3` or `--k 7`. Choose a new output folder for every replay. The script refuses to replace an existing folder.

For a linked citation in the desktop app, add `--save-paper`. This optional step looks up arXiv 2203.11171v4 online and saves the record to your Yoomi library. Open **Research → Library** to read it. The default replay includes the reference as text and leaves your library alone.

```sh
python examples/paper-to-experiment/replay.py ./linked-demo --save-paper
```

[replay.py](replay.py) reconstructs a single model span per greedy answer, labels it with the reference integer, saves the change plan and scores the vote as an answer-only candidate through the [Yoomi API](../../docs/api.md#agent-eval). The spans carry the observed token counts. Runtime status, prices and elapsed times remain unknown.

## Run on a remote GPU

Use a hosted model or [forward a private GPU server over SSH](../../docs/remote-gpu.md#choose-a-model-endpoint). You only need Python 3.11+ on the client. The recorder uses the standard library for remote calls. The service must accept OpenAI-compatible chat completions with a seed and return `usage.prompt_tokens` and `usage.completion_tokens`.

1. Replace `team/model` with the served model ID and the URL with your server’s API base. For an SSH forward, use `http://127.0.0.1:18000/v1`. If the server requires authentication, set its token in an environment variable and pass its name via `--key-env`. Omit that flag for a server without authentication.
2. Preview the full request count. A dry run makes no network calls and does not require a key.

```sh
python examples/paper-to-experiment/record.py team/model remote.json --base-url https://gpu.example.org/v1 --key-env YOOMI_GPU_KEY --dry-run
```

3. Remove `--dry-run` to submit **128 requests**. The provider may charge for them. The server receives the system instruction, a worked example, each question, the model ID and sampling settings. Reference answers stay on the client. The default timeout is 120 seconds per request. Change it with `--timeout`.

```sh
python examples/paper-to-experiment/record.py team/model remote.json --base-url https://gpu.example.org/v1 --key-env YOOMI_GPU_KEY
```

4. In the [interactive demo](https://yoomi-labs.github.io/yoomi/paper/), choose **Load recording** and select `remote.json`. The browser scores the file on this device. It accepts the original 16 questions in order, with seven samples each. Share links are disabled for imported data. Review your model ID and the results before sharing an exported report.
5. For a desktop comparison, install Yoomi as above and run `python examples/paper-to-experiment/replay.py ./remote-demo --recording remote.json`. You can use this path with custom questions too.

Each run writes a new file only after all calls succeed. If a request fails, check the connection and usage before starting over. Providers can differ in sampling defaults and seed handling. Remote results can differ from the bundled example.

## Collect new answers locally

[record.py](record.py) runs a local chat model. Install the optional Python binding in a compatible environment and supply a GGUF model you already have. A run makes 128 calls. Use `--gpu-layers 0` for CPU inference or `--questions PATH` for another file in the same format.

```sh
python -m pip install llama-cpp-python==0.3.16
python examples/paper-to-experiment/record.py /path/to/model.gguf fresh.json
python examples/paper-to-experiment/replay.py ./fresh-demo --recording fresh.json
```

To use the browser data directly, choose **Get data** and pass the downloaded JSON to `--recording`. **Save report** exports the selected comparison as Markdown.

### Recording protocol

- We used Qwen2.5 1.5B Instruct, Q4_K_M, llama-cpp-python 0.3.16 on Apple silicon. The [recording](../../site/paper/recording.js) includes the model file digest, prompt, worked example, sampling settings, seed rule, parsed answers and token counts. It omits completion text. New draws can vary across runtimes and hardware.
- One greedy completion at temperature 0 and seven sampled completions at 0.7 use the same question and worked example. Each completion has a 256-token limit. The reference answer stays out of the prompt.
- We score the first five samples for the main test. The first three and all seven give two additional views of the same recording. The greedy completion never votes.
- The parser requires a trailing integer labeled `Answer:`. It ignores letter case and bold markers and accepts a final period. A missing answer abstains but still costs tokens. The most frequent integer wins, including when just one answer parses. The earliest tied answer wins a tie. A vote with no parsed answers fails.

**Next experiment.** Would the gain survive a requirement for two matching answers? Keep the cases and draws fixed, then report abstentions, fixes and regressions. [Propose your experiment](https://github.com/yoomi-labs/yoomi/issues/new?template=experiment.yml).
