[![Yoomi — Your own AI research team.](https://raw.githubusercontent.com/yoomi-labs/yoomi/main/docs/brand/readme.png)](https://yoomi-labs.github.io/yoomi/)

Yoomi is an open-source agent for improving AI agents, fine-tuning models and optimizing inference. Set a goal and a budget. Compare each trial with your baseline and see what got faster, what improved and what broke.

[Download for macOS, Windows or Linux](https://yoomi-labs.github.io/yoomi/#download) · [Source code](https://github.com/yoomi-labs/yoomi) · [Docs](https://github.com/yoomi-labs/yoomi/blob/main/docs/desktop.md) · [Contribute](https://github.com/yoomi-labs/yoomi/blob/main/CONTRIBUTING.md)

## What would you like to optimize?

- [**Agents**](https://github.com/yoomi-labs/yoomi/blob/main/docs/eval.md#start-with-your-own-results) · Replay a failure and check whether a routing change breaks a previously correct answer.
- [**Model post-training**](https://github.com/yoomi-labs/yoomi/blob/main/docs/post-training.md#auto-training) · Set a trial budget and compare the answers that changed after fine-tuning.
- [**Inference**](https://github.com/yoomi-labs/yoomi/blob/main/docs/remote-gpu.md#optimize-inference) · Benchmark serving settings on the same prompts and compare latency and cost per correct answer.

[Replay three comparisons on CPU or bring your own Python evaluator](https://github.com/yoomi-labs/yoomi/tree/main/examples/improvement).

## Worked example · Would you ship a CLI Assistant that scored 96/96?

Our assistant picks a command for each request. Yoomi tested 13 combinations of search terms proposed by Codex. On the 96 questions used for tuning, the best version fixed all 12 mistakes and cut model calls from seven to five.

On 48 questions held back, the score rose from **26/48 to 31/48**. Seven answers improved, but two broke. The assistant sent both chart exports and tool installations to the log reader. **We kept the original search.**

[Inspect all 144 answers](https://yoomi-labs.github.io/yoomi/cli-assistant/) · [Rescore the experiment](https://github.com/yoomi-labs/yoomi/blob/main/docs/cli-assistant-study.md) · [Test your own agent](https://github.com/yoomi-labs/yoomi/blob/main/docs/regression.md)

## Two more experiments on an Apple M4 Pro

- [**Can we speed up the first token?**](https://yoomi-labs.github.io/yoomi/#docs-assistant) A warm cache cut Qwen2.5’s median time to first token from **109.3 ms to 12.5 ms** after a 104.4 ms cache build. Both runs missed the same three commands.
- [**Should we train longer?**](https://yoomi-labs.github.io/yoomi/#banking77) SmolLM2 improved from **62/80 to 64/80**. All seven new errors routed transfer cancellations to the refund queue.

## Explore the app

Use [past results](https://github.com/yoomi-labs/yoomi/blob/main/docs/experiment-memory.md) to plan a training run on your GPU. Or explore these examples in your browser without an account.

- [**Post-training**](https://yoomi-labs.github.io/yoomi/#post-training) · Would you stop at step 60 if validation loss started rising?
- [**Inference**](https://yoomi-labs.github.io/yoomi/#inference) · Which setting gets all eight simulated refunds right within 250 ms?
- [**Profiling**](https://yoomi-labs.github.io/yoomi/#profiling) · How much of a 350 ms wait for the first token came from the vLLM server queue?
- [**Agents**](https://yoomi-labs.github.io/yoomi/#example) · Why did a simulated refund agent confirm payment after both receipt lookups failed?
- [**Experiments**](https://yoomi-labs.github.io/yoomi/#experiments) · How many requests need to share a prompt before caching saves time on an M4 Pro?

## Yoomi Labs

[Turn a paper into an experiment](https://yoomi-labs.github.io/yoomi/#research) or [test a GPU kernel change](https://github.com/yoomi-labs/yoomi/blob/main/docs/kernel-profiling.md#compare-a-kernel-change). [Audit a fine-tuning dataset](https://yoomi-labs.github.io/yoomi/labs/template-overlap/) where all 40 test messages reuse a training template, or [reproduce a prefix-cache experiment](https://github.com/yoomi-labs/yoomi/tree/main/examples/inference/prefix-cache) on Apple silicon.

[Propose a reproducible experiment](https://github.com/yoomi-labs/yoomi/issues/new?template=experiment.yml) · [Report a hardware test](https://github.com/yoomi-labs/yoomi/issues/new?template=compatibility.yml) · [Roadmap](https://github.com/yoomi-labs/yoomi/blob/main/ROADMAP.md)
