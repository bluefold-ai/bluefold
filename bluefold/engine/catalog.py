"""Tools for the rest of the job: judging, watching, data and serving, and training tools we only list.

Name, version, licence, hardware and purpose were read on each project's own pages on 2026-12-23: the README at the link,
and PyPI, npm or the releases page for the version. lm-eval, Inspect and promptfoo have the version whose files Loopomi reads.
"""

GITHUB = "https://github.com/"
ANY = "any computer"

# id: (kind, name, version, licence, methods, hardware, link, what it is for, what to know before choosing it)
OTHERS = {
    "openrlhf": ("train", "OpenRLHF", "0.12.0", "Apache-2.0", ["sft", "dpo", "reward", "ppo"], "NVIDIA, usually several cards", "OpenRLHF/OpenRLHF/tree/v0.12.0",
                 "Trains large models with feedback, spread over many graphics cards.", None),
    "nemo-rl": ("train", "NeMo RL", "0.8.0", "Apache-2.0", ["sft", "dpo", "grpo", "reward"], "NVIDIA, on Linux", "NVIDIA-NeMo/RL/tree/v0.8.0",
                "NVIDIA's library for training with feedback, from one graphics card to many computers.", None),
    "verifiers": ("train", "verifiers", "0.5.2", "MIT", [], "not stated by the project", "PrimeIntellect-ai/verifiers/tree/v0.5.2",
                  "Builds tasks with automatic scoring, to train and test models on.", None),
    # https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/README.md
    "lm-eval": ("evaluate", "lm-eval", "0.4.13", "MIT", [], "depends on where the model runs", "EleutherAI/lm-evaluation-harness/tree/v0.4.13",
                "Runs well-known benchmarks on a model.", None),
    "inspect": ("evaluate", "Inspect", "0.3.298", "MIT", [], "depends on where the model runs", "UKGovernmentBEIS/inspect_ai/tree/0.3.298",
                "Tests models and agents on tasks you write, or on ready-made ones. From the UK AI Security Institute.", None),
    "promptfoo": ("evaluate", "promptfoo", "0.126.0", "MIT", [], "depends on where the model runs", "promptfoo/promptfoo/tree/0.126.0",
                  "Compares prompts and models side by side with checks you define.", "Now part of OpenAI."),
    "nemo-gym": ("evaluate", "NeMo Gym", "0.7.1", "Apache-2.0", [], "any computer; a graphics card only for the model itself", "NVIDIA-NeMo/Gym/tree/v0.7.1",
                 "Has agents do tasks, scores every try, and can use the results for training. From NVIDIA.", "It replaces NVIDIA's NeMo Evaluator, which ends on 30 December 2026."),
    "deepeval": ("evaluate", "DeepEval", "4.3.7", "Apache-2.0", [], "depends on where the model runs", "confident-ai/deepeval/tree/python-v4.3.7",
                 "Tests an app that uses a language model, in the style of unit tests.", None),
    "lighteval": ("evaluate", "lighteval", "0.13.0", "MIT", [], "a processor or graphics cards", "huggingface/lighteval/tree/v0.13.0",
                  "Hugging Face's benchmark runner, with more than a thousand tasks.", None),
    "evalscope": ("evaluate", "EvalScope", "1.16.0", "Apache-2.0", [], "depends on where the model runs", "modelscope/evalscope/tree/v1.16.0",
                  "Runs benchmarks and measures how fast a model answers. From ModelScope.", None),
    "trackio": ("watch", "Trackio", "0.47.1", "MIT", [], ANY, "gradio-app/trackio/tree/trackio@0.47.1",
                "Records the numbers of training runs on your own computer and shows them as charts.", None),
    "mlflow": ("watch", "MLflow", "3.19.0", "Apache-2.0", [], ANY, "mlflow/mlflow/tree/v3.19.0",
               "Keeps experiments, models and the calls of an app in one place, on your own server if you like.", None),
    "swanlab": ("watch", "SwanLab", "0.10.7", "Apache-2.0", [], ANY, "SwanHubX/SwanLab/tree/v0.10.7",
                "Shows and compares training runs, in the cloud or on your own server.", None),
    "aim": ("watch", "Aim", "3.29.1", "Apache-2.0", [], ANY, "aimhubio/aim/tree/v3.29.1",
            "Records training runs and lets you search and compare them.", "The last version is from May 2025."),
    "label-studio": ("data", "Label Studio", "1.23.2", "Apache-2.0", [], ANY, "HumanSignal/label-studio/tree/1.23.2",
                     "Lets people label text, images, sound and video in the browser.", None),
    "argilla": ("data", "Argilla", "2.8.0", "Apache-2.0", [], ANY, "argilla-io/argilla/tree/v2.8.0",
                "Lets a team review and correct data for models together.", "Its makers have moved on. It gets fixes, but no new features."),
    "distilabel": ("data", "distilabel", "1.5.3", "Apache-2.0", [], "depends on where the model runs", "argilla-io/distilabel/tree/1.5.3",
                   "Has models write and judge training data.", "Its makers have moved on, and volunteers look after it. The last version is from January 2025."),
    # https://github.com/ggml-org/llama.cpp/blob/v1.2.0/docs/build.md
    "llama.cpp": ("serve", "llama.cpp", "1.2.0", "MIT", [], "a processor, Apple silicon, NVIDIA, AMD, Intel and others", "ggml-org/llama.cpp/tree/v1.2.0",
                  "Runs models on ordinary computers, also without a graphics card.", None),
    # https://github.com/ollama/ollama/blob/v0.40.25/docs/gpu.mdx
    "ollama": ("serve", "Ollama", "0.40.25", "MIT", [], "a processor, Apple silicon, NVIDIA, AMD", "ollama/ollama/tree/v0.40.25",
               "Downloads a model and runs it on your own computer, with one command.", None),
    "vllm": ("serve", "vLLM", "0.35.0", "Apache-2.0", [], "NVIDIA, AMD, Intel, processors, and others with plugins", "vllm-project/vllm/tree/v0.35.0",
             "Serves a model to many users at once.", None),
    "sglang": ("serve", "SGLang", "1.0.1", "Apache-2.0", [], "NVIDIA, AMD, Intel, Google TPU, Ascend, Apple silicon", "sgl-project/sglang/tree/v1.0.1",
               "Serves language and image models to many users at once.", None),
}
READ = ("lm-eval", "inspect", "promptfoo")
KEYS = ("kind", "name", "version", "license", "methods", "hardware", "link", "what", "note")


def entries(reads, listed):
    return {id: dict(zip(KEYS, (*row[:6], GITHUB + row[6], *row[7:]), strict=True), label=reads if id in READ else listed) for id, row in OTHERS.items()}
