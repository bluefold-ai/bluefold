"""What Loopomi does with each tool, next to what the training engine says about it: a word for the list, how to use both together, and what we have tried ourselves.

Names, versions, licences and purposes were read on each project's own pages on 2026-12-24. `tested` is only set where the real tool, in this version, was on the other side.
"""

from .engine.api import tools as engine

TESTS, RESULTS, LOGS, SHOWS, FILES, SERVES, LISTED = "Tests your runs", "Reads its results", "Reads its logs", "Shows your runs", "Reads its files", "Serves your runs", "Listed only"
HOW = {
    "Runs, tested": "New run trains with it, on this computer or on one of your own.",
    "Exports a job": "New run writes the job, and you start it on a computer of your own.",
    TESTS: "The page of a finished run has the command. Compare then reads the results, question by question.",
    RESULTS: "Compare reads its files, question by question.",
    LOGS: "Open its log folder under Watch, also while it trains. A run you keep stands next to your own.",
    SHOWS: "The page of a run writes a TensorBoard file and has the command that opens it there.",
    FILES: "New run makes training, practice and test files out of its export.",
    SERVES: "The page of a finished run makes one whole model of it and has the command.",
    LISTED: "Worth knowing. Loopomi does nothing with it yet.",
}
PLANS, UPLOADS, SAME = "A model in it can also plan your runs, see Agents.", "It uploads the numbers to your account there.", "on a Mac, same count of right answers as Loopomi"
WATCHED, NEWER = "Watch also reads the logs of runs you start yourself.", "NVIDIA cards from before the RTX 30 and A10 need TRL."
ON_A_MAC = "SFT and DPO with LoRA. SmolLM2 135M and a Qwen3 model of 0.6B on the graphics chip of an M4 Pro with macOS 15.5. Not on an NVIDIA card yet"

# id: (label or None to keep the engine's, what is special about this one, what we tried)
CONNECTS = {
    "trl": (None, "An NVIDIA card from before the RTX 30 and A10, such as the T4, trains in float16 and needs more memory for the same model.",
            "1.20.0, SFT and DPO with LoRA. SmolLM2 135M and a Qwen3 model of 0.6B on the graphics chip of an M4 Pro with macOS 15.5. SmolLM2 135M also on the processor, and under Linux as jobs started by hand: SFT and DPO on an NVIDIA A10, SFT on a T4. Nothing larger than 0.6B has been tried"),
    "axolotl": (None, None, "0.22.0, SFT with LoRA. SmolLM2 135M on an NVIDIA A10 under Linux, as a job started by hand"),
    "llamafactory": (None, f"{NEWER} {WATCHED}", f"0.9.5, {ON_A_MAC}"),
    "ms-swift": (None, f"{NEWER} {WATCHED}", f"4.6.2, {ON_A_MAC}"),
    "unsloth": (None, f"{NEWER} {WATCHED}", "2026.12.15, only the steps of a job with SmolLM2 135M, on the processor of a Mac. Not on an NVIDIA card yet, which its jobs are made for"),
    "verl": (LOGS, None, None),
    "openrlhf": (LOGS, None, None),
    "nemo-rl": (LOGS, None, None),
    "grad": (LOGS, None, None),
    "lm-eval": (TESTS, None, f"0.4.13 {SAME}"),
    "inspect": (TESTS, None, f"0.3.298 {SAME}"),
    "promptfoo": (TESTS, None, f"0.126.0 {SAME}"),
    "evalscope": (TESTS, None, f"1.16.0 {SAME}"),
    "deepeval": (RESULTS, None, "files written by 4.3.7"),
    "nemo-gym": (RESULTS, None, None),
    "tensorboard": (LOGS, "It also opens the file that the page of a run writes.", "files written for 2.20.0, and our file opened in it"),
    "mlflow": (LOGS, None, "a database and a folder written by 3.19.0"),
    "trackio": (LOGS, "It also takes over the file that the page of a run writes.", "a project written by 0.47.1, and our file taken over by it"),
    "wandb": (SHOWS, f"{UPLOADS} Watch reads tables downloaded from it.", None),
    "swanlab": (SHOWS, UPLOADS, None),
    "aim": (SHOWS, None, None),
    "label-studio": (FILES, None, None),
    "argilla": (FILES, None, "records written by 2.8.0"),
    "distilabel": (FILES, None, None),
    "ollama": (SERVES, PLANS, "0.40.26 on a Mac, with runs made by MLX-LM and by TRL, and as a planner with qwen3:1.7b"),
    "llama.cpp": (SERVES, PLANS, "1.2.0 on a Mac, with runs made by MLX-LM and by TRL, and as a planner with Qwen3 1.7B"),
    "lm-studio": (SERVES, PLANS, None),
    "vllm": (SERVES, None, None),
    "sglang": (SERVES, None, None),
}
CHANGED = {
    "axolotl": dict(hardware="made for NVIDIA and AMD cards, only partly usable on a Mac"),
    "ollama": dict(version="0.40.26", link="https://github.com/ollama/ollama/tree/v0.40.26"),
    "lighteval": dict(note="Version 0.13.0 did not start for us with the current versions of two libraries it uses."),
}
MORE = [
    dict(id="tensorboard", kind="watch", name="TensorBoard", version="2.20.0", license="Apache-2.0", hardware="any computer", link="https://github.com/tensorflow/tensorboard/tree/2.20.0",
         what="Shows the logs that almost every training tool can write.", note=None),
    dict(id="wandb", kind="watch", name="Weights & Biases", version="0.27.0", license="MIT, and its service costs money above a free plan", hardware="any computer", link="https://github.com/wandb/wandb/tree/v0.27.0",
         what="Shows and compares training runs on its maker's servers, or on one of your own.", note=None),
    dict(id="lm-studio", kind="serve", name="LM Studio", version=None, license="closed source, free of charge", hardware="a processor, Apple silicon, NVIDIA, AMD", link="https://lmstudio.ai",
         what="An app that downloads models and runs them on your own computer.", note=None),
]  # fmt: skip
ORDER = ["trl", "mlx-lm", "llamafactory", "ms-swift", "axolotl", "unsloth", "verl", "openrlhf", "nemo-rl", "grad", "verifiers", "lm-eval", "inspect", "promptfoo", "evalscope", "deepeval", "nemo-gym", "lighteval",
         "tensorboard", "mlflow", "trackio", "wandb", "aim", "swanlab", "label-studio", "argilla", "distilabel", "ollama", "llama.cpp", "lm-studio", "vllm", "sglang"]  # fmt: skip


def listing():
    """The engine's list of tools with today's `label`, `how` this kind of connection is used, and `connect`, what is special about one of them."""
    found = [{**t, **CHANGED.get(t["id"], {})} for t in engine()]
    empty = dict.fromkeys(found[0]) | dict(methods=[], installed=False, installable=False, versions=[], runs={})
    found += [empty | t for t in MORE]
    for t in found:
        label, connect, tested = CONNECTS.get(t["id"], (None, None, None))
        t.update(label=label or t["label"], connect=connect, tested=tested or t["tested"])
        t["how"] = HOW[t["label"]]
    return sorted(found, key=lambda t: ORDER.index(t["id"]) if t["id"] in ORDER else len(ORDER))
