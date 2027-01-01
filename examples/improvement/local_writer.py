"""Generate JSON with a local Qwen3 GGUF and the llama-completion CLI."""

import json
import os
import subprocess
from pathlib import Path


def generate(binary: Path, model: Path, prompt: str, *, tokens=1400) -> str:
    """Run one offline completion. Use trusted local files on macOS or Linux."""
    if type(tokens) is not int or not 0 < tokens < 8192:
        raise ValueError("Choose a token budget between 1 and 8191.")
    if not isinstance(prompt, str) or not prompt.strip() or "<|" in prompt:
        raise ValueError("Supply a nonempty prompt without chat control tokens.")
    message = (
        "<|im_start|>system\nReturn only valid JSON. No Markdown or explanation.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}\n/no_think<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    # Keep the prompt off the process command line and out of disk caches.
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ}
    try:
        if not binary.is_file() or not model.is_file():
            raise OSError
        result = subprocess.run(
            [
                binary.absolute(),
                "--model",
                model.absolute(),
                "--offline",
                "--seed",
                "123",
                "--temp",
                "0",
                "--ctx-size",
                "8192",
                "--n-predict",
                str(tokens),
                "--no-display-prompt",
                "--no-escape",
                "--no-conversation",
                "--no-warmup",
                "--color",
                "off",
                "--json-schema",
                "{}",
                "--file",
                "/dev/stdin",
            ],
            input=message.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=240,
            check=True,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Local generation timed out.") from None
    except (OSError, ValueError, subprocess.CalledProcessError):
        raise RuntimeError(
            "Local generation failed. Check the executable and GGUF."
        ) from None
    try:
        text = (
            result.stdout.decode("utf-8").strip().removesuffix("[end of text]").rstrip()
        )
        json.loads(text)
    except (ValueError, RecursionError):
        raise RuntimeError(
            "Local generation returned incomplete or invalid JSON."
        ) from None
    return text
