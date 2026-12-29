"""Client tool directory and explicit, read-only environment checks.

The training engine owns its installation records. Presence here only means that
a named command or package marker was found, never that a program is runnable.
"""

import os
import re
import shlex
from pathlib import Path

from . import agents, computers, platforms
from .engine import Problem
from .engine.api import call

# The id joins with tools() where the client already has an installation or file adapter.
# Only fixed command names from this registry can enter the remote script.
_CHECKS = {
    "trl": ("trl", "trl"),
    "mlx-lm": ("mlx_lm.lora", "mlx-lm"),
    "llamafactory": ("llamafactory-cli", "llamafactory"),
    "axolotl": ("axolotl", "axolotl"),
    "ms-swift": ("", "ms-swift"),
    "unsloth": ("", "unsloth"),
    "verl": ("", "verl"),
    "openrlhf": ("", "openrlhf"),
    "nemo-rl": ("", "nemo-rl"),
    "lm-eval": ("lm_eval lm-eval", "lm-eval"),
    "inspect": ("inspect", "inspect-ai"),
    "promptfoo": ("promptfoo", ""),
    "evalscope": ("evalscope", "evalscope"),
    "deepeval": ("deepeval", "deepeval"),
    "lighteval": ("lighteval", "lighteval"),
    "verifiers": ("", "verifiers"),
    "tensorboard": ("tensorboard", "tensorboard"),
    "mlflow": ("mlflow", "mlflow"),
    "trackio": ("trackio", "trackio"),
    "wandb": ("wandb", "wandb"),
    "swanlab": ("swanlab", "swanlab"),
    "aim": ("", "aim"),
    "label-studio": ("label-studio", "label-studio"),
    "argilla": ("", "argilla"),
    "distilabel": ("distilabel", "distilabel"),
    "ollama": ("ollama", ""),
    "llama.cpp": ("llama-server llama-cli", ""),
    "lm-studio": ("lms", ""),
    "vllm": ("vllm", "vllm"),
    "sglang": ("sglang", "sglang"),
}

# Tools with no engine installation record. The action names resolve to reviewed
# Loopomi workflows. A code action prepares a request, never a process launch.
_EXTRA = [
    ("aiperf", "NVIDIA AIPerf", "serve", "Compare serving throughput and latency from profile_export_aiperf.json.", "aiperf", "aiperf", "serving"),
    ("triton-server", "NVIDIA Triton Inference Server", "serve", "Inspect request, queue and execution metrics from the server exporter.", "tritonserver", "", "live prometheus"),
    ("prometheus", "Prometheus", "watch", "Analyze historical inference metrics from a range query or saved matrix.", "prometheus", "", "prometheus"),
    ("ray", "Ray Jobs", "watch", "Inspect Ray jobs and their logs on a saved computer or from exports.", "ray", "ray", "jobs"),
    ("slurm", "Slurm", "watch", "Review queue snapshots, job accounting and logs.", "sacct squeue", "", "jobs"),
    ("pyarrow", "Apache Arrow", "data", "Read selected TRL Parquet reward columns with PyArrow.", "", "pyarrow", "rollouts"),
    ("safetensors", "Safetensors", "train", "Check PEFT adapter shapes against the configuration using tensor headers.", "", "safetensors", "adapter"),
    ("optuna", "Optuna", "train", "Review trial outcomes and propose one untried parameter value.", "optuna", "optuna", "optuna"),
    ("pytest", "pytest / JUnit XML", "code", "Compare two test runs and identify regressions, omissions and fixes.", "pytest", "pytest", "tests"),
    ("perfetto", "Perfetto", "profile", "Rank named slices by inclusive duration with a local Trace Processor.", "trace_processor_shell trace_processor", "perfetto", "perfetto"),
    ("flight-recorder", "PyTorch Flight Recorder", "profile", "Check collective ordering and completion across two rank JSON exports.", "torchfrtrace", "torch", "flight"),
    ("zotero", "Zotero", "agent", "Select a reference in a local Zotero library for Research.", "zotero", "", "zotero"),
    ("mcp", "Model Context Protocol", "agent", "Share read-only project summaries with an MCP client over stdio.", "mcp", "mcp", "mcp"),
    ("deepspeed", "DeepSpeed", "train", "Read step, loss, timing and sample rate from a console log.", "deepspeed", "deepspeed", "watch trainingCode"),
    ("megatron", "Megatron-LM", "train", "Read iteration time, loss and reported per-GPU compute from a training log.", "", "megatron-core", "watch trainingCode"),
    ("transformers", "Transformers", "train", "Inspect trainer_state.json and compare validation against training.", "", "transformers", "watch trainingCode"),
    ("accelerate", "Accelerate", "train", "Review a distributed training launcher and its configuration in Code.", "accelerate", "accelerate", "trainingCode"),
    ("peft", "PEFT", "train", "Check adapter weights and review training scripts.", "", "peft", "adapter trainingCode"),
    ("torchrun", "torchrun", "train", "Review launch arguments and rank handling in Code.", "torchrun", "", "trainingCode"),
    ("pytorch", "PyTorch Profiler", "profile", "Inspect operators, kernels and communication in a Chrome trace JSON export.", "", "torch", "torch"),
    ("nsight-compute", "Nsight Compute", "profile", "Inspect CUDA launches, traffic and rooflines from a raw CSV or .ncu-rep capture.", "ncu", "", "nsight"),
    ("nsight-systems", "Nsight Systems", "profile", "Read per-kernel totals from a cuda_gpu_kern_sum CSV or .nsys-rep capture.", "nsys", "", "nsight"),
    ("nccl-tests", "NCCL Tests", "profile", "Compare in-place and out-of-place bandwidth and check for wrong results.", "all_reduce_perf all_gather_perf reduce_scatter_perf alltoall_perf", "", "nccl"),
    ("compute-sanitizer", "Compute Sanitizer", "profile", "Read error and race-check summaries from a saved CUDA diagnostic log.", "compute-sanitizer", "", "sanitizer"),
    ("nvidia-smi", "NVIDIA SMI", "profile", "Monitor device activity, memory, power and GPU topology.", "nvidia-smi", "", "live"),
    ("dcgm", "DCGM Exporter", "profile", "Connect to an exporter for occupancy, memory and interconnect readings.", "dcgm-exporter", "", "live"),
    ("cuda", "CUDA Toolkit", "code", "Review CUDA kernels and headers. Build and test separately on the GPU host.", "nvcc", "nvidia-cuda-nvcc-cu12 nvidia-cuda-nvcc-cu13", "inferenceCode nsight"),
    ("triton", "Triton", "code", "Review Python kernels, launch grids and boundary checks.", "", "triton pytorch-triton", "inferenceCode torch"),
    ("flash-attn", "FlashAttention", "code", "Review attention call sites and inspect kernel timings.", "", "flash-attn", "inferenceCode torch"),
    ("docker", "Docker", "code", "Run selected Python tests on a draft and its baseline with a pinned local image.", "docker", "", "code"),
    ("ssh", "SSH", "code", "Manage saved GPU computers and review remote connections.", "ssh", "", "computers"),
    ("llama-bench", "llama-bench", "serve", "Compare local llama.cpp prompt processing and generation speed across settings.", "llama-bench", "", "llama"),
    ("tgi", "Text Generation Inference", "serve", "Read TGI request, batch and queue metrics from a running server.", "text-generation-launcher", "", "live"),
    ("otel", "OpenTelemetry", "agent", "Receive or import agent spans and inspect individual steps.", "otelcol otelcol-contrib", "opentelemetry-sdk", "connect import"),
    *[(name, entry["name"], "agent", "Review agent setup and use it for approved requests.", entry["program"], "", "agents")
      for name, entry in agents.AGENTS.items()],
]
_CHECKS.update({key: (commands, packages) for key, _, _, _, commands, packages, _ in _EXTRA})
_COMMANDS = sorted({word for commands, _ in _CHECKS.values() for word in commands.split()})
_PACKAGES = {name for _, packages in _CHECKS.values() for name in packages.split()}
_MARKER = re.compile(r"([\w.-]+?)-(\d[\w.+!-]{0,62})\.dist-info", re.ASCII)


@call
def tool_support():
    """Client capabilities. Does not inspect paths, run commands or contact a host."""
    return dict(
        extra=[dict(id=key, name=name, kind=kind, what=what, actions=actions.split())
               for key, name, kind, what, _, _, actions in _EXTRA],
        checks={key: dict(commands=c.split(), packages=p.split()) for key, (c, p) in _CHECKS.items()},
    )


def _local(environment):
    commands, packages = set(), set()
    if environment is not None:
        if not isinstance(environment, str) or not environment.strip() or "\0" in environment or len(environment) > 4096:
            raise Problem("Choose a Python environment folder.")
        try:
            root = Path(environment).expanduser()
        except RuntimeError:
            raise Problem("Choose a local Python environment folder.") from None
        if not root.is_absolute() or not root.is_dir() or root == root.parent:
            raise Problem("Choose an existing Python environment folder by absolute path.")
        bins = [root / "Scripts" if platforms.WINDOWS else root / "bin"]
        roots = [root]
    else:
        bins = [Path(p) for p in os.get_exec_path() if os.path.isabs(p)]
        roots = [Path(p) for key in ("VIRTUAL_ENV", "CONDA_PREFIX") if (p := os.getenv(key)) and os.path.isabs(p)]
    partial = len(bins) > 128
    extensions = ("", ".exe", ".cmd", ".bat") if platforms.WINDOWS else ("",)
    for folder in bins[:128]:
        if not folder.is_dir():
            continue
        for word in _COMMANDS:
            if word in commands:
                continue
            for ext in extensions:
                path = folder / (word + ext)
                if path.is_file() and os.access(path, os.X_OK):
                    commands.add(word)
                    break

    # Read only directory names. Never import a package, execute a venv's Python,
    # or open its activation scripts, .pth files, package metadata or source.
    scanned = False
    for root in roots:
        sites = [] if (root / "Lib").is_symlink() else [root / "Lib/site-packages"]
        for lib in ("lib", "lib64"):
            base = root / lib
            if base.is_symlink():
                continue
            try:
                with os.scandir(base) as children:
                    for i, entry in enumerate(children):
                        if i >= 512:
                            partial = True
                            break
                        if re.fullmatch(r"python3\.\d{1,2}t?", entry.name) and entry.is_dir(follow_symlinks=False):
                            sites.append(Path(entry.path) / "site-packages")
            except FileNotFoundError:
                continue
            except OSError:
                partial = True
        for site in sites[:12]:
            if site.is_symlink():
                continue
            try:
                with os.scandir(site) as entries:
                    scanned = True
                    for i, entry in enumerate(entries):
                        if i >= 8192:
                            partial = True
                            break
                        if (m := _MARKER.fullmatch(entry.name)) and entry.is_dir(follow_symlinks=False):
                            package = re.sub("[-_.]+", "-", m[1].lower())
                            if package in _PACKAGES:
                                packages.add(package)
            except FileNotFoundError:
                continue
            except OSError:
                partial = True
        partial |= len(sites) > 12
    if environment is not None and not scanned:
        raise Problem("Choose a virtual environment or Conda folder containing site-packages.")
    return commands, packages, scanned, partial


def _remote(computer, host):
    platforms.require_training()
    if not isinstance(computer, str) or not isinstance(host, str) or not computers.HOST.fullmatch(host):
        raise Problem("Choose a saved SSH computer.")
    if computers.known(computer)["host"] != host:
        raise Problem("The SSH destination changed. Check the computer again.")
    script = "for cmd in " + shlex.join(_COMMANDS) + """; do
  p=$(command -v "$cmd" 2>/dev/null) || continue
  case "$p" in /*) [ -f "$p" ] && [ -x "$p" ] && printf '%s\\n' "$cmd" ;; esac
done
echo bluefold-check-complete
"""
    raw = computers.ssh(host, "sh -s", script.encode(), seconds=20)
    if len(raw) > 16384 or not raw.endswith(b"bluefold-check-complete\n"):
        raise Problem("The SSH command inventory was incomplete.")
    return set(_COMMANDS).intersection(raw.decode(errors="ignore").splitlines()), set(), False, False


@call
def tool_inventory(computer=None, host=None, environment=None, approved=False):
    """Check allowlisted commands or package markers, separately from managed installs."""
    if approved is not True:
        raise Problem("Review and approve the environment check first.", "needs_permission")
    if computer is None and host is None:
        commands, packages, scanned, partial = _local(environment)
    else:
        if environment is not None:
            raise Problem("Choose a local environment or a saved SSH computer.")
        commands, packages, scanned, partial = _remote(computer, host)
    return dict(commands=sorted(commands), packages=sorted(packages), scannedPackages=scanned, partial=partial)
