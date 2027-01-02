"""Optimize on public records, freeze, submit once, and audit the CLI comparison."""

import argparse
import math
import platform
from importlib import metadata
from pathlib import Path
from time import perf_counter

from yoomi import benchmark, optimization
from yoomi import workflow_validation as validation

from . import assistant55 as assistant
from . import (
    cli_acceptance50,
    cli_benchmark,
    cli_training49,
    semantic_encoder,
    transfer55,
)
from . import workflow_panel52 as panel
from .cli_discovery import _catalog, _read, _save
from .cli_student48 import checksum

REPO = Path(__file__).resolve().parents[2]
LEDGER = Path.home() / ".cache/yoomi/cli-workflows.sqlite3"
ARMS = ("P28", "P45", "P55")
RATIO = 1.10


def _sources():
    here = Path(__file__).resolve().parent
    files = [
        REPO / "pyproject.toml",
        here.parent / "inference/docs-assistant/commands.txt",
        *(REPO / "yoomi").rglob("*.py"),
        *(REPO / "bluefold").rglob("*.py"),
        *here.rglob("*.py"),
        *here.rglob("*.json"),
        here / "serving/plan.md",
    ]
    return {str(p.relative_to(REPO)): checksum(p) for p in sorted(files)}


def _runtime():
    env = dict(python=platform.python_version(), platform=platform.platform())
    for dist in (
        "mlx",
        "mlx-lm",
        "tokenizers",
        "numpy",
        "pydantic",
        "pyyaml",
        "jinja2",
    ):
        try:
            env[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            env[dist] = None
    return env


def _inputs(root):
    train, dev = cli_training49.data(root / "p50")
    return cli_training49.inputs(train + dev + cli_acceptance50.requests())


def _manifest(folder):
    parts = [
        folder / "development.json",
        folder / "contracts.json",
        folder / "transfer.json",
        *folder.glob("teacher-*.json"),
        *folder.glob("research-*.json"),
        *folder.glob("retired.json"),
        *(folder / "alignment").glob("*"),
    ]
    return dict(
        source=_sources(),
        artifacts={str(p.relative_to(folder)): checksum(p) for p in sorted(parts)},
        panel=validation.digest(panel.public_metadata()),
        history=validation.digest(panel.history_metadata()),
        audit=validation.audit(panel.history_metadata(), panel.public_metadata()),
        ratio=RATIO,
        baseline="P28",
        references=["P28", "P45"],
        objective="quality",
    )


def prepare(root, folder, paths=None):
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    source = _sources()
    result = assistant.optimize(root, folder, paths=paths)
    _save(folder / "development.json", result)
    _save(folder / "transfer.json", transfer55.run())
    manifest = _manifest(folder)
    if source != manifest["source"] or not manifest["audit"]["eligible"]:
        raise ValueError("Source changes or overlapping workflows.")
    manifest.update(
        runtime=_runtime(),
        developmentSeconds=perf_counter() - start,
        server=checksum(paths["server"]) if paths and paths.get("server") else None,
    )
    _save(folder / "freeze.json", manifest)
    return checksum(folder / "freeze.json")


def preflight(root, folder, digest, *, live=False):
    if checksum(folder / "freeze.json") != digest:
        raise ValueError("Pin the original P55 freeze.")
    saved = _read(folder / "freeze.json")
    if live and _runtime() != saved["runtime"]:
        raise ValueError("Use the same inference environment as the frozen study.")
    if _manifest(folder) != {
        k: v
        for k, v in saved.items()
        if k not in ("runtime", "developmentSeconds", "server")
    }:
        raise ValueError("Changed code, controls, training or panel.")
    result = assistant.optimize(root, folder, replay=True)
    if result != _read(folder / "development.json") or transfer55.run() != _read(
        folder / "transfer.json"
    ):
        raise ValueError("Selection or transfer replay changed.")
    return result["search"]


def _replay(root, folder, digest, blind, search):
    rows = panel.requests()
    if (
        blind["freeze"] != digest
        or blind["requests"] != validation.digest(rows)
        or blind["panel"] != validation.digest(panel.public_metadata())
        or blind["separation"]
        != benchmark.separation(dict(history=_inputs(root), acceptance=rows))
        or blind["separation"]["nearPairs"]
    ):
        raise ValueError("Changed independent requests or repeated text.")
    return assistant.predict(
        rows, search["winner"]["policy"], root, folder, recorded=blind["document"]
    )


def _choices(doc):
    return {
        name: {k: r["label"] for k, r in arm.items()}
        for name, arm in doc["arms"].items()
    }


def grade(doc, evidence, metadata):
    """Score what ran and check the reference actions independently."""
    choices = _choices(doc)
    ids = {r["id"] for r in metadata}
    groups = {r["id"]: r["family"] for r in metadata}
    if (
        set(choices) != set(ARMS)
        or set(evidence) != {*ARMS, "reference"}
        or any(set(arm) != ids for arm in (*choices.values(), *evidence.values()))
    ):
        raise ValueError("Missing workflow submissions or evidence.")
    menu = _catalog()
    for meta in metadata:
        key = meta["id"]
        gold = evidence["reference"][key]
        if (
            gold["passed"] is not True
            or gold["expected"] not in menu
            or type(gold["expectedExit"]) is not int
        ):
            raise ValueError("The allowed CLI action must pass independently.")
        for name, arm in evidence.items():
            row = arm[key]
            label = choices[name][key] if name in choices else gold["expected"]
            if (
                label not in menu
                or label != row["prediction"]
                or row["group"] != meta["family"]
                or any(row[k] != meta[k] for k in ("family", "workflow", "source"))
                or row["expected"] != gold["expected"]
                or type(row["passed"]) is not bool
                or type(row["expectedExit"]) is not int
                or row["expectedExit"] != gold["expectedExit"]
            ):
                raise ValueError("Action or provenance changed.")
            if label != gold["expected"]:
                if (
                    row["passed"]
                    or row["stage"] != "routing"
                    or row["exitCode"] is not None
                ):
                    raise ValueError("A routing failure cannot execute or pass.")
            elif (
                type(row["exitCode"]) is not int
                or row["stage"] != ("passed" if row["passed"] else "verification")
                or row["passed"]
                and row["exitCode"] != gold["expectedExit"]
            ):
                raise ValueError("Invalid execution evidence.")
    outcomes = {n: {k: r["passed"] for k, r in evidence[n].items()} for n in ARMS}
    costs = {n: math.fsum(r["ms"] for r in doc["arms"][n].values()) for n in ARMS}
    result = optimization.assess(
        groups, outcomes, costs, baseline="P28", selected="P55", ratio=RATIO
    )
    result["reviewCalls"] = doc["calls"]
    for name in ARMS:
        rows = evidence[name].values()
        result["scores"][name].update(
            expectedRefusals=sum(r["passed"] and r["expectedExit"] != 0 for r in rows),
            executed=sum(r["exitCode"] is not None for r in rows),
        )
    return result


def _receipt(folder):
    return {
        n: checksum(folder / n)
        for n in ("freeze.json", "blind.json", "evidence.json", "acceptance.json")
    }


def verify(root, folder, digest, *, receipt=None, execute=False):
    search = preflight(root, folder, digest)
    if (receipt is not None and checksum(folder / "receipt.json") != receipt) or _read(
        folder / "receipt.json"
    ) != _receipt(folder):
        raise ValueError("Changed submission or outcomes.")
    doc = _replay(root, folder, digest, _read(folder / "blind.json"), search)
    evidence = _read(folder / "evidence.json")
    result = grade(doc, evidence, panel.public_metadata())
    if result != _read(folder / "acceptance.json"):
        raise ValueError("Independent result changed on replay.")
    if execute:
        for records in evidence.values():
            if (
                panel.evaluate({k: r["prediction"] for k, r in records.items()})
                != records
            ):
                raise ValueError("CLI workflow execution changed.")
    return result


def _record(path, value):
    if path.exists():
        if _read(path) != value:
            raise ValueError("Changed grading record.")
    else:
        _save(path, value)


def finish(root, folder, digest):
    search = preflight(root, folder, digest, live=True)
    blind = validation.resume(LEDGER, folder, digest)
    doc = _replay(root, folder, digest, blind, search)
    evidence = {n: panel.evaluate(labels) for n, labels in _choices(doc).items()}
    evidence["reference"] = panel.evaluate(
        {k: r["expected"] for k, r in evidence["P28"].items()}
    )
    result = grade(doc, evidence, panel.public_metadata())
    _record(folder / "evidence.json", evidence)
    _record(folder / "acceptance.json", result)
    _record(folder / "receipt.json", _receipt(folder))
    return verify(root, folder, digest)


def _ready(root, folder, digest, paths):
    search = preflight(root, folder, digest, live=True)
    if not search["winner"]:
        return search
    # Check model dependencies before burning a single-use panel.
    if checksum(paths["server"]) != _read(folder / "freeze.json")["server"]:
        raise ValueError("Freeze the same local server during prepare and check.")
    cli_benchmark._check(paths["model"], cli_training49.TEACHERS["large"])
    protocol = _read(cli_benchmark._DATA / "protocol.json")
    for name, sha in protocol["reranker"].items():
        cli_benchmark._check(paths["reranker"] / name, sha)
    for name, sha in protocol["files"].items():
        cli_benchmark._check((root if "/" in name else cli_benchmark._DATA) / name, sha)
    for name, sha in [
        ("model.safetensors", semantic_encoder._BASE),
        ("tokenizer.json", semantic_encoder._TOKENIZER),
    ]:
        cli_benchmark._check(paths["encoder"] / name, sha)
    model = search["winner"]["policy"]["model"] or ""
    if model in {"guarded", "fallback"} or model.startswith(("plain-", "docs-")):
        for name, sha in cli_training49.student.FILES.items():
            cli_benchmark._check(paths["student"] / name, sha)
    if model.startswith("teacher-small-"):
        cli_benchmark._check(paths["small"], cli_training49.TEACHERS["small"])
    # Exercise the same live models and replay on already public data. This
    # runs the P31 checkpoint and environment checks before reservation.
    policy = search["winner"]["policy"]
    warmup = cli_training49.pairs.requests()[:10]
    doc = assistant.predict(warmup, policy, root, folder, paths=paths)
    assistant.predict(warmup, policy, root, folder, recorded=doc)
    return search


def check(root, folder, digest, paths):
    validation.submit(
        verify=lambda: _ready(root, folder, digest, paths),
        history=panel.history_metadata(),
        panel=panel.public_metadata(),
        previous_inputs=_inputs(root),
        requests=panel.requests,
        predict=lambda rows, policy: assistant.predict(
            rows, policy, root, folder, paths=paths
        ),
        ledger=LEDGER,
        folder=folder,
        freeze=digest,
    )
    return finish(root, folder, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dist"))
    parser.add_argument("--folder", type=Path, default=Path("dist/p55"))
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("prepare")
    submit = commands.add_parser("check")
    replay = commands.add_parser("verify")
    for cmd in (train, submit):
        for key in ("model", "small", "server", "encoder", "reranker", "student"):
            cmd.add_argument("--" + key, type=Path, required=key == "server")
    for cmd in (submit, replay, commands.add_parser("resume")):
        cmd.add_argument("--digest", required=True)
    replay.add_argument("--receipt", required=True)
    replay.add_argument("--execute", action="store_true")
    args = vars(parser.parse_args())
    cmd = args.pop("command")
    root, folder = args.pop("root"), args.pop("folder")
    if cmd == "prepare":
        print("Freeze SHA-256", prepare(root, folder, paths=args))
        return
    digest = args.pop("digest")
    if cmd == "verify":
        result = verify(root, folder, digest, **args)
    elif cmd == "resume":
        result = finish(root, folder, digest)
    else:
        if not all(
            args[n] and args[n].exists()
            for n in ("model", "server", "encoder", "reranker")
        ):
            parser.error(
                "Provide the frozen reference model, server, encoder and reranker."
            )
        result = check(root, folder, digest, args)
    print(result["decision"], result["scores"])
    print("Receipt SHA-256", checksum(folder / "receipt.json"))


if __name__ == "__main__":
    main()
