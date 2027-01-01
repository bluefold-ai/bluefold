"""One bounded data intervention, matched control and single blind decision."""

import argparse
import math
from pathlib import Path
from time import perf_counter

from yoomi import active_data, benchmark
from yoomi import workflow_validation as validation

from . import active56 as active
from . import cli_training49, fresh56, pool56, study55, workflow_panel52
from .cli_discovery import _catalog, _read, _save
from .cli_student48 import checksum

ARTIFACTS = (
    "acquisition.json",
    "contrasts.json",
    "references.json",
    "training.npz",
    "measurements.npz",
    "predictions.json",
    "development.json",
    "runtime.json",
)


def _history():
    return (
        workflow_panel52.history_metadata()
        + workflow_panel52.public_metadata()
        + pool56.pool()
    )


def _inputs(root, folder):
    return active.previous(root) + cli_training49.inputs(
        active.train_rows([]) + pool56.pool() + _read(folder / "contrasts.json")
    )


def _manifest(folder):
    history, panel = _history(), fresh56.public_metadata()
    return dict(
        source=study55._sources(),
        artifacts={n: checksum(folder / n) for n in ARTIFACTS},
        history=validation.digest(history),
        panel=validation.digest(panel),
        audit=validation.audit(history, panel),
        decision=dict(
            deployed="P28",
            reference="P55",
            ratio=active.RATIO,
            gain="Strictly more complete groups than every reference and the control.",
            retention="No lost passes. No deployment. Stop unless independently improved.",
        ),
    )


def _development(root, folder):
    result = active.run(root, folder, pool56, replay=True)
    if result != _read(folder / "development.json"):
        raise ValueError("Development selection changed.")
    return result


def freeze(root, folder):
    result = _development(root, folder)
    manifest = _manifest(folder)
    if not manifest["audit"]["eligible"]:
        raise ValueError("Duplicate workflow, source or family.")
    path = folder / "freeze.json"
    study55._record(path, manifest)
    return dict(
        digest=checksum(path),
        status=result["search"]["status"],
        action="submit_once" if result["search"]["winner"] else "stop",
    )


def prepare(root, folder, paths):
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    sources = study55._sources()
    result = active.run(root, folder, pool56, paths=paths)
    if sources != study55._sources():
        raise ValueError("Source changed during the experiment.")
    _save(folder / "development.json", result)
    _save(
        folder / "runtime.json",
        dict(
            seconds=perf_counter() - start,
            versions=study55._runtime(),
            server=checksum(paths["server"]),
        ),
    )
    return freeze(root, folder)


def preflight(root, folder, digest):
    path = folder / "freeze.json"
    if checksum(path) != digest or _read(path) != _manifest(folder):
        raise ValueError("Study source, records, panel or freeze changed.")
    return _development(root, folder)["search"]


def _ready(root, folder, digest, paths):
    search = preflight(root, folder, digest)
    if not search["winner"]:
        return search
    runtime = _read(folder / "runtime.json")
    if (
        runtime["versions"] != study55._runtime()
        or checksum(paths["server"]) != runtime["server"]
        or checksum(paths["model"]) != cli_training49.TEACHERS["large"]
    ):
        raise ValueError("Use the frozen models and inference environment.")
    policy = search["winner"]["policy"]
    # Exercise classifier loading and replay on old, public cases first.
    items = cli_training49.pairs.requests()[:10]
    sample = active.predict(root, folder, items, policy, paths=paths)
    active.predict(root, folder, items, policy, recorded=sample)
    return search


def _replay(root, folder, digest, blind, search):
    if not search["winner"]:
        raise ValueError("No development treatment.")
    items = fresh56.requests()
    if (
        blind["freeze"] != digest
        or blind["panel"] != validation.digest(fresh56.public_metadata())
        or blind["requests"] != validation.digest(items)
        or blind["separation"]
        != benchmark.separation(dict(history=_inputs(root, folder), acceptance=items))
        or blind["separation"]["nearPairs"]
    ):
        raise ValueError("Invalid panel binding or near duplicate.")
    return active.predict(
        root, folder, items, search["winner"]["policy"], recorded=blind["document"]
    )


def _validate(row, meta, gold, label):
    if (
        row["prediction"] != label
        or row["expected"] != gold["expected"]
        or type(row["passed"]) is not bool
        or row["group"] != meta["family"]
        or any(row[k] != meta[k] for k in ("family", "workflow", "source"))
        or type(row["expectedExit"]) is not int
        or row["expectedExit"] != gold["expectedExit"]
    ):
        raise ValueError("Mismatch between evidence, provenance and submitted action.")
    if label != row["expected"]:
        if row["passed"] or row["stage"] != "routing" or row["exitCode"] is not None:
            raise ValueError("A wrong command cannot execute.")
    elif (
        type(row["exitCode"]) is not int
        or row["stage"] != ("passed" if row["passed"] else "verification")
        or row["passed"]
        and row["exitCode"] != gold["expectedExit"]
    ):
        raise ValueError("Invalid execution evidence.")


def grade(doc, evidence, panel):
    groups = {r["id"]: r["family"] for r in panel}
    arms = doc["arms"]
    menu = _catalog()
    if (
        not {*active.ARMS, "P56"} <= arms.keys()
        or evidence.keys() != arms.keys() | {"reference"}
        or any(
            set(records) != groups.keys()
            for records in [*arms.values(), *evidence.values()]
        )
    ):
        raise ValueError("Require complete submissions and evidence.")
    for meta in panel:
        k = meta["id"]
        gold = evidence["reference"][k]
        if gold["passed"] is not True or gold["expected"] not in menu:
            raise ValueError("Every reference fixture must pass.")
        _validate(gold, meta, gold, gold["expected"])
        for n, records in arms.items():
            if records[k]["label"] not in menu:
                raise ValueError("Unregistered action.")
            _validate(evidence[n][k], meta, gold, records[k]["label"])
    outcomes = {n: {k: r["passed"] for k, r in evidence[n].items()} for n in arms}
    costs = {
        n: math.fsum(r["ms"] for r in records.values()) for n, records in arms.items()
    }
    result = active_data.decide(
        groups, outcomes, costs, deployed="P28", selected="P56", ratio=active.RATIO
    )
    for n, score in result["scores"].items():
        score["refusals"] = sum(
            r["passed"] and r["expectedExit"] != 0 for r in evidence[n].values()
        )
        score["changed"] = sum(
            r["label"] != arms["P55"][k]["label"] for k, r in arms[n].items()
        )
    result["reviewCalls"] = {n: len(c) for n, c in doc["calls"].items()}
    return result


def _execute(doc):
    records = {
        n: fresh56.evaluate({k: r["label"] for k, r in arm.items()})
        for n, arm in doc["arms"].items()
    }
    records["reference"] = fresh56.evaluate(
        {k: r["expected"] for k, r in records["P28"].items()}
    )
    return records


def finish(root, folder, digest):
    search = preflight(root, folder, digest)
    blind = validation.resume(study55.LEDGER, folder, digest)
    doc = _replay(root, folder, digest, blind, search)
    evidence = _execute(doc)
    result = grade(doc, evidence, fresh56.public_metadata())
    for name, record in [("evidence", evidence), ("acceptance", result)]:
        study55._record(folder / (name + ".json"), record)
    study55._record(folder / "receipt.json", study55._receipt(folder))
    return result


def check(root, folder, digest, paths):
    validation.submit(
        verify=lambda: _ready(root, folder, digest, paths),
        history=_history(),
        panel=fresh56.public_metadata(),
        previous_inputs=_inputs(root, folder),
        requests=fresh56.requests,
        predict=lambda rows, policy: active.predict(
            root, folder, rows, policy, paths=paths
        ),
        ledger=study55.LEDGER,
        folder=folder,
        freeze=digest,
    )
    return finish(root, folder, digest)


def verify(root, folder, digest, receipt, execute=False):
    search = preflight(root, folder, digest)
    if checksum(folder / "receipt.json") != receipt or study55._receipt(
        folder
    ) != _read(folder / "receipt.json"):
        raise ValueError("Changed acceptance receipt.")
    doc = _replay(root, folder, digest, _read(folder / "blind.json"), search)
    evidence = _read(folder / "evidence.json")
    result = grade(doc, evidence, fresh56.public_metadata())
    if result != _read(folder / "acceptance.json"):
        raise ValueError("Result changed on replay.")
    if execute:
        acquired = _read(folder / "acquisition.json")
        if (
            pool56.verify(acquired["attempted"]) != acquired["receipts"]
            or _execute(doc) != evidence
        ):
            raise ValueError("CLI outcomes changed.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dist"))
    parser.add_argument("--folder", type=Path, default=Path("dist/p56"))
    modes = parser.add_subparsers(dest="mode", required=True)
    submit = modes.add_parser("check")
    replay = modes.add_parser("verify")
    for cmd in (modes.add_parser("prepare"), submit):
        for key in ("encoder", "reranker", "server", "model"):
            cmd.add_argument("--" + key, type=Path, required=True)
    for cmd in (submit, replay, modes.add_parser("resume")):
        cmd.add_argument("--digest", required=True)
    replay.add_argument("--receipt", required=True)
    replay.add_argument("--execute", action="store_true")
    args = vars(parser.parse_args())
    root, folder, mode = args.pop("root"), args.pop("folder"), args.pop("mode")
    if mode == "prepare":
        print(prepare(root, folder, args))
        return
    if mode == "check":
        result = check(root, folder, args.pop("digest"), args)
    elif mode == "resume":
        result = finish(root, folder, args["digest"])
    else:
        result = verify(root, folder, **args)
    print(result["decision"], result["action"], result["scores"])
    print("Receipt SHA-256", checksum(folder / "receipt.json"))


if __name__ == "__main__":
    main()
