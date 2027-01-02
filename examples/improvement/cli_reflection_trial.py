"""Two paired GEPA searches over the same CLI router. No workflow feedback here."""

import argparse
import hashlib
import random
from pathlib import Path

from yoomi import reflection

from . import cli_benchmark_reader as reader
from . import cli_reflector as lm
from . import cli_review_trial as review
from .cli_discovery import _read, _save

SEEDS = (4200, 4201, 4202)
ROUNDS = 4
BATCH = 8
SECONDS = 300


def split():
    rows = reader._cases()
    groups = sorted({r["group"] for r in rows})
    random.Random(41).shuffle(groups)
    held = set(groups[:19])
    return tuple(
        [r for r in rows if (r["group"] in held) == valid] for valid in (False, True)
    )


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan():
    reflection._upstream()
    from gepa.strategies.instruction_proposal import InstructionProposalSignature

    train, validation = split()
    sources = [
        Path(f) for f in (reflection.__file__, lm.__file__, review.__file__, __file__)
    ]
    sources += [
        Path(__file__).parent / f
        for f in (
            "cli_discovery.py",
            "cli_benchmark_reader.py",
            "cli_tasks.py",
            "cli_workflows.py",
            "cli_replication.py",
            "cli-benchmark/development.json",
            "cli-task-check.json",
            "cli-benchmark/workflows.json",
        )
    ]
    return dict(
        sources={p.name: _digest(p) for p in sources},
        menu=lm.Local(replay=[]).menu,
        training=[r["id"] for r in train],
        validation=[r["id"] for r in validation],
        initial=lm.INITIAL,
        gepa=reflection._VERSION,
        model=review.MODEL,
        context=lm.CONTEXT,
        outputCap=lm.MAX_OUTPUT,
        rounds=ROUNDS,
        batch=BATCH,
        routeCap=len(validation) + ROUNDS * (2 * BATCH + len(validation)),
        seconds=SECONDS,
        seeds=list(SEEDS),
        templates=dict(
            gepa=InstructionProposalSignature.default_prompt_template,
            yoomi=lm.DIAGNOSTIC,
        ),
        selection="Full validation accuracy among strict training batch improvements, earliest tie.",
        primary="Frozen winners' mean completed CLI workflows on new wording vs initial and paired GEPA.",
        secondary="Original and both wordings. Keep all 34 tasks paired. No deployment.",
    )


def _order():
    for i, seed in enumerate(SEEDS):
        for arm in ("gepa", "yoomi") if i % 2 == 0 else ("yoomi", "gepa"):
            yield arm, seed


def run(model, arm, seed, settings):
    result = reflection.optimize(
        settings["initial"],
        *split(),
        evaluate=model.predict,
        reflect=model.reflect,
        template=settings["templates"][arm],
        seed=seed,
        batch_size=BATCH,
        rounds=ROUNDS,
        seconds=SECONDS,
    )
    cost = model.cost()
    if cost["reflect"]["calls"] != ROUNDS or cost["route"]["calls"] != result["calls"]:
        raise ValueError("Inconsistent model usage.")
    return dict(result=result, cost=cost, records=model.calls)


def _freeze(folder, settings, *, replay):
    if _read(folder / "plan.json") != settings:
        raise ValueError("Experiment sources, plan or model changed.")
    winners, hashes, batches = {"initial": lm.INITIAL}, {}, {}
    for arm, seed in _order():
        key = f"{arm}-{seed}"
        path = folder / f"{key}.json"
        hashes[key] = _digest(path)
        saved = _read(path)
        result = saved["result"]
        if replay:
            checked = run(lm.Local(replay=saved["records"]), arm, seed, settings)
            if not 0 < result["seconds"] <= SECONDS:
                raise ValueError("Invalid trial time.")
            checked["result"]["seconds"] = result["seconds"]
            if saved != checked:
                raise ValueError("GEPA replay diverged from the recorded trial.")
        ids = [b["idsSHA256"] for b in result["batches"] if b["split"] == "training"]
        if len(ids) != 2 * ROUNDS or ids != batches.setdefault(seed, ids):
            raise ValueError("Training batches must be paired.")
        winners[key] = result["best"]
    return dict(plan=_digest(folder / "plan.json"), hashes=hashes, winners=winners)


def verify(folder, digest):
    path = folder / "frozen.json"
    if _digest(path) != digest or _read(path) != _freeze(folder, plan(), replay=True):
        raise ValueError("Use the original freeze digest and intact trial files.")
    return _read(path)["winners"]


def search(folder, server, model):
    settings = plan()
    folder.mkdir(parents=True, exist_ok=False)
    _save(folder / "plan.json", settings)
    with review.local_server(server, model, lm.CONTEXT) as endpoint:
        for arm, seed in _order():
            # Same ungraded warmup even when previous searches ended on different prompts.
            lm.Local(endpoint).predict(lm.INITIAL, ["Choose one letter."])
            trial = run(lm.Local(endpoint), arm, seed, settings)
            _save(folder / f"{arm}-{seed}.json", trial)
            print(arm, seed, trial["result"]["scores"], trial["cost"], flush=True)
    path = folder / "frozen.json"
    _save(path, _freeze(folder, settings, replay=True))
    print("Freeze SHA-256", _digest(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "server", "model"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    search(args.folder, args.server, args.model)


if __name__ == "__main__":
    main()
