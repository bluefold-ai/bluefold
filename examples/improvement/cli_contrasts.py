"""Generate hard negatives on a local model and verify both directions."""

import hashlib
import json
from pathlib import Path

from yoomi import hard_negatives

from . import cli_discovery as study
from . import cli_research as cli
from . import local_writer


def synthesize(output: Path, training, encode, binary, model, *, log=None):
    edges = hard_negatives.mine(training, encode)
    study._save(output / "mined.json", edges)

    def generate(prompt):
        path = (
            output
            / "proposals"
            / (hashlib.sha256(prompt.encode()).hexdigest()[:20] + ".json")
        )
        if not path.is_file():
            study._save(
                path,
                json.loads(local_writer.generate(binary, model, prompt, tokens=1540)),
            )
        if log:
            log("Contrast batch", path.stem)
        return study._read(path)

    candidates = hard_negatives.generate(
        edges, study._catalog(), generate, task="an English CLI assistant"
    )
    study._save(output / "proposed.json", candidates)
    return candidates


def screen(training, candidates, encode, scorer):
    """Check the paired rival and a separate nearest competing class."""
    import numpy as np

    examples = study._examples(training)
    catalog = study._catalog()
    docs = cli._documents(training)
    labels = sorted(examples)
    centroids = np.stack(
        [np.mean([encode(x) for x in examples[k]], axis=0) for k in labels]
    )
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    def judge(text, target, rival):
        sims = centroids @ encode(text)
        third = next(
            labels[i] for i in np.argsort(-sims) if labels[i] not in (target, rival)
        )
        order = sorted([target, rival, third])
        margins = scorer(text, [catalog[k] + "\n" + docs[k] for k in order])
        positive = margins[order.index(target)]
        return positive - max(
            v for k, v in zip(order, margins, strict=True) if k != target
        )

    return hard_negatives.screen(training, candidates, judge)
