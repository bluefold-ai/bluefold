"""Use all 77 Banking77 intents in a fixed cross-project evaluation.

PolyAI Banking77 (CC BY 4.0, https://huggingface.co/datasets/PolyAI/banking77).
Download the pinned CSVs once from the repository root. The public training
file is sufficient until the policies and budgets are frozen.

    mkdir -p .venv/qa37/bank
    base=https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data
    curl -fsSL "$base/train.csv" -o .venv/qa37/bank/train.csv
    python -m examples.improvement.bank_transfer .venv/qa37/bank
    curl -fsSL "$base/test.csv" -o .venv/qa37/bank/test.csv
    python -m examples.improvement.bank_transfer .venv/qa37/bank --include-test

There are no customer or conversation IDs in the release. Treat normalized
utterances as groups. Keep the first original wording per group and discard
entire groups with conflicting labels. The resulting splits differ from the
published benchmark. This does not rule out related paraphrases.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def _groups(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[path.name]:
        raise ValueError(f"Expected the pinned Banking77 {path.name}.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    groups = {}
    for row in reader:
        text, label = row["text"].strip(), row["category"].strip()
        folded = unicodedata.normalize("NFKC", text).casefold()
        key = " ".join(re.findall(r"\w+", folded))
        if not label or not key:
            raise ValueError("Require a Banking77 intent and a nonempty request.")
        # One ID per normalized group across labels and source files.
        uid = "bank-" + hashlib.sha256(key.encode()).hexdigest()
        first = groups.setdefault(uid, dict(id=uid, input=text, expected=label))
        if first is not None and first["expected"] != label:
            groups[uid] = None
    return groups


def _rank(row):
    return hashlib.sha256(("banking77-v1/" + row["id"]).encode()).digest()


def load(folder, *, include_test=False):
    """Split train.csv by intent, leaving test.csv unopened unless requested.

    Fit on approximately 80% of the eligible groups in each intent. Use a
    separate stable ordering for the output, so a prefix isn't label-sorted.
    """
    if type(include_test) is not bool:
        raise ValueError("Choose a boolean include_test.")
    root = Path(folder)
    source = _groups(root / "train.csv")
    intents = defaultdict(list)
    for row in source.values():
        if row is not None:
            intents[row["expected"]].append(row)
    training, development, test = [], [], []
    for rows in intents.values():
        if len(rows) < 2:
            raise ValueError("Each intent needs distinct fit and development cases.")
        rows.sort(key=_rank)
        n = max(1, round(len(rows) / 5))
        development.extend(rows[:n])
        training.extend(rows[n:])
    if include_test:
        # Exclude the whole source, including conflicts and the earlier four-
        # intent practice cases from examples/post-training/banking77/run.py.
        for key, row in _groups(root / "test.csv").items():
            if key not in source and row is not None:
                test.append(row)
        if {row["expected"] for row in test} != intents.keys():
            raise ValueError("Test and training must cover the same Banking77 intents.")
    for split in (training, development, test):
        split.sort(key=lambda row: row["id"])
    return dict(training=training, development=development, test=test)


def counts(splits):
    """Give aggregate coverage without exposing ticket text or identifiers."""
    result = {}
    for name, rows in splits.items():
        support = Counter(row["expected"] for row in rows)
        result[name] = dict(
            total=len(rows),
            intents=len(support),
            minSupport=min(support.values(), default=0),
            maxSupport=max(support.values(), default=0),
        )
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(counts(load(args.folder, include_test=args.include_test)), indent=2)
    )


if __name__ == "__main__":
    main()
