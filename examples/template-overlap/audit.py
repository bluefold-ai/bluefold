"""Compare literal prompt overlap with overlap after masking one product per message."""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "bluefold/engine/samples"
FIXTURE = ROOT / "site/labs/template-overlap/sample.js"


def bundled_items():
    # Importing the generator would rewrite the sample splits.
    tree = ast.parse((ROOT / "checks/make_sample.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "THINGS")


def rows(path):
    data = []
    with path.open(encoding="utf-8") as file:
        for n, line in enumerate(file, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"{path}:{n} needs a text prompt.")
            data.append(row)
    if not data:
        raise ValueError(f"{path} is empty.")
    return data


def templates(data, items, split):
    for n, row in enumerate(data, 1):
        prompt = row["prompt"]
        matches = [item for item in items if item in prompt]
        if len(matches) != 1 or prompt.count(matches[0]) != 1:
            raise ValueError(f"{split} row {n} must contain exactly one listed product, once.")
        # Keep the position of the slot without reserving a special string.
        yield tuple(prompt.split(matches[0]))


def fixture(items, train, test):
    def array(data):
        return "[\n" + ",\n".join("    " + json.dumps(row) for row in data) + "\n  ]"

    return ('window.bluefoldTemplateSample = {\n'
            f'  "items": {json.dumps(items)},\n'
            f'  "train": {array(train)},\n'
            f'  "test": {array(test)}\n'
            '};\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data", type=Path, help="Folder with train.jsonl, test.jsonl and items.txt.")
    mode.add_argument("--write-sample", action="store_true", help="Rebuild the browser fixture from bundled data.")
    args = parser.parse_args(argv)
    folder = args.data or SAMPLES
    try:
        items = (folder / "items.txt").read_text(encoding="utf-8").splitlines() if args.data else bundled_items()
        if not items or any(not item.strip() for item in items) or len(items) != len(set(items)):
            raise ValueError("List one distinct, nonempty product per line.")
        train = rows(folder / "train.jsonl")
        test = rows(folder / "test.jsonl")
        train_prompts = {row["prompt"] for row in train}
        train_templates = set(templates(train, items, "Training"))
        test_templates = list(templates(test, items, "Test"))
        print(f"Training rows {len(train)} · distinct templates {len(train_templates)}")
        print(f"Test rows {len(test)} · distinct templates {len(set(test_templates))}")
        print(f"Exact matches {sum(row['prompt'] in train_prompts for row in test)}/{len(test)}")
        print(f"Template matches {sum(t in train_templates for t in test_templates)}/{len(test)}")
        if args.write_sample:
            FIXTURE.parent.mkdir(parents=True, exist_ok=True)
            FIXTURE.write_text(fixture(items, train, test), encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
