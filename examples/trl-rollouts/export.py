"""Convert one trusted TRL completion table to a local Loopomi rollout audit."""

import argparse
import json
import math
import os
from pathlib import Path


def text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        # Preserve roles and tool messages. Do not apply a new chat template.
        return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    raise ValueError("Expected text or chat messages in prompt and completion.")


def normalize(row, reward):
    step, score = row["step"], row[reward]
    if type(step) is not int or not 0 <= step < 2**53:
        raise ValueError("Expected a nonnegative integer step.")
    if type(score) not in (int, float) or not math.isfinite(score):
        raise ValueError("Choose a numeric reward column with a finite score for every completion.")
    prompt = text(row["prompt"])
    if not prompt.strip():
        raise ValueError("A prompt is empty.")
    return dict(step=step, prompt=prompt, completion=text(row["completion"]), reward=score)


def export(source, target, reward):
    from pyarrow.parquet import ParquetFile

    if target.suffix.lower() != ".jsonl":
        raise ValueError("Choose a new .jsonl output file.")
    with ParquetFile(source) as table:
        columns = ["step", "prompt", "completion"]
        if reward in (*columns, "advantage") or not {*columns, reward} <= set(table.schema_arrow.names):
            raise ValueError("Expected step, prompt, completion and one named reward column. Check the Parquet schema.")
        rows = table.metadata.num_rows
        if not 1 <= rows <= 20_000:
            raise ValueError("Use a table of 1 to 20,000 completions.")
        total = 0
        stream = open(target, "xb", opener=lambda path, flags: os.open(path, flags, 0o600))
        try:
            with stream:
                for batch in table.iter_batches(batch_size=64, columns=[*columns, reward]):
                    for row in batch.to_pylist():
                        line = (json.dumps(normalize(row, reward), ensure_ascii=False) + "\n").encode()
                        total += len(line)
                        if len(line) > 4 * 1024**2 or total > 500_000_000:
                            raise ValueError("Use a smaller completion table for local review.")
                        stream.write(line)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--reward-column", required=True, help="Name of one logged reward function")
    args = parser.parse_args()
    try:
        rows = export(args.source, args.target, args.reward_column)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Exported {rows} completions. Open the JSONL file in Post-training → Inspect rollouts.")


if __name__ == "__main__":
    main()
