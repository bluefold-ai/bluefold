"""Evaluate an action-focused prompt with the full catalog and no retrieval."""

import argparse
import json
from pathlib import Path

import bench

HERE = Path(__file__).resolve().parent
STUDY = HERE / "model-study"


def request(question):
    return f"Request: {question}\nSubcommand:"


def instructions():
    """Keep the two benchmark demonstrations and use the same format for queries."""
    messages = bench.messages()
    messages[0]["content"] = (HERE / "commands.txt").read_text(
        encoding="utf-8"
    ).strip() + (
        "\nFocus on the main action the user wants to perform now. "
        "Distinguish that action from context, completed steps and future goals. "
        "Match the action and its object to the best description above. "
        "Copy only the command name before the colon, exactly as written."
    )
    for message in messages:
        if message["role"] == "user":
            message["content"] = request(message["content"])
    return messages


def predict(runtime, questions):
    """Return cached answers and flag token differences from full generation."""
    from mlx_lm.models.cache import make_prompt_cache

    model, tok, kernel, _ = runtime
    inputs = [{"prompt": request(question)} for question in questions]
    prefix, cases = bench.prompts(tok, instructions(), inputs)
    cache = make_prompt_cache(model)
    kernel["prefill"](model, prefix, cache)
    predictions = []
    for ids in cases:
        _, cached = kernel["run"](model, tok, ids, prefix, cache)
        _, full = kernel["run"](model, tok, ids, prefix, None)
        detail = {}
        if cached != full:
            detail["full_answer"] = tok.decode(
                [t for t in full if t not in tok.eos_token_ids]
            )
        predictions.append(
            {
                "answer": tok.decode([t for t in cached if t not in tok.eos_token_ids]),
                "capped": cached[-1] not in tok.eos_token_ids
                or full[-1] not in tok.eos_token_ids,
                "mismatch": cached != full,
                **detail,
            }
        )
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((STUDY / "development.json").read_text(encoding="utf-8"))
    predictions = predict(bench.load_model(args.model_dir), [r["prompt"] for r in rows])
    for row, prediction in zip(rows, predictions, strict=True):
        prediction["id"] = row["id"]
    (STUDY / "prompt.json").write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cases": len(rows),
                "correct": sum(
                    p["answer"] == r["expected"] and not p["capped"]
                    for p, r in zip(predictions, rows, strict=True)
                ),
                "capped": sum(p["capped"] for p in predictions),
                "mismatch": sum(p["mismatch"] for p in predictions),
            }
        )
    )


if __name__ == "__main__":
    main()
