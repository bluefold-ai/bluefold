"""Try a CLI question without executing the answer. Optionally inspect both prefills."""

import argparse
import json
from pathlib import Path

import assistant
import bench


def first_tokens(model, tok, kernel, prefix, ids, split):
    """Probe the first decision separately so logging cannot affect the benchmark."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    if split:
        kernel["prefill"](model, prefix, cache)
        ids = ids[len(prefix) :]
    kernel["prefill"](model, ids[:-1], cache)
    scores = model(mx.array([[ids[-1]]]), cache=cache)[0, -1]
    top = mx.argsort(-scores)[:2].tolist()
    return [dict(token=tok.decode([i]), id=i, logit=scores[i].item()) for i in top]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument(
        "--variant",
        choices=(
            "base",
            "catalog",
            "retrieval",
            "explicit",
            "lookup",
            "repaired",
            "repair-144",
            "model-216",
            "cascade-312",
            "confidence-384",
            "review-456",
        ),
        default="explicit",
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Weights for model-216, cascade-312, confidence-384 or review-456",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="also show full vs cached answers and first-token logits",
    )
    args = parser.parse_args()
    if args.variant in ("cascade-312", "confidence-384", "review-456"):
        if not args.weights:
            parser.error("Supply --weights for this variant")
        if args.variant == "review-456":
            from review_route import load_route
        elif args.variant == "confidence-384":
            from confidence_route import load_route
        else:
            from cost_route import load_route

        predict = load_route(args.weights, args.model_dir)
        answer, calls = predict(args.question)
        print(json.dumps(dict(reply=answer, calls=calls)) if args.inspect else answer)
        return
    if (args.variant == "model-216") != bool(args.weights):
        parser.error("Use --variant model-216 and --weights together")
    if args.variant == "model-216":
        import check_model

        answer = check_model.classify(args.weights, args.model_dir, [args.question])[0]
        if answer is not None:
            print(
                json.dumps(dict(source="head", reply=answer))
                if args.inspect
                else answer
            )
            return
        args.variant = "repair-144"
    if args.variant == "lookup":
        print(assistant.lookup(args.question).partition(":")[0] or "(no match)")
        return

    if args.variant in ("repaired", "repair-144"):
        import auto_repair

        if args.variant == "repair-144":
            import continue_repair

            study = continue_repair.frozen()
        else:
            study = auto_repair.frozen()
        catalog = auto_repair.index(study["aliases"])
        answer = auto_repair.route(args.question, catalog)
        if answer is not None:
            print(
                json.dumps(dict(source="lookup", reply=answer))
                if args.inspect
                else answer
            )
            return
        args.variant = "explicit"

    model, tok, kernel, _ = bench.load_model(args.model_dir)
    from mlx_lm.models.cache import make_prompt_cache

    messages = assistant.instructions(bench.messages(), args.variant)
    prompt = assistant.request(args.question, args.variant)
    prefix, (ids,) = bench.prompts(tok, messages, [dict(prompt=prompt)])
    cache = make_prompt_cache(model)
    kernel["prefill"](model, prefix, cache)
    result = {}
    for mode, state in [("reuse", cache), ("full", None)]:
        _, output = kernel["run"](model, tok, ids, prefix, state)
        reply = tok.decode([t for t in output if t not in tok.eos_token_ids])
        if not args.inspect:
            print(reply)
            return
        result[mode] = dict(
            reply=reply,
            ids=output,
            capped=output[-1] not in tok.eos_token_ids,
            top=first_tokens(model, tok, kernel, prefix, ids, state is not None),
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
