"""Score short command lists with a local, unquantized Qwen3 reranker on MLX."""


def scorer(path, *, cache_prefix=False):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from tokenizers import Tokenizer

    model, config = load_model(path)
    model.eval()
    if (
        not config.get("tie_word_embeddings")
        or config["model_type"] != "qwen3"
        or config.get("quantization")
    ):
        raise ValueError(
            "Use an unquantized Qwen3-Reranker-0.6B snapshot with tied embeddings."
        )
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    if len(encode("no")) != 1 or len(encode("yes")) != 1:
        raise ValueError("Use the original reranker tokenizer.")
    responses = mx.array(encode("no") + encode("yes"))
    head = model.model.embed_tokens.weight[responses]
    prefix = encode(
        '<|im_start|>system\nJudge whether the Document matches the Query under the given instruction. Answer only "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    suffix = encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    instruction = "Decide if this CLI command serves the user’s intent. The document lists example requests for the command."
    if cache_prefix:
        from mlx_lm.models.cache import ConcatenateKVCache

        # Share only constant instruction tokens. Every batch gets fresh cache
        # objects so no question or document can affect a subsequent request.
        shared = prefix + encode(f"<Instruct>: {instruction}\n<Query>:")
        seed = [ConcatenateKVCache() for _ in model.model.layers]
        model.model(mx.array([shared]), cache=seed)
        mx.eval([layer.state for layer in seed])

    def score(query, docs, *, verify=False, use_cache=True):
        seqs = [
            prefix
            + encode(f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {s}")
            + suffix
            for s in docs
        ]
        cache = None
        offset = 0
        if cache_prefix and use_cache and all(s[: len(shared)] == shared for s in seqs):
            offset = len(shared)
            cache = []
            for layer in seed:
                branch = ConcatenateKVCache()
                branch.state = tuple(
                    mx.broadcast_to(t, (len(seqs), *t.shape[1:])) for t in layer.state
                )
                cache.append(branch)
        lengths = [len(s) - offset for s in seqs]
        width = max(lengths)
        # Causal attention ignores all padding to the right of the last real token.
        x = mx.array(
            [s[offset:] + [0] * (width - n) for s, n in zip(seqs, lengths, strict=True)]
        )
        hidden = model.model(x, cache=cache)[
            mx.arange(len(seqs)), mx.array(lengths) - 1, :
        ]
        logits = (hidden @ head.T).astype(mx.float32)
        margins = (logits[:, 1] - logits[:, 0]).tolist()
        if verify:
            for margin, seq in zip(margins, seqs, strict=True):
                full = model.model(mx.array([seq]))[0, -1]
                pair = model.model.embed_tokens.as_linear(full)[responses].astype(
                    mx.float32
                )
                if abs(float((pair[1] - pair[0]).item()) - margin) >= 0.5:
                    raise ValueError("Batched margins differ from individual scores.")
        return margins

    score(
        "Find my bill",
        [
            "invoice and tax receipts",
            "shipment tracking and parcel status",
            "purchase history",
        ],
        verify=True,
    )
    return score
