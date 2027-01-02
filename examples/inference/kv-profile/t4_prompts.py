"""Shared inputs for the timed pairs and the separate full Kineto capture."""


def log_prompts(tok, length):
    from random import Random

    # Deterministic synthetic log review tasks. Keep the instruction at the end
    # and vary the length of history. Each row runs without padding or a mask.
    tasks = [
        ("routing", "List the services that sent traffic to the west region and give the most recent request IDs."),
        ("retries", "Summarize the failed requests and name the most recent service to retry an operation."),
        ("latency", "List the slowest operations, including service name, duration and request ID."),
        ("deploy", "Which service version handled the last request? Describe the preceding version changes."),
    ]

    def inputs(index, length):
        rng = Random(4100 + index)
        history = []
        for i in range(512):
            service = rng.choice(["search", "feed", "ranking", "indexer"])
            region = rng.choice(["west", "north", "east"])
            status = rng.choice(["ok", "failed", "retry", "ok"])
            history.append(f"req={i} {region} {service} v{1 + i // 60} {rng.randint(20, 900)}ms {status}")
        prefix = tok.apply_chat_template([{"role": "user", "content": "Review these request logs."}],
                                         tokenize=False, add_generation_prompt=True)
        left, right = prefix.split("Review these request logs.")
        head = tok.encode(left + "Review these request logs.\n", add_special_tokens=False)
        tail = tok.encode("\n" + tasks[index][1] + right, add_special_tokens=False)
        body = tok.encode("\n".join(history), add_special_tokens=False)
        budget = length - len(head) - len(tail)
        if not 0 < budget <= len(body):
            raise ValueError(f"Invalid input budget {budget} for {length} tokens and {len(body)} history tokens")
        ids = head + body[-budget:] + tail
        assert len(ids) == length
        return ids

    return {task: inputs(i, length) for i, (task, _) in enumerate(tasks)}
