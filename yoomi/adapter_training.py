"""Low-rank updates to a causal model's final projection for finite action menus.

The host caches x (input to the last MLP down projection) and h (residual
including its unmodified output). Under single-token constrained decoding the
adapter need only run at the final position. The frozen language model's own
RMS normalization and token embeddings turn that update into action logits.
"""


def logits(x, h, readout, norm, eps, adapter=None):
    import mlx.core as mx

    if adapter is not None:
        h = h + (x @ adapter["a"]) @ adapter["b"]
    return mx.fast.rms_norm(h, norm, eps) @ readout.T


def fit(
    features,
    targets,
    *,
    rank=16,
    steps=100,
    rate=0.001,
    seed=46,
    eps=1e-6,
    initial=None,
    preferences=None,
    verified_groups=None,
    weights=None,
    beta=0.5,
    kl=0.05,
):
    """Fit one supervised, preference or verifiable-reward stage on Apple MLX.

    Preferences map example indices to rejected action indices. Each verified
    group is a sequence of row indices whose target actions were checked by the
    host. A group earns one only for that exact sequence. Independent decisions
    give a closed-form expected reward, so this stage needs no sampled rollouts.
    """
    import math

    import mlx.core as mx
    import mlx.optimizers as optim

    if (
        not all(type(t) is int and t > 0 for t in (rank, steps))
        or not all(
            type(t) in (int, float) and math.isfinite(t) and t > 0
            for t in (rate, eps, beta, kl)
        )
        or (preferences is not None and verified_groups is not None)
    ):
        raise ValueError("Choose a single objective and positive training settings.")
    x, h, readout, norm = (features[k] for k in ("x", "h", "readout", "norm"))
    if (
        x.ndim != 2
        or h.ndim != 2
        or readout.ndim != 2
        or not len(targets)
        or not x.shape[1]
        or not h.shape[1]
        or len(x) != len(targets)
        or len(h) != len(x)
        or len(readout) < 2
        or norm.shape != (h.shape[1],)
        or readout.shape[1] != h.shape[1]
        or not all(type(t) is int and 0 <= t < len(readout) for t in targets)
    ):
        raise ValueError("Match cached MLP inputs and outputs, vocabulary and targets.")
    if initial is None:
        if preferences is not None or verified_groups is not None:
            raise ValueError("Preference and reward updates need a reference adapter.")
        a = mx.random.normal((x.shape[1], rank), key=mx.random.key(seed)) * 0.01
        initial = dict(a=a, b=mx.zeros((rank, h.shape[1])))
    if (
        initial.keys() != {"a", "b"}
        or initial["a"].shape != (x.shape[1], rank)
        or initial["b"].shape != (rank, h.shape[1])
    ):
        raise ValueError("Adapter dimensions changed.")
    if weights is not None and (
        len(weights) != len(x)
        or not all(
            type(v) in (float, int) and math.isfinite(v) and v > 0 for v in weights
        )
        or preferences is not None
        or verified_groups is not None
    ):
        raise ValueError("Use positive weights for supervised examples only.")

    def forward(params):
        return logits(x, h, readout, norm, eps, params)

    y = mx.array(targets)
    ix = mx.arange(len(x))
    if preferences is not None:
        if (
            not isinstance(preferences, dict)
            or not preferences
            or not all(
                type(i) is int
                and 0 <= i < len(x)
                and type(t) is int
                and 0 <= t < len(readout)
                and t != targets[i]
                for i, t in preferences.items()
            )
        ):
            raise ValueError("Require valid, distinct rejected actions.")
        pick = mx.array(list(preferences))
        rejected = mx.array(list(preferences.values()))

        def gap(scores):
            return scores[pick, y[pick]] - scores[pick, rejected]

        reference = gap(forward(initial))

        def objective(params):
            return mx.mean(
                mx.logaddexp(0.0, -beta * (gap(forward(params)) - reference))
            )
    elif verified_groups is not None:
        if not isinstance(verified_groups, (list, tuple)) or not all(
            isinstance(g, (list, tuple)) for g in verified_groups
        ):
            raise ValueError("Require a list of verified workflows.")
        indices = [i for group in verified_groups for i in group]
        if (
            not verified_groups
            or any(not g for g in verified_groups)
            or any(type(i) is not int or not 0 <= i < len(x) for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Require disjoint nonempty verified workflows.")
        width = max(map(len, verified_groups))
        gather = mx.array(
            [list(g) + [len(x)] * (width - len(g)) for g in verified_groups]
        )

        def logprobs(params):
            z = forward(params)
            return z - mx.logsumexp(z, axis=1, keepdims=True)

        ref = logprobs(initial)

        def objective(params):
            lp = logprobs(params)
            success = mx.concatenate([lp[ix, y], mx.zeros(1)])
            reward = mx.mean(mx.exp(mx.sum(success[gather], axis=1)))
            divergence = mx.mean(mx.sum(mx.exp(lp) * (lp - ref), axis=1))
            return kl * divergence - reward
    else:
        weight = mx.array(weights or [1.0] * len(x))

        def objective(params):
            z = forward(params)
            return mx.sum(weight * (mx.logsumexp(z, axis=1) - z[ix, y])) / mx.sum(
                weight
            )

    optimizer = optim.Adam(learning_rate=rate)
    params = initial.copy()
    grad = mx.value_and_grad(objective)
    start = objective(params).item()
    if not math.isfinite(start):
        raise ValueError("Nonfinite reference objective.")
    for _ in range(steps):
        _, g = grad(params)
        params = optimizer.apply_gradients(g, params)
        mx.eval(params, optimizer.state)
    end = objective(params).item()
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("Nonfinite adapter objective.")
    return params, dict(initial=start, final=end, steps=steps)
