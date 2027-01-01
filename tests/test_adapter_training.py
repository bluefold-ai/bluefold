"""Check the three constrained one-token objectives without a downloaded model."""

import math
from statistics import fmean

import pytest

from yoomi import adapter_training as training

TARGETS = [1, 2, 0, 2]
SETTINGS = dict(rank=2, steps=25, rate=0.025)
EPS = 1e-6


@pytest.fixture
def tiny():
    mx = pytest.importorskip("mlx.core")
    features = dict(
        x=mx.eye(4),
        h=mx.array(
            [[0.8, -0.1, 0.2], [0.1, 0.9, -0.4], [-0.4, 0.2, 0.5], [0.5, 0.1, 0.3]]
        ),
        readout=mx.array([[1.0, 0.2, 0.1], [0.1, 0.9, -0.2], [0.3, -0.1, 1.0]]),
        norm=mx.array([1.2, 0.8, 1.1]),
    )
    reference = dict(
        a=mx.array([[0.1, -0.2], [0.6, 0.4], [-0.4, 0.8], [0.1, -0.1]]),
        b=mx.array([[0.3, 0.2, -0.1], [0.2, -0.4, 0.3]]),
    )
    return features, reference


def _probabilities(features, adapter):
    scores = training.logits(**features, eps=EPS, adapter=adapter).tolist()
    return [[math.exp(v) / sum(map(math.exp, row)) for v in row] for row in scores]


def _train(tiny, **options):
    features, reference = tiny
    before = {k: v.tolist() for k, v in (features | reference).items()}
    fitted, report = training.fit(
        features, TARGETS, initial=reference, **SETTINGS, **options
    )
    assert before == {k: v.tolist() for k, v in (features | reference).items()}
    assert report["steps"] == SETTINGS["steps"]
    assert report["final"] < report["initial"]
    return _probabilities(features, reference), _probabilities(features, fitted), report


def test_adapter_applies_residual_before_rms_norm_and_token_readout(tiny):
    features, adapter = tiny
    # The first feature is [1, 0, 0, 0], so x @ A is [0.1, -0.2].
    residual = [0.8 + 0.03 - 0.04, -0.1 + 0.02 + 0.08, 0.2 - 0.01 - 0.06]
    rms = math.sqrt(fmean(v * v for v in residual) + EPS)
    normed = [v * w / rms for v, w in zip(residual, [1.2, 0.8, 1.1], strict=True)]
    expected = [
        sum(a * b for a, b in zip(normed, token, strict=True))
        for token in features["readout"].tolist()
    ]
    actual = training.logits(**features, eps=EPS, adapter=adapter)
    assert actual[0].tolist() == pytest.approx(expected, abs=1e-6)


def test_supervised_initialization_preserves_base_logits(tiny):
    features, _ = tiny
    base = _probabilities(features, None)
    expected = -fmean(math.log(row[t]) for row, t in zip(base, TARGETS, strict=True))
    params, result = training.fit(features, TARGETS, **SETTINGS)
    assert result["initial"] == pytest.approx(expected)
    assert result["final"] < result["initial"]
    assert params["a"].shape == (4, 2)
    assert params["b"].shape == (2, 3)


def test_supervised_weighted_cross_entropy(tiny):
    weights = [0.1, 1.0, 3.0, 0.5]
    before, after, report = _train(tiny, weights=weights)
    for key, probs in (("initial", before), ("final", after)):
        expected = -sum(
            w * math.log(row[t])
            for w, row, t in zip(weights, probs, TARGETS, strict=True)
        ) / sum(weights)
        assert report[key] == pytest.approx(expected, abs=1e-6)


def test_preference_loss_uses_only_rejected_pairs_and_frozen_log_odds(tiny):
    rejected = {2: 2, 0: 0}
    beta = 0.34
    before, after, report = _train(tiny, preferences=rejected, beta=beta)
    assert report["initial"] == pytest.approx(math.log(2))
    losses = []
    for i, loser in rejected.items():
        winner = TARGETS[i]
        original = before[i][winner] / before[i][loser]
        updated = after[i][winner] / after[i][loser]
        assert updated > original
        losses.append(math.log1p((original / updated) ** beta))
    assert report["final"] == pytest.approx(fmean(losses), abs=1e-6)


def test_verified_reward_is_joint_per_group_with_forward_kl_on_all_rows(tiny):
    # Step 3 has no verified reward. It still contributes to the KL penalty.
    kl = 0.2
    before, after, report = _train(tiny, verified_groups=[[0], [2, 1]], kl=kl)

    def reward(p):
        return (p[0][1] + p[2][0] * p[1][2]) / 2

    divergence = fmean(
        sum(p * math.log(p / q) for p, q in zip(new, old, strict=True))
        for new, old in zip(after, before, strict=True)
    )
    assert reward(after) > reward(before)
    assert divergence > 0
    assert report["initial"] == pytest.approx(-reward(before), abs=1e-6)
    assert report["final"] == pytest.approx(kl * divergence - reward(after), abs=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        dict(steps=True),
        dict(rate=float("inf")),
        dict(rank=0),
        dict(beta=0),
        dict(kl=-0.1),
        dict(weights=[1, 1, 0, 2]),
        dict(weights=[1, 1]),
        dict(weights=[1, 1, 1, 1], preferences={0: 0}),
        dict(preferences={}),
        dict(preferences=[(0, 0)]),
        dict(preferences={0: 1}),
        dict(preferences={4: 0}),
        dict(preferences={0: 3}),
        dict(preferences={0: 0}, verified_groups=[[1]]),
        dict(verified_groups=[]),
        dict(verified_groups=[0, 1]),
        dict(verified_groups={0: [0]}),
        dict(verified_groups=[[0], []]),
        dict(verified_groups=[[0, 1], [1]]),
        dict(verified_groups=[[True]]),
        dict(verified_groups=[[4]]),
    ],
)
def test_reject_invalid_objective_or_hyperparameters(tiny, options):
    features, initial = tiny
    with pytest.raises(ValueError):
        training.fit(features, TARGETS, initial=initial, **(SETTINGS | options))


@pytest.mark.parametrize(
    "options", [dict(verified_groups=[[0]]), dict(preferences={1: 1})]
)
def test_post_supervised_stages_need_a_reference(tiny, options):
    with pytest.raises(ValueError, match="reference"):
        training.fit(tiny[0], TARGETS, **SETTINGS, **options)


def test_reject_incompatible_targets_and_adapter(tiny):
    features, adapter = tiny
    for targets in (TARGETS[:-1], [1, 2, 0, 3], [0, True, 2, 1]):
        with pytest.raises(ValueError):
            training.fit(features, targets, **SETTINGS)
    with pytest.raises(ValueError):
        training.fit(features, TARGETS, initial=adapter, rank=3)


def test_reject_empty_projection_and_nonfinite_reference(tiny):
    features, adapter = tiny
    with pytest.raises(ValueError):
        training.fit(dict(features, x=features["x"][:, :0]), TARGETS, **SETTINGS)
    invalid = dict(adapter, b=adapter["b"] * float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        training.fit(features, TARGETS, initial=invalid, **SETTINGS)
