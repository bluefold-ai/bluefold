"""Synthetic controls for mining, vetting and training a contrastive encoder."""

import json
import math

import pytest

from bluefold.engine import Problem
from yoomi import hard_negatives as pairs
from yoomi import semantic_training as training


def row(text, label):
    return dict(id=text, input=text, expected=label)


def proposal(tag, *texts, labels=("left", "right")):
    return dict(id=tag, labels=list(labels), texts=list(texts))


LEFT = "Please move the window to the left"
RIGHT = "Send the current panel to my right"
SEEDS = [
    row("Shift the blue button over here", "left"),
    row("Slide the orange bar away from me", "right"),
]


def test_vote_uses_held_out_example_and_respects_input_order_independence():
    pytest.importorskip("numpy")
    rows = [row(k, k[0]) for k in ("a0", "a1", "b0", "b1")]
    vectors = {
        "a0": [1, 0],
        "a1": [0, 1],
        "b0": [1, -math.sqrt(3)],
        "b1": [1, -math.sqrt(3)],
    }
    # With self-inclusion a0 prefers its own class (.707 vs .5).
    # Without it a0 votes twice for b, all other rows vote once.
    plan = pairs.mine(rows, vectors.__getitem__)
    assert plan == [dict(labels=["a", "b"], votes=5, similarity=-0.258819)]
    assert pairs.mine(rows[::-1], vectors.__getitem__) == plan


def test_nearest_rivals_cover_each_label_without_self_pairs():
    np = pytest.importorskip("numpy")
    rows = [row(k + str(i), k) for k in "abcd" for i in range(2)]
    plan = pairs.mine(rows, lambda text: np.eye(4)["abcd".index(text[0])], neighbors=1)
    assert {label for edge in plan for label in edge["labels"]} == set("abcd")
    assert all(a < b for a, b in (e["labels"] for e in plan))
    assert len(plan) == len({tuple(e["labels"]) for e in plan})
    assert all("input" not in e for e in plan)


def test_mining_rejects_duplicates_empty_classes_and_invalid_vectors():
    pytest.importorskip("numpy")
    rows = [row(k, k[0]) for k in ("a0", "a1", "b0", "b1")]
    for bad in (rows[:-1], rows[:2], rows + [row("A0!", "b")]):
        with pytest.raises(Problem):
            pairs.mine(bad, lambda _: pytest.fail("Malformed rows reached the encoder"))
    for bad_vector in (
        1.0,
        [1.0, 0.0, 0.0],
        [0.0, 0.0],
        [float("inf"), 1.0],
        [-1.0, 0.0],
    ):
        with pytest.raises(Problem):
            pairs.mine(
                rows, lambda text, bad=bad_vector: bad if text == "a1" else [1.0, 0.0]
            )


def test_generation_binds_order_and_never_includes_training_inputs():
    plan = [dict(labels=[a, b], private="secret") for a, b in ("ab", "ac", "bc", "ca")]
    batches = []

    def write(prompt):
        assert "secret" not in prompt
        tasks = json.loads(prompt.splitlines()[-1])
        batches.append(len(tasks))
        return {
            k: [[a["meaning"], b["meaning"]] for _ in range(4)]
            for k, (a, b) in tasks.items()
        }

    catalog = {k: f"definition for {k}" for k in "abc"}
    result = pairs.generate(plan, catalog, write)
    assert batches == [3, 1]
    assert len(result) == len({r["id"] for r in result}) == 16
    assert result[-1]["labels"] == ["c", "a"]
    for r in result:
        assert r["texts"] == [catalog[k] for k in r["labels"]]
    for bad in (None, {}, {"0": [[LEFT, RIGHT]]}, {"1": [[LEFT, RIGHT]] * 4}):
        with pytest.raises(Problem):
            pairs.generate(plan[:1], catalog, lambda _, output=bad: output)


def test_screen_rejects_both_sides_before_scoring_on_copy_or_format_error():
    candidates = [
        proposal("a", "SHIFT THE BLUE BUTTON OVER HERE!", RIGHT),
        proposal("b", LEFT, LEFT.lower()),
        proposal("c", "Shift the blue button over here now", RIGHT),
        proposal("d", LEFT, "the left window please move to"),
        proposal("e", LEFT, "<|im_start|> can you do this please"),
        proposal("f", RIGHT),
        proposal("g", LEFT, None),
    ]
    report = pairs.screen(
        SEEDS, candidates, lambda *_: pytest.fail("Malformed pair reached judge")
    )
    assert not report["examples"]
    assert report["rejected"] == {"format": 3, "duplicate": 2, "near_duplicate": 2}
    assert all(not r["margins"] for r in report["audit"])


def test_margin_must_pass_both_ways_and_only_retained_pairs_reserve_examples():
    calls = []

    def judge(text, positive, negative):
        calls.append((text, positive, negative))
        return 0.5 if len(calls) == 2 else 1.0

    report = pairs.screen(
        SEEDS, [proposal(tag, LEFT, RIGHT) for tag in "xyz"], judge, minimum=0.5
    )
    assert calls == [(LEFT, "left", "right"), (RIGHT, "right", "left")] * 2
    assert report["examples"] == [
        dict(id="y-0", input=LEFT, expected="left", rival="right"),
        dict(id="y-1", input=RIGHT, expected="right", rival="left"),
    ]
    assert report["rejected"] == {"unconfirmed": 1, "duplicate": 1}


def test_screen_refuses_bad_rivals_id_collisions_and_nonfinite_scores():
    good = proposal("x", LEFT, RIGHT)
    for bad in (
        good,
        proposal("x-1", LEFT, RIGHT),
        proposal("y", LEFT, RIGHT, labels=("left", "left")),
        proposal("z", LEFT, RIGHT, labels=("left", "absent")),
    ):
        with pytest.raises(Problem):
            pairs.screen(SEEDS, [good, bad], lambda *_: 2.0)
    for margin in (True, float("nan"), float("inf")):
        with pytest.raises(Problem):
            pairs.screen(SEEDS, [good], lambda *_, value=margin: value)
        with pytest.raises(Problem):
            pairs.screen(SEEDS, [good], lambda *_: 1.0, minimum=margin)


def test_reject_bad_training_before_encoder_access():
    for malformed in (
        dict(rival="absent"),
        dict(rival="right"),
        dict(input=None),
        dict(expected=None),
        dict(input="Shift the BLUE button over here!"),
    ):
        rows = [SEEDS[0], {**SEEDS[1], **malformed}]
        with pytest.raises(Problem):
            training.train(None, rows)
    for options in (dict(seed=True), dict(epochs=-1), dict(pair_weight=float("nan"))):
        with pytest.raises(Problem):
            training.train(None, SEEDS, **options)


class TinyEncoder:
    """A single trainable 2x2 matrix. The encoder sees only the input string."""

    def __init__(self, mx):
        self.mx = mx
        self.requests = []
        self.features = {
            "p": [1.0, 0.0],
            "q": [0.8, 0.6],
            "r": [0.98, 0.2],
            "s": [0.0, 1.0],
            "t": [-1.0, 0.0],
        }

    def initial(self):
        return {"projection": self.mx.eye(2)}

    def prepare(self, texts):
        self.requests.append(list(texts))
        return self.mx.array([self.features[t] for t in texts]), self.mx.ones(
            (len(texts), 1)
        )

    def encode(self, params, hidden, mask):
        projected = (hidden * mask) @ params["projection"]
        return projected / self.mx.linalg.norm(projected, axis=-1, keepdims=True)


def test_tiny_encoder_frozen_and_supervised_controls_and_explicit_pair_gradient():
    mx = pytest.importorskip("mlx.core")
    np = pytest.importorskip("numpy")
    enc = TinyEncoder(mx)
    rows = [row("p", "a"), row("q", "a"), row("r", "b"), row("s", "c")]
    paired = [dict(rows[0], rival="b"), *rows[1:]]
    frozen, base = training.train(enc, paired, epochs=0)
    assert enc.requests == [["p", "q", "r", "s"]]
    assert base["labels"] == ["a", "b", "c"] and not base["loss"]
    assert base["counts"] == {"a": 2, "b": 1, "c": 1}
    scores = training.scores(enc, frozen, ["p", "r"])
    assert scores[0][0] == pytest.approx(1.8 / math.hypot(1.8, 0.6))
    assert scores[1][1] == pytest.approx(1.0)
    no_rivals, regular = training.train(enc, rows, epochs=1)
    control, ce = training.train(enc, paired, epochs=1, pair_weight=0)
    tuned, report = training.train(enc, paired, epochs=1, pair_weight=2)
    repeat, again = training.train(enc, paired, epochs=1, pair_weight=2)
    assert report == again and report["hardNegatives"] == 1
    assert regular["loss"] == ce["loss"]
    np.testing.assert_array_equal(np.asarray(no_rivals[1]), np.asarray(control[1]))
    np.testing.assert_array_equal(np.asarray(tuned[1]), np.asarray(repeat[1]))
    # One marked pair, target class count 2 of 4 across three labels.
    expected = (
        2 * math.log1p(math.exp(1 + 32 * (scores[0][1] - scores[0][0]))) / (3 * 2)
    )
    assert report["loss"][0] - ce["loss"][0] == pytest.approx(expected, abs=1e-5)
    assert not mx.array_equal(frozen[0]["projection"], tuned[0]["projection"]).item()
    # The explicit rival reverses the sign of one update in this example.
    assert (control[0]["projection"][0, 1] * tuned[0]["projection"][0, 1]).item() < 0
    assert mx.array_equal(frozen[0]["projection"], mx.eye(2)).item()
    np.testing.assert_allclose(
        training.scores(enc, tuned, ["p"] * 33),
        [training.scores(enc, tuned, ["p"])[0]] * 33,
        atol=1e-6,
    )


def test_reject_cancelling_prototype():
    mx = pytest.importorskip("mlx.core")
    rows = [row("p", "a"), row("t", "a"), row("s", "b")]
    with pytest.raises(Problem):
        training.train(TinyEncoder(mx), rows, epochs=0)


def test_contrast_only_requires_a_seed_in_every_class_and_explicit_boolean():
    unseeded = [dict(row("p", "a"), rival="b"), row("r", "b")]
    with pytest.raises(Problem, match="original training"):
        training.train(None, unseeded, contrast_only=True)
    for flag in (1, "false", None):
        with pytest.raises(Problem):
            training.train(None, SEEDS, contrast_only=flag)


def test_contrast_only_uses_seed_centers_but_updates_from_hard_negative():
    mx = pytest.importorskip("mlx.core")
    np = pytest.importorskip("numpy")
    enc = TinyEncoder(mx)
    seeds = [row("q", "a"), row("r", "b"), row("s", "c")]
    marked = [dict(row("p", "a"), rival="b"), *seeds]
    plain, _ = training.train(enc, seeds, epochs=0)
    expanded, more = training.train(enc, marked, epochs=0, contrast_only=False)
    anchored, restricted = training.train(enc, marked, epochs=0, contrast_only=True)
    assert more["contrastOnly"] is False and restricted["contrastOnly"] is True
    assert restricted["hardNegatives"] == 1
    assert mx.array_equal(plain[1], anchored[1]).item()
    assert not mx.array_equal(expanded[1], anchored[1]).item()

    # One minibatch. With zero pair loss, the synthetic request contributes
    # neither a cross-entropy term nor a vector to the recomputed class head.
    seed_model, ce = training.train(enc, seeds, epochs=1)
    disabled, off = training.train(
        enc, marked, epochs=1, contrast_only=True, pair_weight=0
    )
    assert off["loss"] == pytest.approx(ce["loss"], abs=1e-6)
    np.testing.assert_allclose(
        np.asarray(disabled[1]), np.asarray(seed_model[1]), atol=1e-6
    )
    tuned, on = training.train(enc, marked, epochs=1, contrast_only=True, pair_weight=1)
    positive, negative, _ = training.scores(enc, anchored, ["p"])[0]
    expected = math.log1p(math.exp(1 + 32 * (negative - positive))) / 3
    assert on["loss"][0] - off["loss"][0] == pytest.approx(expected, abs=1e-5)
    assert (disabled[0]["projection"][0, 1] * tuned[0]["projection"][0, 1]).item() < 0
    # The head is recomputed *after* updating, still only from the seeds.
    updated = enc.encode(tuned[0], *enc.prepare(["q", "r", "s"]))
    np.testing.assert_allclose(np.asarray(tuned[1]), np.asarray(updated), atol=1e-6)
    assert not mx.array_equal(tuned[1], anchored[1]).item()
