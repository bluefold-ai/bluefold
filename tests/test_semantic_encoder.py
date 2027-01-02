"""BGE parity and training checks with optional local weights, never downloaded."""

import os
from pathlib import Path

import pytest

from examples.improvement import semantic_encoder


@pytest.mark.parametrize("invalid", ["model.safetensors", "tokenizer.json"])
def test_wrong_base_or_tokenizer_fails_before_model_load(
    tmp_path, monkeypatch, invalid
):
    # Both artifacts are verified before importing the optional MLX runtime.
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "tokenizer.json").write_text("{}")
    if invalid == "tokenizer.json":
        import hashlib

        monkeypatch.setattr(semantic_encoder, "_BASE", hashlib.sha256(b"").hexdigest())
    with pytest.raises(ValueError, match=invalid):
        semantic_encoder.Encoder(tmp_path)


@pytest.fixture(scope="module")
def encoder():
    path = os.environ.get("YOOMI_TEST_BGE")
    if not path:
        pytest.skip("Set YOOMI_TEST_BGE to the pinned local BGE safetensors directory")
    pytest.importorskip("mlx.core")
    pytest.importorskip("tokenizers")
    return semantic_encoder.Encoder(Path(path))


def test_batched_cls_matches_onnx_and_ignores_padding(encoder):
    path = os.environ.get("YOOMI_TEST_BGE_ONNX")
    if not path:
        pytest.skip("Set YOOMI_TEST_BGE_ONNX to the matching local ONNX directory")
    pytest.importorskip("onnxruntime")
    import mlx.core as mx
    import numpy as np

    from examples.improvement.assistant import training_cases
    from examples.improvement.cli_discovery import _encoder

    practice = training_cases(include_validation=False)["training"]
    texts = [r["input"] for r in practice[3:38:7]]
    reference = _encoder(Path(path))
    target = np.stack([reference(x) for x in texts])
    params = encoder.initial()
    states, mask = encoder.prepare(texts)
    assert states.shape == (*mask.shape, 384) and not mx.all(mask).item()
    vectors = encoder.encode(params, states, mask)
    np.testing.assert_allclose(np.asarray(vectors), target, atol=1e-5)
    changed = mx.where(mask[..., None], states, 1.5)
    np.testing.assert_allclose(
        np.asarray(encoder.encode(params, changed, mask)), target, atol=1e-5
    )
    for idx, text in enumerate(texts):
        one = encoder.encode(params, *encoder.prepare([text]))[0]
        np.testing.assert_allclose(np.asarray(one), target[idx], atol=1e-5)


def test_tuned_blocks_get_gradients_and_round_trip(encoder, tmp_path):
    import mlx.core as mx
    from mlx.utils import tree_map

    params = encoder.initial()
    assert set(params) == {"10", "11"}
    assert sum(v.size for block in params.values() for v in block.values()) == 3548928
    states, mask = encoder.prepare(["Find my training tools.", "Inspect a new report."])

    def loss(p):
        vectors = encoder.encode(p, states, mask)
        return (vectors[0] * vectors[1]).sum()

    before, grad = mx.value_and_grad(loss)(params)
    assert all(
        sum(mx.abs(v).sum() for v in block.values()).item() > 0
        for block in grad.values()
    )
    tuned = tree_map(lambda p, g: p - 0.0001 * g, params, grad)
    assert loss(tuned).item() < before.item()
    assert loss(encoder.initial()).item() == before.item()
    path = tmp_path / "blocks.safetensors"
    encoder.save(path, tuned)
    restored = encoder.load(path)
    assert mx.array_equal(
        encoder.encode(tuned, states, mask), encoder.encode(restored, states, mask)
    ).item()
    key = "output.dense.bias"
    params["11"][key] = mx.array([1.0])
    with pytest.raises(ValueError, match="compatible"):
        encoder.save(path, params)
    params["11"][key] = mx.full_like(tuned["11"][key], float("nan"))
    with pytest.raises(ValueError, match="finite"):
        encoder.save(path, params)
    assert loss(encoder.load(path)).item() == loss(tuned).item()
    mx.save_safetensors(path, {"unknown": mx.array([2.0])})
    with pytest.raises(ValueError, match="base"):
        encoder.load(path)


def test_frozen_batches_reorder_and_validate_shapes(encoder):
    import mlx.core as mx

    with pytest.raises(ValueError, match="nonempty"):
        encoder.prepare([" "])
    hidden, mask = encoder.prepare(
        ["A short request."] * 32 + ["One longer example in another batch."]
    )
    params = encoder.initial()
    with pytest.raises(ValueError, match="mask"):
        encoder.encode(params, hidden, mask[:1])
    indices = mx.array([32, 1, 0])
    vectors = encoder.encode(params, hidden[indices], mask[indices])
    assert mx.allclose(vectors[1], vectors[2]).item()
    assert not mx.allclose(vectors[1], vectors[0]).item()
