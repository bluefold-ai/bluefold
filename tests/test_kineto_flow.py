"""Synthetic Chrome events exercise CUDA provenance without requiring a GPU."""

import json

import pytest

from examples.inference.kineto_flow import extract, first_token_us


def event(cat, name, start, duration, *, pid=1, tid=3, **args):
    return dict(
        cat=cat, name=name, ph="X", pid=pid, tid=tid, ts=start, dur=duration, args=args
    )


def kernel(correlation, start, **args):
    fields = {"device": 0, "stream": 7, "grid": [4, 2, 1], "block": [128, 1, 1]}
    return event(
        "kernel",
        "void gemm<half>()",
        start,
        2.125,
        pid=0,
        tid=7,
        correlation=correlation,
        **(fields | args),
    )


def test_delayed_gpu_launch_uses_innermost_cpu_ranges_and_same_thread_only():
    events = [
        event("user_annotation", "flow.token.5", 100, 40),
        event("user_annotation", "flow.layer.3.block", 101, 32),
        event("user_annotation", "flow.layer.3.self_attn.q_proj", 102, 22),
        event("cpu_op", "aten::linear", 103, 20),
        event(
            "cpu_op",
            "aten::mm",
            104,
            10,
            **{
                "Input Dims": [[8, 16], [16, 32], [], "PRIVATE", [True]],
                "Input Values": ["PRIVATE"],
                "Call stack": "/home/PRIVATE",
            },
        ),
        event("user_annotation", "flow.layer.12.mlp", 105, 6, tid=42),
        event("user_annotation", "flow.layer.13.mlp", 105, 6, pid=2),
        event("cuda_runtime", "cudaLaunchKernel", 106.125, 1.375, correlation=42),
        event("user_annotation", "flow.token.6", 140, 30),
        event("user_annotation", "flow.layer.4.block", 141, 20),
        kernel(
            42,
            145.875,
            **{
                "registers per thread": 48,
                "shared memory": 0,
                "est. achieved occupancy %": 37.5,
                "PRIVATE": "PRIVATE",
            },
        ),
        event("gpu_user_annotation", "flow.layer.4.mlp", 142, 12, pid=0, tid=7),
    ]
    events.reverse()
    assert first_token_us(events) == 100
    capture = extract(events, origin_us=50)
    assert capture["launches"] == [
        [5, 3, "self_attn.q_proj", 0, 7, 42, 95875, 2125, 56125, 1375]
    ]
    assert capture["specs"] == [
        dict(
            name="void gemm<half>()",
            api="cudaLaunchKernel",
            op="aten::mm",
            shapes=[[8, 16], [16, 32]],
            device=0,
            grid=[4, 2, 1],
            block=[128, 1, 1],
            registers=48,
            sharedBytes=0,
            occupancy=37.5,
        )
    ]
    assert capture["unmapped"] == 0
    assert "PRIVATE" not in json.dumps(capture)


def test_specs_reused_across_streams_and_steps_preserve_kernel_start_order():
    events = [
        event("user_annotation", "flow.token.1", 100, 10),
        event("user_annotation", "flow.layer.0.lm_head", 102, 4),
        event("cuda_driver", "cuLaunchKernel", 103, 2, correlation=4),
        event("user_annotation", "flow.token.2", 110, 10),
        event("cuda_runtime", "cudaLaunchKernel", 112, 1, correlation=5),
        event("cuda_runtime", "cudaLaunchKernel", 114, 1, correlation=6),
        event("cuda_driver", "cuLaunchKernel", 116, 1, correlation=7),
        kernel(4, 130, **{"est. achieved occupancy %": "inf"}),
        kernel(6, 140, block=[64, 1, 1]),
        kernel(5, 120, stream=12),
        kernel(7, 150, stream=10),
    ]
    capture = extract(events)
    assert len(capture["specs"]) == 3
    assert capture["specs"][0]["op"] == "other"
    assert capture["specs"][0]["api"] == "cudaLaunchKernel"
    assert capture["specs"][1]["api"] == "cuLaunchKernel"
    assert capture["specs"][0]["shapes"] == []
    assert capture["specs"][0]["registers"] is None
    assert capture["specs"][0]["sharedBytes"] is None
    assert capture["specs"][0]["occupancy"] is None
    assert [row[:7] for row in capture["launches"]] == [
        [2, 0, "other", 0, 12, 5, 20000],
        [1, 0, "lm_head", 1, 7, 4, 30000],
        [2, 0, "other", 2, 7, 6, 40000],
        [2, 0, "other", 1, 10, 7, 50000],
    ]


def test_unmapped_count_includes_only_kernels_without_reliable_provenance():
    events = [
        event("user_annotation", "flow.token.1", 100, 10),
        event("cuda_runtime", "cudaLaunchKernel", 101, 1, correlation=2, tid=9),
        event("cuda_runtime", "cudaLaunchKernel", 102, 1, correlation=3),
        event("cuda_runtime", "cudaLaunchKernel", 104, 1, correlation=3),
        event("cuda_runtime", "cudaLaunchKernel", 105, 1, correlation=4),
        event("cuda_runtime", "cudaLaunchKernel", 109, 4, correlation=5),
        event("gpu_memcpy", "copy", 102, 1),
        kernel(1, 105),
        kernel(2, 106),
        kernel(3, 107),
        kernel(4, 108, grid=[1, 0, 1]),
        kernel(5, 115),
    ]
    assert extract(events) == dict(specs=[], launches=[], unmapped=5)
    with pytest.raises(ValueError, match="flow.token"):
        extract(events[1:])


def test_offline_conversion_preserves_kv_concat_shapes_but_omits_source_data(tmp_path):
    from examples.inference.kineto_flow import main

    raw = tmp_path / "trace.json"
    meta = tmp_path / "metadata.json"
    output = tmp_path / "kernels.json"
    fields = dict(
        format="yoomi.kineto.v1",
        project="Test",
        model="small",
        revision="f" * 40,
        torch="2.7.1",
        cuda="12.6",
        gpu="Tesla T4",
        framework="4",
        attention="sdpa",
        layers=2,
        inputTokens=1492,
        outputTokens=2,
        cache=True,
        sameTokens=True,
    )
    shapes = [[1, 2, 1492, 128], [1, 2, 1, 128]]
    events = [
        event("user_annotation", "flow.token.2", 100, 100),
        event("user_annotation", "flow.layer.2.self_attn", 110, 60),
        event(
            "cpu_op",
            "aten::cat",
            120,
            30,
            **{"Input Dims": [shapes, []], "input": "PRIVATE"},
        ),
        event("cuda_runtime", "cudaLaunchKernel", 125, 3, correlation=51),
        kernel(51, 161),
    ]
    raw.write_text(json.dumps({"traceEvents": events, "user": "PRIVATE"}))
    meta.write_text(json.dumps(fields))
    argv = [str(raw), str(output), "--metadata", str(meta)]
    main(argv)
    assert "PRIVATE" not in output.read_text()
    capture = json.loads(output.read_text())
    assert capture["specs"][0]["shapes"] == shapes
    assert capture["launches"][0][:3] == [2, 2, "self_attn"]
    with pytest.raises(SystemExit):
        main(argv)
    assert json.loads(output.read_text()) == capture
    output.unlink()
    for invalid in (fields | {"layers": 1}, fields | {"extra": "PRIVATE"}):
        meta.write_text(json.dumps(invalid))
        with pytest.raises(SystemExit):
            main(argv)
        assert not output.exists()
