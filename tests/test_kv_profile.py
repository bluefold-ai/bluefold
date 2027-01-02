"""Verify the 4 × 4,096 T4 recording and its separate paired decode sweep."""

import gzip
import hashlib
import json
from importlib import import_module
from statistics import median

import pytest

replay = import_module("examples.inference.kv-profile.replay")


@pytest.fixture(scope="module")
def capture():
    return json.loads(replay.TRACE.read_bytes())


def test_long_batch_recording(capture):
    assert hashlib.sha256(replay.TRACE.read_bytes()).hexdigest() == "204192ee3e51f2ee26411e3ad54464c7f49cf43dfa762a745a98bf79aad5517a"
    report = replay.load()
    assert report == replay.summarize(capture)
    assert (report["batch"], report["inputTokens"], report["outputTokens"]) == (4, 4096, 24)
    assert (report["decodeSteps"], report["layers"]) == (23, 28)
    for key, count, ms in [
        ("decode", 27531, 1102.366797), ("attention", 644, 269.782596),
        ("copy", 1288, 359.730680), ("cat", 2576, 112.138971),
        ("movement", 3864, 471.869651), ("append", 1288, 108.052398),
    ]:
        assert report[key]["count"] == count
        assert report[key]["ms"] == ms
        assert report[key]["pct"] == pytest.approx(100 * ms / 1102.366797)
    copies = [r for r in capture["launches"] if r[0] > 1 and r[2] == "self_attn"
              and capture["specs"][r[3]]["op"] == "aten::copy_"]
    assert len(copies) == 2 * 23 * 28
    assert all("direct_copy_kernel_cuda" in capture["specs"][r[3]]["name"] for r in copies)
    slowest = max(copies, key=lambda r: r[7])
    assert (slowest[0], slowest[1], slowest[7]) == (2, 5, 535385)
    assert capture["specs"][slowest[3]]["shapes"] == [[4, 2, 6, 4097, 128]] * 2


@pytest.mark.parametrize("change", [
    dict(cache=False), dict(revision="other"), dict(inputTokens=172), dict(layers=27),
    dict(sameTokens=False), dict(outputTokens=23), dict(unmapped=1),
])
def test_requires_matching_cached_capture(capture, change):
    with pytest.raises(ValueError):
        replay.summarize({**capture, **change})


@pytest.mark.parametrize("op", ["aten::copy_", "aten::cat", "aten::_efficient_attention_forward"])
def test_requires_recorded_attention_shapes(capture, op):
    specs = list(capture["specs"])
    index = next(r[3] for r in capture["launches"] if r[0] == 2 and r[2] == "self_attn" and specs[r[3]]["op"] == op)
    specs[index] = dict(specs[index], shapes=[])
    with pytest.raises(ValueError, match="shapes"):
        replay.summarize(dict(capture, specs=specs))


def test_rejects_missing_launch_or_duplicate_layer(capture):
    launches = list(capture["launches"])
    with pytest.raises(ValueError, match="coverage"):
        replay.summarize(dict(capture, launches=launches[:-1]))
    index = next(i for i, r in enumerate(launches) if r[:3] == [2, 1, "self_attn"]
                 and capture["specs"][r[3]]["op"] == "aten::copy_")
    launches[index] = [2, 2, *launches[index][2:]]
    with pytest.raises(ValueError, match="coverage"):
        replay.summarize(dict(capture, launches=launches))


@pytest.fixture
def sweep_record():
    data = gzip.decompress(replay.SWEEP.read_bytes())
    assert hashlib.sha256(data).hexdigest() == "f865890110e8357bc6231a373623d84c87e302db76301196f2f674cb50a459e2"
    return json.loads(data)


def test_sweep_design(sweep_record, capture):
    for key in ("model", "revision", "gpu", "torch", "cuda", "framework"):
        assert sweep_record[key] == capture[key]
    assert sweep_record["useCache"] is True
    report = replay.sweep()
    assert report == replay.summarize_sweep(sweep_record)
    assert (report["pairs"], report["sequences"], report["totalIds"]) == (60, 96, 2304)
    assert report["decodeWins"] == report["elapsedWins"] == report["matchingPairs"] == 60
    assert report["matchingSequences"] == 96 and report["matchingIds"] == 2304
    assert not report["mismatches"] and not report["profileMismatches"]
    assert [round(g["decodeReductionPct"], 2) for g in report["groups"]] == [5.11, 4.81, 4.88, 5.45, 10.95, 44.50]
    assert [round(g["elapsedReductionPct"], 2) for g in report["groups"]] == [4.90, 4.80, 4.19, 2.32, 5.28, 13.80]
    assert [(g["inputTokens"], g["batch"]) for g in report["groups"]] == [
        (n, b) for n in (128, 1024, 4096) for b in (1, 4)
    ]
    for row in report["groups"]:
        runs = [r for r in sweep_record["runs"] if (r["inputTokens"], r["batch"]) == (row["inputTokens"], row["batch"])]
        cases = {r["case"] for r in runs}
        assert row["cases"] == len(cases) == (4 if row["batch"] == 1 else 1)
        assert row["pairs"] == len(cases) * 4
        assert row["sequences"] == 16
        assert row["totalIds"] == 384
        for case in cases:
            arms = [r["arm"] for r in runs if r["case"] == case]
            assert sorted(arms[::2]) == ["grouped", "grouped", "stock", "stock"]
            assert all(a != b for a, b in zip(arms[::2], arms[1::2], strict=True))
        for phase in ("decode", "elapsed"):
            assert sum(row[phase + label] for label in ("Wins", "Losses", "Ties")) == row["pairs"]
        assert [s["token"] for s in row["samples"]] == [2, 12, 24]
        for sample in row["samples"]:
            assert sample["stock"]["copy5d"]["count"] == 56 and sample["grouped"]["copy5d"]["count"] == 0
            assert sample["stock"]["copy4d"]["count"] == 0 and sample["grouped"]["copy4d"]["count"] == 28
            for arm, heads in (("stock", 12), ("grouped", 2)):
                attention = sample[arm]["attention"]
                assert attention["count"] == 28 and attention["ms"] > 0
                assert attention["kvShape"] == [row["batch"], row["inputTokens"] + sample["token"] - 1, heads, 128]


def test_long_batch_timings_and_sample():
    row = replay.sweep()["groups"][-1]
    for arm, ttft, decode, gap, elapsed, rate in [
        ("stock", 2726.08, 1231.75, 53.55, 3957.83, 24.26),
        ("grouped", 2727.95, 682.76, 29.69, 3411.54, 28.14),
    ]:
        assert [round(row[arm][key], 2) for key in ("firstTokenMs", "decodeMs", "interTokenMs",
                                                   "elapsedMs", "outputTokensPerSecond")] == [ttft, decode, gap, elapsed, rate]
    sample = row["samples"][1]
    assert sample["token"] == 12
    assert sample["stock"]["copy5d"] == dict(shape=[4, 2, 6, 4107, 128], count=56, ms=18.01167)
    assert sample["grouped"]["copy4d"] == dict(shape=[4, 2, 6, 128], count=28, ms=0.091582)
    assert sample["stock"]["attention"]["ms"] == 11.952756
    assert sample["grouped"]["attention"]["ms"] == 6.713933


def test_prompt_level_median_of_paired_reductions(sweep_record):
    # The median of case medians differs from pooling all sixteen reductions.
    target = {"routing": [1, 2, 3, 4], "retries": [0, 0, 8, 8],
              "latency": [1, 1, 17, 17], "deploy": [0, 0, 30, 30]}
    for row in sweep_record["runs"]:
        if row["batch"] == 1 and row["inputTokens"] == 128:
            saving = target[row["case"]][row["trial"] - 1] if row["arm"] == "grouped" else 0
            row["arrivalsMs"] = [100 + t * (100 - saving) for t in range(24)]
    group = replay.summarize_sweep(sweep_record)["groups"][0]
    assert group["decodeReductionPct"] == pytest.approx(6.5)
    assert group["stock"]["decodeMs"] == 2300
    assert group["grouped"]["decodeMs"] == pytest.approx(23 * 93.5)
    assert group["decodeWins"] == 12 and group["decodeTies"] == 4
    assert median(x for values in target.values() for x in values) != 6.5


def test_sweep_preserves_differing_outputs(sweep_record):
    # Make exactly one timed pair differ in one batch column and two token positions.
    for row in sweep_record["runs"] + sweep_record["profiles"]:
        row["tokens"] = [[1] * row["batch"] for _ in range(24)]
    before = replay.summarize_sweep(sweep_record)
    run = next(r for r in sweep_record["runs"] if r["batch"] == 4 and r["arm"] == "grouped")
    run["tokens"][5][2] = run["tokens"][18][2] = 2
    sweep_record["profiles"][1]["tokens"][3][0] = 7
    after = replay.summarize_sweep(sweep_record)
    assert after["matchingSequences"] == 95 and after["matchingPairs"] == 59 and after["matchingIds"] == 2302
    assert len(after["profileMismatches"]) == 1
    assert after["mismatches"] == [dict(inputTokens=run["inputTokens"], case="latency", batch=4,
                                        trial=run["trial"], changedIds=2, firstToken=6, stockId=1, groupedId=2)]
    for a, b in zip(before["groups"], after["groups"], strict=True):
        for key in ("pairs", "stock", "grouped", "decodeReductionPct", "elapsedReductionPct"):
            assert a[key] == b[key]


@pytest.mark.parametrize("fault", ["stack", "cache", "order", "missing", "width", "clock", "token", "arm", "op", "shape", "copy"])
def test_rejects_corrupted_sweep(sweep_record, fault):
    runs, profiles = sweep_record["runs"], sweep_record["profiles"]
    sample = profiles[-1]["samples"][1]
    if fault == "stack":
        sweep_record["gpu"] = "other"
    elif fault == "cache":
        sweep_record["useCache"] = False
    elif fault == "order":
        runs[2], runs[3] = runs[3], runs[2]
    elif fault == "missing":
        runs.pop()
    elif fault == "width":
        runs[-1]["tokens"][0].append(1)
    elif fault == "clock":
        runs[-1]["arrivalsMs"][-1] = 0
    elif fault == "token":
        sample["token"] += 1
    elif fault == "arm":
        profiles[0]["arm"] = "grouped"
    elif fault == "op":
        sample["kernels"].remove(next(r for r in sample["kernels"] if r[0] == "aten::_efficient_attention_forward"))
    elif fault == "copy":
        sample["kernels"].remove(next(r for r in sample["kernels"] if r[0] == "aten::copy_"))
    elif fault == "shape":
        sample["kernels"][0][1][0][-1] += 1
    with pytest.raises(ValueError):
        replay.summarize_sweep(sweep_record)


def test_sweep_cli_exposes_only_cached_comparisons(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["replay.py", "--json"])
    replay.main()
    data = json.loads(capsys.readouterr().out)
    assert data["kineto"] == replay.load()
    assert data["kineto"]["copy"]["count"] == 1288
    assert data["sweep"] == replay.sweep()
    monkeypatch.setattr("sys.argv", ["replay.py"])
    replay.main()
    text = capsys.readouterr().out
    assert "batch of four 4,096-token inputs" in text
    assert "1,288" in text and "Grouped decode wins" in text
    assert "1x2x6x1035x128" in text and "4x2x6x4119x128" in text
