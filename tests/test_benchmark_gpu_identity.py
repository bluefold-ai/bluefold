"""Only a reviewed, complete, single-device observation may match a monitored GPU."""

import io
import json
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from bluefold import (
    api,
    benchmark_gpu,
    benchmarks,
    gpu_experiment,
    platforms,
    traces,
)
from bluefold.engine import Problem
from bluefold.engine.files import digest

from .test_benchmarks import Chat, config, finished, server, start, suite  # noqa: F401 - shared loopback fixtures

A = "GPU-00000000-aaaa-1234-ffff-987654321abc"
B = "GPU-00000000-bbbb-1234-ffff-987654321abc"
REF = digest(A.lower())
ROW = "0, Device, 30, 8192, 60, 42, 100, N/A, 1450, "


def sample(data):
    child = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO((data + "\n\n").encode()))
    return benchmark_gpu._sample(child, identify=True)


def test_reference_is_case_insensitive_and_never_exposes_device_ids():
    assert benchmark_gpu.reference(A.upper()) == REF
    assert benchmark_gpu.reference(B) != REF
    for invalid in ("", None, 33, "MIG-" + A, "GPU-1234", A + "x"):
        assert benchmark_gpu.reference(invalid) is None
    for invalid in [ROW + "N/A", ROW[:-2], ROW + A + "\n1" + ROW[1:] + A.upper(),
                    ROW.replace("Device", A) + B, ROW.replace("Device", "MIG Device") + A]:
        with pytest.raises(ValueError):
            sample(invalid)
    monitor = benchmark_gpu._Monitor("ssh", True, identify=True)
    monitor.record(1, sample(ROW + A))
    monitor.record(1, sample(ROW + A.upper()))
    assert monitor.summary(1)["devices"][0]["reference"] == REF
    assert monitor.summary(1)["devices"][0]["smClockMHz"] == dict(count=2, mean=1450, peak=1450)
    assert A.lower() not in json.dumps(monitor.summary(1)).lower()
    with pytest.raises(ValueError, match="inventory"):
        monitor.record(1, sample(ROW + B))


def test_gpu_reference_requires_explicit_sampling():
    base = dict(before={}, after={}, gpuReference=REF)
    settings = dict(levels=[1, 2], gpu=True)
    for options in [base, dict(base, optimization=dict(settings, gpu=False)),
                    *(dict(base, optimization=settings, gpuReference=v) for v in (None, A, REF.upper(), "g"*64, True))]:
        with pytest.raises(Problem, match="sampling"):
            benchmarks._settings(options)
    assert benchmarks._settings(dict(base, optimization=settings))["gpuReference"] == REF


def test_every_paired_point_requires_a_single_consistent_device():
    monitor = benchmark_gpu._Monitor("local", True, identify=True)
    monitor.record(1, sample(ROW + A))
    levels = [dict(level=n, summary={k: dict(gpu=monitor.summary(1)) for k in ("before", "after")}) for n in (1, 2, 4)]
    record = dict(optimization=dict(levels=levels))
    assert gpu_experiment.hardware(record, record, REF)["status"] == "matched"
    for run in range(2):
        for level, side in [(i, k) for i in range(3) for k in ("before", "after")]:
            pair = [deepcopy(record), deepcopy(record)]
            point = pair[run]["optimization"]["levels"][level]["summary"][side]
            valid = point["gpu"]
            card = valid["devices"][0]
            point["gpu"] = dict(valid, devices=[dict(card, reference=benchmark_gpu.reference(B))])
            assert gpu_experiment.hardware(*pair, REF)["status"] == "changed"
            for missing in (None, {}, dict(valid, samples=0), dict(valid, identityComplete=False), dict(valid, devices=[]),
                            dict(valid, devices=[card, card]), dict(valid, devices=[dict(card, samples=2)]),
                            dict(valid, devices=[dict(card, reference=A)])):
                point["gpu"] = missing
                assert gpu_experiment.hardware(*pair, REF)["status"] == "inconclusive"


@pytest.mark.skipif(platforms.WINDOWS, reason="GPU worker requires POSIX")
def test_approved_worker_matches_identity_without_changing_service_verification(place, config, server, monkeypatch):  # noqa: F811
    suite(place, 2)
    config.update(version="suite", gpuReference=REF, optimization=dict(levels=[1, 2], goal="cost", minPassRate=50, gpu=True))
    config["after"].update(target=config["before"]["target"], inputPrice=.5, outputPrice=1)
    executable = place / "nvidia-smi"
    executable.write_text(f'#!/bin/sh\n[ "$1" = "--query-gpu={benchmark_gpu.fields(True)}" ] || exit 1\necho "{ROW}{A}"\n')
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(place))
    original_post = Chat.do_POST

    def wait_for_sampler(self):
        # Allow multiple 200 ms sampling intervals when other workers delay the fake GPU process.
        time.sleep(.65)
        original_post(self)

    monkeypatch.setattr(Chat, "do_POST", wait_for_sampler)
    preview = api.benchmark_preview(place, config)
    assert "uuid" in " ".join(preview["warnings"]) and not server.calls
    with monkeypatch.context() as patch:
        patch.setattr(benchmark_gpu, "_FIELDS", benchmark_gpu.fields(False) + ",driver_version")
        with pytest.raises(Problem, match="changed"):
            api.run_benchmark(place, config, preview["stamp"], approved=True)
    with pytest.raises(Problem, match="changed"):
        api.run_benchmark(place, dict(config, gpuReference=benchmark_gpu.reference(B)), preview["stamp"], approved=True)
    original = finished(place, api.run_benchmark(place, config, preview["stamp"], approved=True)["id"], "done")
    repeat = dict(config, confirmOf=original["id"])
    with pytest.raises(Problem, match="settings changed"):
        api.benchmark_preview(place, dict(repeat, gpuReference=benchmark_gpu.reference(B)))
    saved = finished(place, start(place, repeat), "done")
    assert A not in json.dumps([original, saved]) and REF not in json.dumps(server.calls)
    assert saved["verification"]["status"] == "confirmed"
    assert saved["verification"]["hardware"]["status"] == "matched"
    with traces.store(place, writing=True) as db:
        row = benchmarks.get(db, saved["id"])
        row["optimization"]["levels"][0]["summary"]["after"]["gpu"]["devices"][0]["reference"] = benchmark_gpu.reference(B)
        benchmarks.update(db, row)
    reviewed = api.benchmark_result(place, saved["id"])["verification"]
    assert reviewed["status"] == "confirmed" and reviewed["hardware"]["status"] == "changed"
    api.remove_benchmark(place, original["id"])
    assert api.benchmark_result(place, saved["id"])["verification"]["hardware"]["status"] == "inconclusive"
