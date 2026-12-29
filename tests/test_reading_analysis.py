"""The proposed setting is derived locally. Private code, data and snippets stay out of the projection."""

import json
import os

import pytest

from bluefold import api
from bluefold.engine import Problem

from .test_benchmarks import config as config
from .test_benchmarks import server as server
from .test_reading_inference import baseline as baseline
from .test_reading_training import source as source
from .test_training_comparison import ONE


@pytest.fixture
def agent(place):
    api.example_traces(place)
    case, = api.reading_retry_options(place)
    return dict(project=place, lane="agent", baseline=case["id"], value=0)


def test_projection_without_source_never_invents_a_retry_limit(agent):
    result = api.reading_analysis(**agent)
    assert result["before"] is None and result["estimatedUsd"] is None
    assert "+max_retries = 0" in result["diff"] and "8 workflow calls" in result["work"]
    assert "RF-0" not in json.dumps(result)
    for invalid in (dict(value=True), dict(value=4), dict(lane=["agent"]), dict(baseline=None)):
        with pytest.raises(Problem):
            api.reading_analysis(**dict(agent, **invalid))


@pytest.mark.skipif(os.name == "nt", reason="Source folders are supported in WSL 2")
@pytest.mark.parametrize(("filename", "text", "status"), [
    ("settings.py", 'raise RuntimeError("PRIVATE")\nMAX_RETRIES: int = 2 # PRIVATE', "found"),
    ("settings.py", 'max_retries = int("PRIVATE")', "unsupported"),
    ("settings.py", 'max_retries = 2\nretry_limit = 1', "ambiguous"),
    ("settings.py", '"""\nmax_retries = 2\n"""', "missing"),
    ("settings.py", 'max_retries = True', "unsupported"),
    ("settings.json", '{"auth":"PRIVATE", "agent":{"maxRetries":2}}', "found"),
    ("settings.json", '{"maxRetries":1,"maxRetries":2}', "unsupported"),
    ("settings.yaml", 'api_key: PRIVATE\nagent:\n  retry_limit: 0', "same"),
    ("settings.yml", 'retry_limit: 2\ncommand: !!python/object:PRIVATE {}', "unsupported"),
    ("settings.yml", 'retry_limit: 2\nconfig: &config [*config]', "unsupported"),
    ("settings.toml", '[agent]\nlimit_retries = 2\nsecret = "PRIVATE"', "found"),
])
def test_explicit_local_file_inspection_is_bounded_and_redacted(place, agent, filename, text, status):
    root = place / "source"
    root.mkdir()
    selected = root / filename
    selected.write_text(text)
    report = api.reading_analysis(**agent, root=str(root), path=filename)
    assert report["file"]["status"] == status
    assert "PRIVATE" not in json.dumps(report) and filename not in json.dumps(report)
    assert selected.read_text() == text
    if status == "found":
        assert report["file"]["current"] == 2
        assert " = 2\n+" in report["file"]["diff"] and report["file"]["diff"].endswith(" = 0")
    else:
        assert not report["file"].get("diff")


@pytest.mark.skipif(os.name == "nt", reason="Source folders are supported in WSL 2")
def test_boundaries_reject_links_hidden_files_and_outside_paths(agent, place):
    root = place / "source"
    root.mkdir()
    target = place / "config.py"
    target.write_text("max_retries = 2")
    (root / "linked.py").symlink_to(target)
    (root / "nested").symlink_to(place, target_is_directory=True)
    for name in (".config.py", "credentials.json", "config.sh"):
        (root / name).write_text("max_retries = 2")
    for name in ("linked.py", "nested/config.py", "../config.py", ".config.py", "credentials.json", "config.sh", None):
        with pytest.raises(Problem):
            api.reading_analysis(**agent, root=str(root), path=name)


@pytest.mark.skipif(os.name == "nt", reason="Benchmarks use WSL 2")
def test_inference_estimates_include_warmups_and_exclude_prompt_details(place, baseline, server):
    option = dict(project=place, lane="inference", baseline=baseline, value=4)
    report = api.reading_analysis(**option)
    assert (report["before"], report["after"]) == (2, 4)
    assert report["estimatedUsd"] == pytest.approx(10 * (10 + 2 * 2) / 1_000_000)
    assert report["outputUsd"] == pytest.approx(10 * 32 * 2 / 1_000_000)
    assert "PRIVATE_" not in json.dumps(report) and "10 requests" in report["work"]
    for value in (2, 5, True):
        with pytest.raises(Problem):
            api.reading_analysis(**dict(option, value=value))
    assert server.calls == []


@pytest.mark.skipif(os.name == "nt", reason="Training runs use WSL 2")
def test_training_uses_observed_duration_and_flags_a_different_configuration(source):
    args = dict(project=source.root, lane="training", baseline=ONE, value=5)
    unknown = api.reading_analysis(**args)
    assert unknown["estimatedUsd"] is None and unknown["estimatedSeconds"] is None
    assert "-maxSteps = 10\n+maxSteps = 5" in unknown["diff"]
    assert unknown["work"].startswith("Up to 5 steps (")
    assert api.reading_analysis(**dict(args, value=1))["work"].startswith("Up to 1 step (")
    p = source.folder(ONE) / "status.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), startedAt="2026-01-01T00:00:00Z", endedAt="2026-01-01T00:01:00Z")))
    root = source.root / "source"
    root.mkdir()
    (root / "training.toml").write_text("max_steps = 20")
    report = api.reading_analysis(**args, root=str(root), path="training.toml")
    assert report["estimatedSeconds"] == 30 and report["file"]["status"] == "different"
    assert "private" not in json.dumps(report) and not source.used()
    assert len(source.runs()) == 1
    with pytest.raises(Problem):
        api.reading_analysis(**dict(args, value=10))
