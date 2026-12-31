"""A service import is a single approved observation, never an ongoing monitor."""

import json

import pytest

from bluefold import api, inference_live, projects
from bluefold.engine import Problem

from .test_inference_live import PRIVATE, isolated, server  # noqa: F401


@pytest.fixture(autouse=True)
def location(place, monkeypatch):
    monkeypatch.setattr(projects, "place", lambda: place / "Yoomi")


def test_approved_sample_and_reopen_without_credentials_or_another_read(server):  # noqa: F811
    source = dict(kind="service", target=server.target, gpu=True)
    plan = api.project_import_preview(source)
    assert "nvidia-smi" in plan["operation"] and "/lab/metrics" in plan["operation"]
    assert not server.calls
    with pytest.raises(Problem, match="approve"):
        api.import_project(source, plan["stamp"])
    with pytest.raises(Problem, match="approve"):
        api.import_project(dict(source, gpu=False), plan["stamp"], approved=True)
    assert not server.calls and not projects.known()
    report = api.import_project(source, plan["stamp"], approved=True)
    assert report["areas"] == ["inference"]
    assert report["nodes"][1]["label"] == "vLLM"
    assert report["nodes"][2]["label"] == "NVIDIA H100"
    facts = {item["label"]: item["value"] for item in report["nodes"][2]["facts"]}
    assert float(facts["Free (MiB)"]) == 81920 - 1234
    assert float(facts["SM clock (MHz)"]) == 1455
    assert float(facts["Power (W)"]) == 245.3
    assert "GPU-12345678" not in json.dumps(report)
    assert "8192" in str(report["nodes"][1]["facts"])
    assert report["edges"][-1]["label"] == "visible on host"
    assert not inference_live._sessions
    assert all(auth is None for path, auth in server.calls)
    assert PRIVATE not in json.dumps(report)
    server.calls.clear()
    assert api.project_overview(report["project"]) == report
    assert server.address not in api.project_review_preview(report["project"])["message"]
    assert not server.calls


def test_failed_or_unknown_service_leaves_no_history_or_session(server):  # noqa: F811
    source = dict(kind="service", target=dict(localPort=server.server_port))
    stamp = api.project_import_preview(source)["stamp"]
    with pytest.raises(Problem, match="No supported inference"):
        api.import_project(source, stamp, approved=True)
    assert not projects.known() and not inference_live._sessions
    server.replies["/metrics"] = (200, 'vllm:num_requests_waiting{model_name="sample"} 7\n')
    report = api.import_project(source, stamp, approved=True)
    assert "7" in report["findings"][0]["detail"]
    assert not inference_live._sessions


@pytest.mark.parametrize("target", [None, [], {"localPort": 0}, {"localPort": 8000, "keyEnv": "KEY"},
                                     {"server": ["Lab"]}, {"host": "example.org"}, {"localPort": True}])
def test_unreviewable_targets_are_rejected(target):
    with pytest.raises(Problem):
        api.project_import_preview(dict(kind="service", target=target))
