"""The routing RPC replays local predictions and keeps validation out of selection."""

import json

import pytest

from bluefold import api, server


def _sample():
    return json.loads(api.route_example()["data"])


def test_routing_example_runs_locally_with_half_the_calls(place):
    assert {"route_example", "run_routing"} <= server.CALLS
    before = set(place.rglob("*"))
    request = api.route_example()
    report = api.run_routing(**request)
    assert report == api.run_routing(request["data"])
    assert report["example"] and report["decision"] == "review"
    assert report["maxCallPct"] == request["maxCallPct"] == 50
    assert report["policy"]["tests"] == [{"signal": "margin", "op": "<=", "threshold": 0.5}]
    assert [(p["calls"], p["correct"]) for p in report["frontier"]] == [(0, 5), (4, 8)]
    for split, total, fast, rerank, fixed in [
        ("development", 8, 5, 6, ["d1", "d3", "d5"]),
        ("validation", 4, 2, 3, ["v1", "v3"]),
    ]:
        stage = report[split]
        assert stage["fastCorrect"] == fast and stage["rerankCorrect"] == rerank
        assert stage["total"] == stage["correct"] == total
        assert stage["calls"] * 2 == total
        assert stage["cost"] == pytest.approx(0.01 * total)
        assert stage["fullCost"] == pytest.approx(0.02 * total)
        assert stage["fixed"] == fixed
        assert not stage["regressed"] and not stage["requiredFailed"]
    assert "My account is locked" not in json.dumps(report)
    assert set(place.rglob("*")) == before


def test_validation_can_block_but_cannot_select_a_different_policy():
    data = _sample()
    dev = api.run_routing(json.dumps({"development": data["development"]}))
    assert dev["decision"] == "needs_validation" and dev["validation"] is None
    assert not dev["example"] and dev["policy"] is None
    data["validation"][0]["reranked"] = "orders"
    blocked = api.run_routing(json.dumps(data))
    assert blocked["decision"] == "blocked" and blocked["policy"] is None
    assert blocked["validation"]["requiredFailed"] == ["v1"]
    for field in ("rules", "development", "frontier"):
        assert blocked[field] == dev[field]


def test_combined_limit_and_lazy_validation():
    data = _sample()
    data["validation"] = [None] * (5000 - len(data["development"]))
    report = api.run_routing(json.dumps(data), maxCallPct=0)
    assert report["decision"] == "keep_baseline" and report["validation"] is None
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(data))
    data["validation"].append(None)
    with pytest.raises(api.Problem, match="5,000"):
        api.run_routing(json.dumps(data), maxCallPct=0)


@pytest.mark.parametrize("field", ["id", "input"])
def test_validation_rejects_overlap_with_development(field):
    data = _sample()
    data["validation"][0][field] = data["development"][0][field]
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(data))


@pytest.mark.parametrize("limit", [True, None, -1, 101, 12.5, "50"])
def test_invalid_call_limit(limit):
    with pytest.raises(api.Problem):
        api.run_routing(api.route_example()["data"], maxCallPct=limit)


@pytest.mark.parametrize("changes", [
    {"project": "/tmp/unexpected"}, {"example": 1}, {"development": []},
    {"development": {}}, {"validation": None}, {"validation": "held-out"},
])
def test_invalid_routing_fields(changes):
    with pytest.raises(api.Problem):
        api.run_routing(json.dumps(_sample() | changes))


@pytest.mark.parametrize("data", [{}, "[]", "{", "{}"])
def test_invalid_routing_json(data):
    with pytest.raises(api.Problem):
        api.run_routing(data)


def test_duplicate_keys_nonfinite_inputs_and_utf8_byte_limit():
    sample = _sample()
    sample["development"][0]["input"] = "Réinitialiser"
    data = json.dumps(sample, ensure_ascii=False)
    with pytest.raises(api.Problem, match="only once"):
        api.run_routing(data[:-1] + ', "example": true}')
    with pytest.raises(api.Problem, match="finite"):
        api.run_routing(data.replace('"Réinitialiser"', "1e400"))
    at_limit = data + " " * (4 * 1024**2 - len(data.encode()))
    assert api.run_routing(at_limit)["decision"] == "review"
    with pytest.raises(api.Problem, match="4 MiB"):
        api.run_routing(at_limit + " ")
