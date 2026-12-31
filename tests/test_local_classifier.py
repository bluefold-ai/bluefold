import json

import pytest

from bluefold import home_stream
from bluefold.engine import Problem
from yoomi import api
from yoomi.local_classifier import predict


def suite(place):
    rows = [
        ("a", "train station", "rail", "rail"),
        ("b", "train ticket", "rail", "bus"),
        ("c", "bus station", "bus", "bus"),
        ("d", "bus ticket", "bus", "bus"),
        ("e", "train timetable", "rail", "rail"),
        ("f", "bus timetable", "bus", "bus"),
    ]
    for version, items in [
        ("dev", rows),
        ("test", [("g", "train stop", "rail", "bus")]),
        ("reversed", [("h", "train stop", "bus", "bus")]),
        ("overlap", [("i", "TRAIN station!", "rail", "bus")]),
    ]:
        api.import_agent_run(
            place,
            version,
            [dict(id=n, prompt=q, expected=y, response=a) for n, q, y, a in items],
        )


def test_local_fit_stream_and_validation(place):
    suite(place)
    frames = []
    original = api.traces(place)
    with home_stream.window(frames.append):
        report = api.train_agent_classifier(place, "dev", "test", max_ms=100)
    assert report["decision"] == "review"
    assert report["validation"]["fixed"] == ["g"]
    assert len(report["history"]) == 8 and sum(report["cv"]["sizes"]) == 6
    assert "train ticket" not in json.dumps(frames)
    assert sum("Cross-validation" in f["text"] for f in frames) == 8
    model = json.loads(json.dumps(report))["model"]
    assert predict(model, "train stop") == "rail"
    changed = api.train_agent_classifier(place, "dev", "reversed", max_ms=100)
    assert changed["model"] == model and changed["decision"] == "blocked"
    assert changed["validation"]["regressed"] == ["h"]
    assert api.traces(place) == original


def test_local_fit_guards(place):
    suite(place)
    for options in (
        dict(goal=False),
        dict(trials=9),
        dict(max_ms=0),
        dict(stamp="outdated"),
    ):
        with pytest.raises(Problem):
            api.train_agent_classifier(place, "dev", "test", **options)
    with pytest.raises(Problem, match="separate"):
        api.train_agent_classifier(place, "dev", "overlap")
    report = api.train_agent_classifier(place, "dev", "test", trials=1, max_ms=0.000001)
    assert report["decision"] == "keep_baseline" and report["validation"] is None
