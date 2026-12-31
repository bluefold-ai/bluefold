"""Replay the confidence study without MLX or model downloads."""

import json
import re
from collections import Counter
from pathlib import Path

from yoomi import api


def test_confidence_study(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
    monkeypatch.syspath_prepend(str(root))
    import confidence_route as study

    train, rows = study.dataset()
    fresh = study.checked(study.DATA / "fresh.json", study.FRESH)
    assert Counter(y for _, y in fresh) == {r["expected"]: 3 for r in rows}
    prompts = [q for q, _ in train + fresh] + [r["prompt"] for r in rows]
    assert len({re.sub(r"\W", "", q.casefold()) for q in prompts}) == 684
    project = tmp_path / "confidence"
    report = study.verify(project)
    assert report == json.loads((study.DATA / "report.json").read_text())
    assert report["speed_met"] and report["decision"] == "blocked"
    assert (report["prior_calls"], report["selected_calls"]) == (80, 33)
    result = report["fresh"]
    assert (result["before"], result["after"]) == (67, 68)
    assert result["regressed"] == ["CONF-30"]
    dev = api.regression_memory(project, "cascade-384", ["confidence-qwen3"])
    assert not dev["unresolved"] and len(dev["repaired"]) == 6
    queue = [
        json.loads(line) for line in (project / "next.jsonl").read_text().splitlines()
    ]
    assert len({r["id"] for r in queue}) == 456
    assert all(set(r) == {"id", "prompt"} for r in queue)
    assert [r["id"] for r in queue[:4]] == report["next_failures"]
    runs = json.loads((study.DATA / "measurements.json").read_text())
    assert all(len(r["calls"]) == len(r["answers"]) == 72 for r in runs.values())
    assert all(len(r["timing"]["totals_ms"]) == 5 for r in runs.values())
    assert all(c in (0, 1) for c in runs["selected"]["calls"])
