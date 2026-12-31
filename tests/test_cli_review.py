"""Check review quality and the unchanged confidence gate on CPU."""

import json
import re
from collections import Counter
from pathlib import Path


def test_review_queue(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
    monkeypatch.syspath_prepend(str(root))
    import review_route as study

    train, rows = study.dataset()
    fresh = study.checked(study.DATA / "fresh.json", study.FRESH)
    assert Counter(y for _, y in fresh) == {r["expected"]: 3 for r in rows}
    prompts = [q for q, _ in train + study.contrast() + fresh] + [
        r["prompt"] for r in rows
    ]
    assert len({re.sub(r"\W", "", q.casefold()) for q in prompts}) == 776
    project = tmp_path / "review"
    report = study.verify(project)
    assert report == json.loads((study.DATA / "report.json").read_text())
    assert report["speed_met"] and report["decision"] == "blocked"
    assert report["calls"] == 47
    result = report["fresh"]
    assert (result["before"], result["after"]) == (68, 70)
    assert result["regressed"] == []
    dev = json.loads((study.DATA / "selection.json").read_text())
    assert dev["development"]["after"] == 456 and len(dev["development"]["fixed"]) == 4
    assert dev["calls"] == 66
    queue = [
        json.loads(line) for line in (project / "next.jsonl").read_text().splitlines()
    ]
    assert len({r["id"] for r in queue}) == 528
    assert all(set(r) == {"id", "prompt"} for r in queue)
    assert [r["id"] for r in queue[:2]] == ["REVIEW-12", "REVIEW-25"]
    runs = json.loads((study.DATA / "measurements.json").read_text())
    assert all(len(r["timing"]["totals_ms"]) == 5 for r in runs.values())
    for i, count in enumerate(runs["prior"]["calls"]):
        if count == 0:
            assert runs["prior"]["answers"][i] == runs["review"]["answers"][i]
