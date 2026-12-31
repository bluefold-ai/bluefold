"""Regression checks for cost-aware CLI routing, using recorded outputs only."""

import json
import re
from collections import Counter
from pathlib import Path

from yoomi import api

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


def test_cascade_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import cost_route as study

    train, rows = study.dataset()
    fresh = json.loads((study.DATA / "fresh.json").read_text())
    assert Counter(y for _, y in fresh) == {r["expected"]: 3 for r in rows}
    prompts = [q for q, _ in train + fresh] + [r["prompt"] for r in rows]
    assert len({re.sub(r"\W", "", q.casefold()) for q in prompts}) == 612
    project = tmp_path / "cascade"
    result = study.verify(project)
    assert result == json.loads((study.DATA / "report.json").read_text())
    assert result["decision"] == "blocked"
    assert (result["previous_calls"], result["candidate_calls"]) == (146, 78)
    assert (result["fresh"]["before"], result["fresh"]["after"]) == (68, 66)
    assert len(result["fresh"]["regressed"]) == 4
    assert not api.regression_memory(project, "pair-312", ["refit-312"])["unresolved"]
    assert (
        len(api.regression_memory(project, "pair-312", ["first-qwen2"])["unresolved"])
        == 5
    )
    queue = [
        json.loads(line) for line in (project / "next.jsonl").read_text().splitlines()
    ]
    assert len({r["id"] for r in queue}) == 384
    assert all(set(r) == {"id", "prompt"} for r in queue)
    assert [r["id"] for r in queue[:6]] == result["next_failures"]
    assert [r["id"] for r in queue[:4]] == result["fresh"]["regressed"]
