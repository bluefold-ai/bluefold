"""Exercise the SQLite example end to end, including the external checks supplied to Loopomi."""

import json
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from bluefold import api

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/verified-save/run.py"))


def test_save_reads_committed_state_and_uses_a_fresh_target(tmp_path):
    values = []
    for number, write in enumerate((False, True, True)):
        database = tmp_path / f"{number}.db"
        row = DEMO["attempt"](database, write=write)
        with closing(sqlite3.connect(database)) as db:
            value, = db.execute("SELECT value FROM items").fetchone()
        assert row["response"] == "saved"
        assert row["verdict"] == ("pass" if write else "fail")
        if write:
            assert value.startswith("item-") and value not in json.dumps(row)
        else:
            assert value == "old"
        values.append(value)
    assert values[1] != values[2]


def test_save_keeps_the_same_rule_and_rejects_a_weaker_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "home"))
    project = tmp_path / "save-comparison"
    DEMO["main"]([str(project)])
    assert capsys.readouterr().out.splitlines()[:2] == [
        "committed: fail -> pass, check same, state different, 1 fixed, 0 unknown",
        "reply-only: fail -> pass, check changed, state same, 0 fixed, 1 unknown",
    ]

    # Replay just the exported rows in a new project, after the SQLite fixtures are gone.
    rows = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in project.glob("*.jsonl")}
    assert len({r["state"]["runId"] for r in rows.values()}) == 3
    fresh = tmp_path / "import"
    api.import_agent_run(fresh, "baseline", [rows["baseline"]])
    stamp = api.regression_suite(fresh, "baseline")["stamp"]
    for candidate in ("committed", "reply-only"):
        api.score_traces(fresh, "baseline", candidate, stamp, [rows[candidate]])
        card = api.agent_scorecard(fresh, "baseline", candidate)
        assert card["fixed"] == int(candidate == "committed")
        assert card["checkChanges"] == int(candidate == "reply-only")
        case, = card["rows"]
        assert case["gradeChange"] == "fixed"
        assert case["evidenceReason"] == ("check_changed" if candidate == "reply-only" else None)
        assert case["change"] == ("unknown" if candidate == "reply-only" else "fixed")
        report = api.decision_report(fresh, "baseline", candidate)
        assert report["status"] == "incomplete"
        assert report["evidenceGaps"] == int(candidate == "reply-only")

    with pytest.raises(SystemExit, match="2"):
        DEMO["main"]([str(project)])
    assert len(api.traces(project)) == 3
