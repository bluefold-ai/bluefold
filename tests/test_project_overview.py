"""Source trees, saved reports and the optional agent request have different visibility."""

import json
from pathlib import Path

import pytest

from bluefold import agents, platforms, projects
from bluefold import project_overview as api
from bluefold.engine import Problem


@pytest.fixture
def source(place, monkeypatch):
    monkeypatch.setattr(projects, "place", lambda: place / "Yoomi")
    root = place / "Client-Pipeline"
    root.mkdir()
    (root / "internal.py").write_text('import langgraph\nraise RuntimeError("RAW_SOURCE")')
    (root / "deploy.sh").write_text("vllm serve my-org/Qwen3-8B --dtype bfloat16 --api-key PRIVATE_VALUE")
    (root / "trainer_state.json").write_text('{"log_history": ["LOG_RECORD"]}')
    (root / ".env").write_text("API_KEY=PRIVATE_VALUE")
    return dict(kind="local", path=str(root.resolve()))


def test_local_import_is_read_only_and_reopen_uses_the_last_report(source):
    root = Path(source["path"])
    before = {p: p.read_bytes() for p in root.iterdir()}
    preview = api.project_import_preview(source)
    assert preview["source"] == source and preview["destination"] == source["path"]
    assert not projects.known()
    report = api.import_project(source)
    assert {p: p.read_bytes() for p in root.iterdir()} == before
    assert report["source"] == source
    assert report["project"] == str(projects.place() / root.name)
    assert report["project"] in projects.known()
    assert report["trainingPath"] == str(root / "trainer_state.json")
    assert report["areas"] == ["agent", "inference", "training"]
    assert report["scanned"] == 3
    assert all(marker not in json.dumps(report) for marker in ("RAW_SOURCE", "LOG_RECORD", "PRIVATE_VALUE", "my-org"))
    (root / "internal.py").unlink()
    assert api.project_overview(report["project"]) == report
    refreshed = api.import_project(source)
    assert refreshed["project"] == report["project"]
    assert refreshed["areas"] == ["inference", "training"]
    assert api.project_overview(report["project"]) == refreshed
    root.rename(root.with_name("offline"))
    assert api.project_overview(report["project"]) == refreshed


def test_unrelated_same_name_sources_do_not_overwrite_existing_results(source, place):
    root = Path(source["path"])
    existing = projects.place() / root.name
    existing.mkdir(parents=True)
    (existing / "notes.txt").write_text("retain")
    first = api.import_project(source)
    second_root = place / "other" / root.name
    second_root.mkdir(parents=True)
    second = api.import_project(dict(kind="local", path=str(second_root)))
    assert len({str(existing), first["project"], second["project"]}) == 3
    assert (existing / "notes.txt").read_text() == "retain"
    assert api.project_overview(str(existing)) is None
    assert api.project_overview(first["project"]) == first
    assert second["scanned"] == 0


def test_validation_before_import_or_review(source, place):
    bad = [None, {}, {"kind": "unsupported"}, {"kind": "local"}, dict(source, path=False),
           dict(source, path="relative/path"), dict(source, path=str(place)), dict(source, path=str(place / "home")),
           dict(source, path=source["path"] + "/internal.py"), dict(source, path=source["path"] + "/../")]
    for item in bad:
        with pytest.raises(Problem):
            api.import_project(item)
    assert not projects.known()
    with pytest.raises(Problem) as err:
        api.project_review_preview(str(place / "missing"))
    assert err.value.code == "not_ready"


@pytest.mark.skipif(platforms.WINDOWS, reason="Local agent requests use POSIX or WSL")
def test_review_sends_only_the_approved_redacted_summary(source, monkeypatch):
    report = api.import_project(source)
    project = report["project"]
    packet = api.project_review_preview(project)
    message = packet["message"]
    for marker in (project, source["path"], "Client-Pipeline", "internal.py", "deploy.sh",
                   "trainer_state.json", "RAW_SOURCE", "LOG_RECORD", "PRIVATE_VALUE", "my-org"):
        assert marker not in message
    assert "LangGraph" in message and "vLLM" in message and "bfloat16" in message
    calls = []
    result = dict(observation="A launcher specifies bfloat16.", experiment="Replay ten prompts.", verification="Measure latency.")

    def ask(agent, prompt, schema, **options):
        calls.append((agent, prompt))
        assert options["use"] == "analysis" and options["model"] == "test-model"
        assert project in options["keep_out"] and source["path"] in options["keep_out"]
        assert set(schema["properties"]) == result.keys()
        return {"answer": result}

    monkeypatch.setattr(agents, "ask", ask)
    request = dict(project=project, stamp=packet["stamp"], preview=message, agent="planner", model="test-model", approved=True)
    for change, code in [
        ({"approved": False}, "needs_permission"), ({"approved": 1}, "needs_permission"),
        ({"preview": message + " "}, "not_ready"), ({"stamp": "stale"}, "not_ready"), ({"agent": ""}, "bad_input"),
    ]:
        with pytest.raises(Problem) as err:
            api.review_project(**dict(request, **change))
        assert err.value.code == code
    assert not calls
    assert api.review_project(**request) == result
    assert calls == [("planner", message)]
    (Path(source["path"]) / "deploy.sh").unlink()
    api.import_project(source)
    with pytest.raises(Problem) as err:
        api.review_project(**request)
    assert err.value.code == "not_ready" and len(calls) == 1


def test_web_project_review_shares_structure_without_private_names(place, source):
    root = place / "Client-Shop"
    files = {
        "package.json": """{"name": "client-shop", "main": "acme-core/server.js", "scripts": {"start": "node acme-core/server.js --client-flag"},
                        "dependencies": {"express": "4", "@client-corp/billing": "1", "sqlite3": "5"}}""",
        "acme-core/server.js": "const express = require('express')\nconst orders = require('./routes/orders-acme')\nconst db = require('./db/ledger')\n",
        "acme-core/routes/orders-acme.js": "const { chargeAcme } = require('../db/ledger')\nfunction invoiceAcme() { chargeAcme() }\ninvoiceAcme()\n",
        "acme-core/db/ledger.js": "const sqlite3 = require('sqlite3')\nfunction chargeAcme() {}\n" + "// padding\n" * 500,
        "check-ledger.js": "const { chargeAcme } = require('./acme-core/db/ledger')\nchargeAcme()\n",
        "tests/orders.test.js": "PRIVATE_TEST",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    report = api.import_project(dict(kind="local", path=str(root.resolve())))
    assert report["stack"] == ["Express", "SQLite"] and not report["areas"]
    message = api.project_review_preview(report["project"])["message"]
    for private in ("Client", "client", "acme", "Acme", "orders", "ledger", "billing", "chargeAcme", ".js", "/", "PRIVATE_TEST"):
        assert private not in message, private
    # The window puts names back by position, so the number has to match the saved report.
    number = {m["path"]: f"file-{i}" for i, m in enumerate(report["modules"], 1)}
    hub, entry = number["acme-core/db/ledger.js"], number["acme-core/server.js"]
    assert f"- {hub} · database · 502 lines · imported by 3 files (" in message
    assert f"- {entry} · other · entry point · 3 lines · imports 2 files\n" in message
    assert f"- Longest files · {hub} (502 lines)" in message and "- Stack · Express, SQLite" in message
    assert f"{entry} → " in message and "Not scanned · test folders" in message
    assert message.index("Project\n") < message.index("Review the project, not the scan")
    focused = api.project_review_preview(report["project"], component=next(
        n["id"] for n in report["nodes"] if n["files"] == ["acme-core/routes/orders-acme.js"]))["message"]
    assert f"Focus on component {number['acme-core/routes/orders-acme.js']}." in focused and "acme" not in focused.lower()


def test_review_counts_are_bounds_when_the_scan_kept_only_part(source):
    (Path(source["path"]) / "busy.py").write_text("import langgraph\n" + "def step(): helper()\ndef helper(): step()\n" * 90)
    report = api.import_project(source)
    assert len(next(m for m in report["modules"] if m["path"] == "busy.py")["events"]) == 64
    message = api.project_review_preview(report["project"], component=next(
        n["id"] for n in report["nodes"] if n["files"] == ["busy.py"]))["message"]
    assert " · at least " in message
    old = dict(report, modules=[])
    with pytest.raises(Problem, match="Rescan"):
        api._packet(old)


def test_component_review_binds_selection_and_omits_symbol_names(source, monkeypatch):
    (Path(source["path"]) / "internal.py").write_text(
        'from langgraph.graph import StateGraph, START\n'
        'def classify_ticket(state): return state\n'
        'g = StateGraph(dict)\ng.add_node(classify_ticket)\ng.add_edge(START, "classify_ticket")\n')
    report = api.import_project(source)
    folder = report["project"]
    module = next(m for m in report["modules"] if m["path"] == "internal.py")
    assert any(e.get("toName") == "classify_ticket" and e["line"] == 5 for e in module["events"])
    packet = api.project_review_preview(folder, component="agent-langgraph")
    assert "Focus on component" in packet["message"] and "flow · step" in packet["message"]
    assert all(value not in packet["message"] for value in ("classify_ticket", "internal.py", source["path"]))
    with pytest.raises(Problem, match="Select a component"):
        api.project_review_preview(folder, component="missing")
    if platforms.WINDOWS:
        return
    response = dict(observation="A graph is declared.", experiment="Trace the first step.", verification="Compare the path.")
    monkeypatch.setattr(agents, "ask", lambda *args, **kwargs: dict(answer=response))
    request = dict(project=folder, stamp=packet["stamp"], preview=packet["message"], approved=True, agent="planner")
    with pytest.raises(Problem, match="changed"):
        api.review_project(**request, component="inference-vllm")
    with pytest.raises(Problem, match="changed"):
        api.review_project(**request)
    assert api.review_project(**request, component="agent-langgraph") == response


def test_reader_opens_only_eligible_scanned_source_without_saving_it(source):
    root = Path(source["path"])
    # Scans include extensionless build files and files larger than the agent attachment limit.
    (root / "Dockerfile").write_text("FROM scratch\n")
    (root / "long.sh").write_text("# comment\n" * 15000)
    (root / "empty.py").write_text("")
    (root / "training.jsonl").write_text("never read")
    report = api.import_project(source)
    project = report["project"]
    (root / "new.py").write_text("not scanned")
    for path in ["Dockerfile", "internal.py", "long.sh", "empty.py"]:
        assert api.project_file(project, path, "") == {"content": (root / path).read_text()}
    assert api.project_overview(project) == report
    assert "RAW_SOURCE" not in api._record(project).read_text()
    for path in (None, "", "../internal.py", str(root / "internal.py"), "new.py", ".env",
                 "trainer_state.json", "training.jsonl", "internal.py/../internal.py", "internal.py\\test"):
        with pytest.raises(Problem):
            api.project_file(project, path, "")
    with pytest.raises(Problem):
        api.project_file(project, "internal.py", "other-scan")
    with pytest.raises(Problem):
        api.project_file("missing", "internal.py", "")


def test_reader_rechecks_disk_after_import(source):
    path = Path(source["path"]) / "internal.py"
    project = api.import_project(source)["project"]
    path.write_text("print('new')\n")
    assert api.project_file(project, path.name, "")["content"] == "print('new')\n"
    for text in ["a" * (256 * 1024 + 1), "\x00binary", "hidden\u202econtrol"]:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(Problem):
            api.project_file(project, path.name, "")
    path.unlink()
    with pytest.raises(Problem):
        api.project_file(project, path.name, "")
    if not platforms.WINDOWS:
        path.symlink_to(path.parent / ".env")
        with pytest.raises(Problem):
            api.project_file(project, path.name, "")
