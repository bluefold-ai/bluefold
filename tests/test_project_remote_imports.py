"""Exercise reviewed external imports through extraction, analysis and persisted reports."""

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

from bluefold import project_overview as api
from bluefold import project_sources as sources
from bluefold.engine import Problem


@pytest.fixture(params=["github", pytest.param("ssh", marks=pytest.mark.skipif(
    sys.platform == "win32", reason="SSH requires POSIX or WSL",
))])
def source(request):
    if request.param == "github":
        return dict(kind="github", repo="https://github.com/owner/pipeline.git/")
    return dict(kind="ssh", computer="lab", path="~/work/pipeline/")


@pytest.fixture
def transport(place, monkeypatch):
    saved = {"lab": {"host": "me@trusted"}}
    requests, roots = [], []
    scan = api.project_scan.scan

    def snapshot(*destination):
        requests.append(destination)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as repo:
            repo.comment = f"{len(requests):040x}".encode()
            repo.writestr("pipeline-HEAD/src/main.py", "import langgraph\nraise RuntimeError('raw-source-marker')")
            repo.writestr("pipeline-HEAD/serve.sh", f"vllm serve Qwen/Qwen3-8B --tensor-parallel-size {len(requests)}")
            repo.writestr("pipeline-HEAD/trainer_state.json", "")
            repo.writestr("pipeline-HEAD/.env", "private-content")
            if len(destination) == 1:
                repo.writestr("pipeline-HEAD/oversize.py", b"x" * (sources._RULES["size"] + 1))
        return buffer.getvalue()

    def observe(root):
        roots.append(root)
        assert not (root / ".env").exists()
        result = scan(root)
        assert result["trainingPath"] == "trainer_state.json"
        return result

    monkeypatch.setattr(api.projects, "place", lambda: place / "Yoomi")
    monkeypatch.setattr(api.computers, "every", lambda: saved)
    monkeypatch.setattr(sources, "_download", snapshot)
    monkeypatch.setattr(sources, "_remote", lambda host, path: (snapshot(host, path), True))
    monkeypatch.setattr(api.project_scan, "scan", observe)
    return requests, roots, saved


def test_preview_and_stale_approval_make_no_external_reads(source, transport):
    requests, roots, saved = transport
    preview = api.project_import_preview(source)
    stamp = preview["stamp"]
    assert api.project_import_preview(preview["source"]) == preview
    for approval in (dict(), dict(approved=True), dict(stamp=stamp), dict(stamp=stamp, approved=1)):
        with pytest.raises(Problem) as failure:
            api.import_project(source, **approval)
        assert failure.value.code == "needs_permission"
    different = dict(source, repo="other/pipeline") if source["kind"] == "github" else dict(source, path="~/new/pipeline")
    with pytest.raises(Problem) as failure:
        api.import_project(different, stamp, approved=True)
    assert failure.value.code == "needs_permission"
    if source["kind"] == "ssh":
        saved["lab"]["host"] = "me@changed"
        with pytest.raises(Problem) as failure:
            api.import_project(source, stamp, approved=True)
        assert failure.value.code == "needs_permission"
    assert not requests and not roots and not api.projects.known()


def test_approved_import_and_reimport_are_isolated_by_source(source, transport):
    requests, roots, saved = transport
    original = api.projects.place() / "pipeline"
    original.mkdir(parents=True)
    (original / "notes.txt").write_text("keep")
    preview = api.project_import_preview(source)
    report = api.import_project(source, preview["stamp"], approved=True)
    if source["kind"] == "github":
        assert requests == [("owner/pipeline",)]
        assert report["revision"] == f"{1:040x}"
        assert report["destination"] == "https://codeload.github.com/owner/pipeline/zip/HEAD"
    else:
        assert requests == [("me@trusted", "~/work/pipeline")]
        assert len(report["revision"]) == 64
        assert report["destination"] == "me@trusted:~/work/pipeline"
    folder = Path(report["project"])
    assert folder.parent == original.parent and folder != original and not list(folder.iterdir())
    assert report["source"] == preview["source"]
    assert report["areas"] == ["agent", "inference", "training"]
    assert report["scanned"] == 3 and report["truncated"]
    assert "trainingPath" not in report and report["edges"]
    assert api.project_overview(str(folder)) == report
    assert len(requests) == len(roots) == 1 and not roots[0].exists()
    for marker in (str(roots[0]), roots[0].name, "private-content", "raw-source-marker"):
        assert marker not in json.dumps(report)
    refreshed = api.import_project(preview["source"], preview["stamp"], approved=True)
    assert refreshed["project"] == report["project"] and refreshed["revision"] != report["revision"]
    assert api.project_overview(str(folder)) == refreshed
    if source["kind"] == "ssh":
        saved["lab"]["host"] = "me@changed"
    else:
        source = dict(source, repo="other/pipeline")
    other = api.import_project(source, api.project_import_preview(source)["stamp"], approved=True)
    assert other["project"] != report["project"] and api.project_overview(str(folder)) == refreshed
    assert len(requests) == len(roots) == 3 and not any(root.exists() for root in roots)
    assert (original / "notes.txt").read_text() == "keep"


def test_failed_rescan_cleans_up_and_preserves_the_last_report(source, transport, monkeypatch):
    requests, roots, _ = transport
    stamp = api.project_import_preview(source)["stamp"]
    report = api.import_project(source, stamp, approved=True)

    def fail(root):
        roots.append(root)
        raise Problem("scan failed")

    monkeypatch.setattr(api.project_scan, "scan", fail)
    with pytest.raises(Problem, match="scan failed"):
        api.import_project(source, stamp, approved=True)
    assert api.project_overview(report["project"]) == report
    assert len(requests) == len(roots) == 2 and not any(root.exists() for root in roots)
