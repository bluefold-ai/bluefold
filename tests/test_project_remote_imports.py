"""Exercise reviewed external imports through extraction, analysis and persisted reports."""

import io
import json
import sys
import zipfile
from collections import OrderedDict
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

    def observe(root, **options):
        roots.append(root)
        assert not (root / ".env").exists()
        result = scan(root, **options)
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

    def fail(root, **options):
        roots.append(root)
        raise Problem("scan failed")

    monkeypatch.setattr(api.project_scan, "scan", fail)
    with pytest.raises(Problem, match="scan failed"):
        api.import_project(source, stamp, approved=True)
    assert api.project_overview(report["project"]) == report
    assert len(requests) == len(roots) == 2 and not any(root.exists() for root in roots)


def test_reader_uses_only_in_memory_sources_from_an_approved_import(source, transport):
    requests, roots, _ = transport
    report = api.import_project(source, api.project_import_preview(source)["stamp"], approved=True)
    project, revision = report["project"], report["revision"]
    content = api.project_file(project, "src/main.py", revision)
    assert "raw-source-marker" in content["content"]
    assert "raw-source-marker" not in api._record(project).read_text()
    assert "raw-source-marker" not in str(api.project_review_preview(project))
    assert "tensor-parallel-size 1" in api.project_file(project, "serve.sh", revision)["content"]
    for path in ("trainer_state.json", ".env", "oversize.py", "src/../serve.sh", "no.py"):
        with pytest.raises(Problem):
            api.project_file(project, path, revision)
    assert len(requests) == 1 and not roots[0].exists()
    changed = api.import_project(source, api.project_import_preview(source)["stamp"], approved=True)
    with pytest.raises(Problem):
        api.project_file(project, "src/main.py", revision)
    assert "tensor-parallel-size 2" in api.project_file(project, "serve.sh", changed["revision"])["content"]
    assert len(requests) == 2


def test_reader_restore_is_previewed_and_checks_the_exact_source(source, transport):
    requests, _, hosts = transport
    report = api.import_project(source, api.project_import_preview(source)["stamp"], approved=True)
    project, revision = report["project"], report["revision"]
    api._files.pop(project)
    preview = api.project_file(project, "src/main.py", revision)["restore"]
    stamp = preview["stamp"]
    if source["kind"] == "github":
        assert preview["destination"].endswith("/zip/" + revision)
    assert "restore" in api.project_file(project, "src/main.py", revision, stamp, approved=1)
    for name, proof in (("src/main.py", None), ("serve.sh", stamp)):
        with pytest.raises(Problem) as failed:
            api.project_file(project, name, revision, proof, approved=True)
        assert failed.value.code == "needs_permission"
    if source["kind"] == "ssh":
        hosts["lab"]["host"] = "me@changed"
        with pytest.raises(Problem):
            api.project_file(project, "src/main.py", revision, stamp, approved=True)
        hosts["lab"]["host"] = "me@trusted"
    assert len(requests) == 1
    with pytest.raises(Problem, match="changed"):
        api.project_file(project, "src/main.py", revision, stamp, approved=True)
    assert len(requests) == 2
    if source["kind"] == "github":
        assert requests[-1] == ("owner/pipeline", revision)
    assert "restore" in api.project_file(project, "src/main.py", revision)
    requests.clear()  # Fixture returns the original revision on its first read.
    assert "raw-source-marker" in api.project_file(project, "src/main.py", revision, stamp, approved=True)["content"]
    assert "content" in api.project_file(project, "serve.sh", revision)
    assert len(requests) == 1 and api.project_overview(project) == report


def test_remote_reader_cache_is_bounded_and_isolated(transport, monkeypatch):
    requests, _, _ = transport
    monkeypatch.setattr(api, "_files", OrderedDict())
    projects = []
    for index in range(4):
        source = dict(kind="github", repo=f"owner/pipeline-{index}")
        report = api.import_project(source, api.project_import_preview(source)["stamp"], approved=True)
        projects.append((report["project"], report["revision"]))
    assert len(api._files) == 3
    for index, (project, revision) in enumerate(projects):
        result = api.project_file(project, "serve.sh", revision)
        if index:
            assert f"tensor-parallel-size {index + 1}" in result["content"]
        else:
            assert "restore" in result
    assert len(requests) == 4
