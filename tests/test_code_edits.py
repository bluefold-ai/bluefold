"""Exercise code review, approval and undo without a provider or a real repository."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import agents, api, code_edits, platforms
from bluefold.engine import Problem

from .test_agents import FAKE, called

SOURCE = "# PRIVATE_AGENT_SOURCE\nRETRIES = 1\nTIMEOUT = 5\n"
INSTRUCTION = "Allow two retries."
EDIT = dict(path="agent.py", old="RETRIES = 1", new="RETRIES = 2")


@pytest.fixture
def project(tmp_path, monkeypatch):
    if platforms.WINDOWS:
        pytest.skip("Editing source files requires WSL on Windows")
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: pytest.fail("Unexpected agent request"))
    monkeypatch.setattr(agents, "text_of", lambda *a, **kw: pytest.fail("Unexpected program probe"))
    root = tmp_path / "source"
    root.mkdir()
    (root / "agent.py").write_text(SOURCE)
    (root / "other.py").write_text("# PRIVATE_UNSELECTED\nRETRIES = 1\n")
    return root.resolve()


def preview(project, **options):
    return api.code_preview(str(project), ["agent.py"], INSTRUCTION, **options)


def answer(*edits):
    return dict(answer=dict(summary="Adjust retries.", edits=list(edits)))


def draft(project, monkeypatch):
    packet = preview(project)
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: answer(EDIT))
    return api.draft_code(packet["id"], "codex", approved=True)


def test_view_one_file_locally_without_attaching_it(project):
    nested = project / "src" / "result_π.py"
    nested.parent.mkdir()
    body = "\ufeff# Keep local ✓\r\nraise RuntimeError('never execute this')\r\n"
    nested.write_bytes(body.encode())
    root = api.code_project(str(project))["root"]
    handles = set(code_edits._reviews)
    assert api.code_file(root, "src/result_π.py") == dict(content=body)
    nested.write_text("")
    assert api.code_file(root, "src/result_π.py") == dict(content="")
    assert set(code_edits._reviews) == handles
    assert json.loads(preview(project)["prompt"])["files"] == {"agent.py": SOURCE}


def test_file_view_revalidates_paths_and_bytes_after_listing(project):
    info = api.code_project(str(project))
    assert "agent.py" in info["files"]
    source = project / "agent.py"
    for invalid in (b"INVALID\x00", b"\xff", b"a" * (128 * 1024 + 1)):
        source.write_bytes(invalid)
        with pytest.raises(Problem):
            api.code_file(info["root"], "agent.py")
    source.unlink()
    source.symlink_to(project / "other.py")
    (project / "credentials.json").write_text("{}")
    for path in ("agent.py", "credentials.json", "../other.py", str(project / "other.py"), ["other.py"], None):
        with pytest.raises(Problem):
            api.code_file(info["root"], path)


def test_only_approved_source_is_sent_and_each_step_needs_approval(project, tmp_path, monkeypatch):
    info = api.code_project(str(project))
    assert info == dict(root=str(project), files=["agent.py", "other.py"], truncated=False)
    packet = preview(project)
    assert json.loads(packet["prompt"]) == dict(requests=[INSTRUCTION], files={"agent.py": SOURCE})
    with pytest.raises(Problem):
        api.draft_code(packet["id"], "codex")
    with pytest.raises(Problem):
        api.apply_code(packet["id"], approved=True)
    calls = []

    def ask(agent, prompt, schema, model=None, *, effort, role, use, keep_out, **kwargs):
        assert use == "code" and str(project) in map(str, keep_out)
        calls.append((agent, prompt, role, model, effort))
        return answer(EDIT)

    monkeypatch.setattr(agents, "ask", ask)
    result = api.draft_code(packet["id"], "codex", model="small", effort="low", approved=True)
    with pytest.raises(Problem):
        api.draft_code(packet["id"], "codex", approved=True)
    assert calls == [("codex", packet["prompt"], packet["role"], "small", "low")]
    assert result["summary"] == "Adjust retries."
    (change,) = result["changes"]
    assert (change["path"], change["added"], change["removed"]) == ("agent.py", 1, 1)
    assert "-RETRIES = 1" in change["diff"] and "+RETRIES = 2" in change["diff"]
    source = project / "agent.py"
    with pytest.raises(Problem):
        api.apply_code(result["id"])
    with pytest.raises(Problem):
        api.apply_code(result["id"], approved=1)
    assert source.read_text() == SOURCE
    undo = api.apply_code(result["id"], approved=True)["undo"]
    with pytest.raises(Problem):
        api.apply_code(undo, approved=True)
    with pytest.raises(Problem):
        api.apply_code(result["id"], approved=True)
    with pytest.raises(Problem):
        api.undo_code(undo)
    assert source.read_text() == SOURCE.replace("RETRIES = 1", "RETRIES = 2")
    api.undo_code(undo, approved=True)
    with pytest.raises(Problem):
        api.undo_code(undo, approved=True)
    assert source.read_text() == SOURCE
    for file in (tmp_path / "home").rglob("*"):
        if file.is_file():
            assert b"PRIVATE_AGENT_SOURCE" not in file.read_bytes(), file


@pytest.mark.parametrize("edits", [
    [dict(EDIT, path="other.py")], [dict(EDIT, old="MISSING = 1")], [dict(EDIT, old=" = ")],
    [EDIT, dict(EDIT, old="TRIES = 1")], [dict(EDIT, new="RETRIES = \u202e2")],
    [dict(EDIT, command="unexpected")],
])
def test_reject_unselected_missing_ambiguous_or_invalid_edits(project, monkeypatch, edits):
    packet = preview(project)
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: answer(*edits))
    with pytest.raises(Problem) as error:
        api.draft_code(packet["id"], "codex", approved=True)
    assert error.value.code == "agent_reply"
    assert (project / "agent.py").read_text() == SOURCE
    assert "RETRIES = 1" in (project / "other.py").read_text()


@pytest.mark.parametrize("stage", ["send", "apply", "undo"])
def test_local_changes_invalidate_approval(project, monkeypatch, stage):
    source = project / "agent.py"
    if stage == "send":
        packet = preview(project)
    else:
        result = draft(project, monkeypatch)
        if stage == "undo":
            undo = api.apply_code(result["id"], approved=True)["undo"]
    changed = source.read_text() + "# Changed in another editor\n"
    source.write_text(changed)
    with pytest.raises(Problem):
        if stage == "send":
            api.draft_code(packet["id"], "codex", approved=True)
        elif stage == "apply":
            api.apply_code(result["id"], approved=True)
        else:
            api.undo_code(undo, approved=True)
    assert source.read_text() == changed


def test_cuda_and_config_share_one_review_and_undo(project, monkeypatch):
    files = {
        "reduce.cu": '#include "reduce.cuh"\nconstexpr int threads = 128;\n',
        "reduce.cuh": "static_assert(128 <= 1024);\n",
        "benchmark.yaml": "threads: 128\n",
    }
    for path, text in files.items():
        (project / path).write_text(text)
    instruction = "Use 256 threads in the kernel and benchmark."
    packet = api.code_preview(str(project), list(files), instruction)
    assert json.loads(packet["prompt"]) == dict(requests=[instruction], files=files)
    edits = [dict(path=path, old="128", new="256") for path in files]
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: answer(*edits))
    proposed = api.draft_code(packet["id"], "codex", approved=True)
    assert [change["path"] for change in proposed["changes"]] == list(files)
    assert all((project / path).read_text() == text for path, text in files.items())
    undo = api.apply_code(proposed["id"], approved=True)["undo"]
    assert all((project / path).read_text() == text.replace("128", "256") for path, text in files.items())
    api.undo_code(undo, approved=True)
    assert all((project / path).read_text() == text for path, text in files.items())


def test_revision_replaces_the_first_draft_only_after_success(project, monkeypatch):
    first = draft(project, monkeypatch)
    feedback = "Increase the timeout to ten seconds."
    packet = api.code_preview(str(project), ["agent.py"], feedback, revision=first["id"])
    previous = SOURCE.replace("RETRIES = 1", "RETRIES = 2")
    assert json.loads(packet["prompt"]) == dict(requests=[INSTRUCTION, feedback], files={"agent.py": previous})
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: answer(dict(EDIT, old="TIMEOUT = 5", new="TIMEOUT = 10")))
    second = api.draft_code(packet["id"], "codex", approved=True)
    assert (project / "agent.py").read_text() == SOURCE
    with pytest.raises(Problem):
        api.apply_code(first["id"], approved=True)
    undo = api.apply_code(second["id"], approved=True)["undo"]
    assert (project / "agent.py").read_text() == previous.replace("TIMEOUT = 5", "TIMEOUT = 10")
    api.undo_code(undo, approved=True)
    assert (project / "agent.py").read_text() == SOURCE


def test_failed_revision_leaves_previous_draft_available(project, monkeypatch):
    first = draft(project, monkeypatch)
    packet = preview(project, revision=first["id"])
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: answer(dict(EDIT, path="other.py")))
    with pytest.raises(Problem):
        api.draft_code(packet["id"], "codex", approved=True)
    api.apply_code(first["id"], approved=True)
    assert "RETRIES = 2" in (project / "agent.py").read_text()


def test_discarding_a_draft_also_invalidates_its_revision_preview(project, monkeypatch):
    first = draft(project, monkeypatch)
    packet = preview(project, revision=first["id"])
    api.discard_code(first["id"])
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: pytest.fail("Discarded source was sent"))
    with pytest.raises(Problem):
        api.draft_code(packet["id"], "codex", approved=True)
    with pytest.raises(Problem):
        api.apply_code(first["id"], approved=True)


def test_diagnostics_cannot_echo_source(project, monkeypatch):
    packet = preview(project)

    def failed(*args, **kwargs):
        raise Problem("Agent unavailable", "agent_failed", detail=SOURCE)

    monkeypatch.setattr(agents, "ask", failed)
    with pytest.raises(Problem) as error:
        api.draft_code(packet["id"], "codex", approved=True)
    assert error.value.code == "agent_failed" and not error.value.detail
    assert "PRIVATE_AGENT_SOURCE" not in str(error.value)


def test_discard_cancels_in_progress_request(project, monkeypatch):
    packet = preview(project)
    started, resume = threading.Event(), threading.Event()

    def ask(*args, check, **kwargs):
        started.set()
        assert resume.wait(5)
        check()
        pytest.fail("A discarded request must stop at the next cancellation check")

    monkeypatch.setattr(agents, "ask", ask)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(api.draft_code, packet["id"], "codex", approved=True)
        try:
            assert started.wait(5)
            api.discard_code(packet["id"])
        finally:
            resume.set()
        with pytest.raises(Problem) as error:
            pending.result(timeout=5)
        assert error.value.code == "cancelled"
    with pytest.raises(Problem):
        api.draft_code(packet["id"], "codex", approved=True)
    assert (project / "agent.py").read_text() == SOURCE


def test_expired_preview_cannot_send_source(project, monkeypatch):
    packet = preview(project)
    later = time.monotonic() + 7 * 24 * 60 * 60
    monkeypatch.setattr(time, "monotonic", lambda: later)
    with pytest.raises(Problem):
        api.draft_code(packet["id"], "codex", approved=True)


def test_native_windows_does_not_run_code_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: pytest.fail("Unexpected agent request"))
    with pytest.raises(Problem) as error:
        preview(tmp_path)
    assert error.value.code == "not_supported"
    with pytest.raises(Problem) as error:
        api.code_file(str(tmp_path), "agent.py")
    assert error.value.code == "not_supported"


@pytest.mark.skipif(sys.platform == "win32", reason="Agent CLIs require WSL 2 on Windows")
@pytest.mark.parametrize("provider", ["claude", "codex"])
def test_builtin_agent_only_receives_the_preview_on_stdin(tmp_path, monkeypatch, provider):
    root = tmp_path.resolve() / "sample"
    root.mkdir()
    (root / "agent.py").write_text(SOURCE)
    (root / "other.py").write_text("UNSELECTED")
    folder = tmp_path / "bin"
    folder.mkdir()
    command = folder / provider
    command.write_text(FAKE.format(python=sys.executable, folder=str(folder), answer=answer(EDIT)["answer"]))
    command.chmod(0o700)
    monkeypatch.setenv("PATH", str(folder))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "state"))
    packet = preview(root)
    proposed = api.draft_code(packet["id"], provider, model="test-model", approved=True)
    request = called(folder, provider)
    assert packet["prompt"] in request["text"] and "UNSELECTED" not in request["text"]
    assert "PRIVATE_AGENT_SOURCE" not in " ".join(request["argv"])
    assert str(root) not in request["text"] and request["cwd"] != str(root)
    assert request["files"] == (["schema.json"] if provider == "codex" else [])
    assert (root / "agent.py").read_text() == SOURCE
    assert proposed["changes"][0]["path"] == "agent.py"
    assert api.agent_questions()["agents"][0]["uses"][0]["use"] == "code"
    assert "PRIVATE_AGENT_SOURCE" not in (tmp_path / "state" / "agent-questions.jsonl").read_text()


def test_multiple_files_empty_file_and_crlf(project, monkeypatch):
    (project / "other.py").write_bytes(b"")
    (project / "agent.py").write_bytes(b"before\r\ntext\r\n")
    packet = api.code_preview(str(project), ["agent.py", "other.py"], INSTRUCTION)
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: answer(
        dict(path="agent.py", old="before\ntext", new="after\ncode"), dict(path="other.py", old="", new="test()")
    ))
    result = api.draft_code(packet["id"], "codex", approved=True)
    assert len(result["changes"]) == 2
    assert result["changes"][1]["diff"][-1] == r"\ No newline at end of file"
    saved = api.apply_code(result["id"], approved=True)
    assert (project / "agent.py").read_bytes() == b"after\r\ncode\r\n"
    assert (project / "other.py").read_bytes() == b"test()"
    api.undo_code(saved["undo"], approved=True)
    assert (project / "agent.py").read_bytes() == b"before\r\ntext\r\n"
    assert (project / "other.py").read_bytes() == b""
