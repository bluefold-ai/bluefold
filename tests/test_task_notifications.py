"""In-process workers using a real, isolated inbox and no network."""

from bluefold import notifications, preferences
from bluefold.engine import Problem, models, tasks, tools
from bluefold.task_notifications import notify


def test_top_level_task_only(monkeypatch):
    monkeypatch.setattr(tools, "work", lambda task: {"tool": "private"})

    def download(task):
        tasks.write_new("child", "install", {}, {})
        tasks.main("child")
        assert tasks.view("child")["state"] == "done"
        assert not notifications.inbox()
        return {"name": "secret"}

    monkeypatch.setattr(models, "work", download)
    tasks.write_new("job", "download", {"project": "/secret/path"}, {})
    tasks.main("job")
    tasks.main("job")
    assert tasks.view("job")["result"] == {"name": "secret"}
    assert "nested" not in tasks.view("child")
    [notice] = notifications.inbox()
    assert notice["source"] == "task" and not notice["read"]
    assert notice["title"] == "Model download finished" and "Models" in notice["body"]
    assert "secret" not in str(notice)
    tasks.write_new("other", "install", {}, {})
    tasks.main("other")
    assert len(notifications.inbox()) == 2


def test_failed_interrupted_and_cancelled(monkeypatch):
    def fail(task):
        raise Problem("secret exception", detail="secret prompt")

    monkeypatch.setattr(models, "work", fail)
    tasks.write_new("failed", "download", {}, {})
    tasks.main("failed")
    assert tasks.view("failed")["detail"] == "secret prompt"
    tasks.write_new("lost", "install", {}, {})
    for _ in range(2):
        assert tasks.view("lost")["code"] == "interrupted"
    cancelled = tasks.write_new("cancelled", "install", {}, {})
    (cancelled / "cancel").touch()
    assert tasks.view("cancelled")["state"] == "cancelled"
    notices = notifications.inbox()
    assert len(notices) == 2 and all(row["level"] == "error" for row in notices)
    assert {row["title"] for row in notices} == {"Tool installation was interrupted", "Model download failed"}
    assert "secret" not in str(notices)


def test_selected_jobs_and_honest_outcomes():
    for kind in ("ask", "team", "answer", "count", "unknown"):
        notify(dict(kind=kind, state="done"))
    for state in ("waiting", "running", "cancelled"):
        notify(dict(kind="benchmark", state=state))
    assert notifications.inbox() == []
    notify(dict(kind="workflow", state="done", result={"outcome": "fail"}))
    notify(dict(kind="benchmark", state="done", result={"state": "failed"}))
    notify(dict(kind="verdict", state="done", about={"run": "run-0021"}, result={"verdict": "worse"}))
    assert {row["title"]: row["level"] for row in notifications.inbox()} == {
        "Workflow verification needs review": "warning",
        "Inference benchmark needs review": "warning",
        "Model comparison for run-0021 finished": "info",
    }


def test_task_notices_are_optional_and_post_completion(monkeypatch):
    preferences.set_client_preferences({"taskNotifications": False})
    notify(dict(kind="download", state="done"))
    assert not notifications.inbox()
    preferences.set_client_preferences({"taskNotifications": True})
    seen = []

    def unavailable(*args):
        seen.append((tasks.view("job")["state"], tasks.alive("job", "install")))
        raise OSError("Inbox unavailable")

    monkeypatch.setattr(notifications, "task_notice", unavailable)
    monkeypatch.setattr(tools, "work", lambda task: {"tool": "example"})
    tasks.write_new("job", "install", {}, {})
    tasks.main("job")
    assert seen == [("done", False)]
    assert tasks.view("job")["result"] == {"tool": "example"}
