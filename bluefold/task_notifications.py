"""Best-effort notices for finished background work, shared across projects."""

import re

# Only fixed labels and generated run numbers belong in the global inbox. Project
# paths, model names, prompts and worker errors stay in their original views.
_JOBS = {
    "benchmark": ("Inference benchmark", "Inference benchmark"),
    "workflow": ("Workflow verification", "Verify"),
    "reading_retry": ("Retry experiment", "Research"),
    "reproduction": ("Case reproduction", "Monitor"),
    "download": ("Model download", "Models"),
    "install": ("Tool installation", "Tools"),
    "begin": ("Training setup", "Runs"),
    "improve": ("Training plan", "Plan runs"),
    "verdict": ("Model comparison", "Runs"),
    "merge": ("Model export", "Runs"),
}


def notify(status):
    """Called by the single writer of the terminal state, after releasing its lock."""
    kind, state = status.get("kind"), status.get("state")
    if status.get("nested") or not isinstance(kind, str) or kind not in _JOBS or state not in ("done", "failed"):
        return
    try:
        from .notifications import task_notice
        from .preferences import client_preferences

        if not client_preferences().get("taskNotifications", True):
            return
        name, page = _JOBS[kind]
        result = status["result"] if isinstance(status.get("result"), dict) else {}
        run = status.get("about", {}).get("run") or result.get("run")
        if isinstance(run, str) and re.fullmatch(r"run-[0-9]{4,10}", run):
            name += f" for {run}"
        if state == "failed":
            reason = "was interrupted" if status.get("code") == "interrupted" else "failed"
            task_notice(f"{name} {reason}", f"Open {page} to review the task before trying again.", "error")
        elif result.get("error") or any(result.get(key) in ("failed", "fail", "error") for key in ("state", "status", "outcome")):
            task_notice(f"{name} needs review", f"Open {page} to check the result.", "warning")
        else:
            # Finishing a comparison, benchmark or test does not imply a gain.
            task_notice(f"{name} finished", f"Open {page} to review the result.", "info")
    except Exception:
        # An unavailable preferences file or inbox cannot affect the worker or a status reader.
        pass
