"""Send a second Mac build request only if the first pool has no runners."""

import json
import os
import subprocess
import sys
import time

REPO = "bluefold-ai/yoomi"
WORKFLOW = ".github/workflows/desktop.yml"
QUEUE_LIMIT = 120
POOLS = {"arm64": ("macos-15", "macos-26"), "x64": ("macos-15-intel", "macos-26-intel")}


def api(path, body=None):
    args = ["gh", "api", "-H", "X-GitHub-Api-Version: 2026-03-10", f"repos/{REPO}/actions/{path}"]
    if body is not None:
        args.extend(["--method", "POST", "--input", "-"])
    # Never repeat a dispatch after a lost response. Retrying a status read is safe.
    for attempt in range(3):
        try:
            raw = subprocess.check_output(args, input=json.dumps(body).encode() if body is not None else None, timeout=40)
            return json.loads(raw) if raw else {}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if body is not None or attempt == 2:
                raise
            time.sleep(3)


def dispatch(image):
    result = api("workflows/desktop.yml/dispatches", {
        "ref": os.environ["GITHUB_REF_NAME"], "inputs": {"mac_runner": image},
    })
    run = int(result["workflow_run_id"])
    print(f"{image}: https://github.com/{REPO}/actions/runs/{run}", flush=True)
    return run


def state(run, image):
    info = api(f"runs/{run}")
    if (info["head_sha"] != os.environ["GITHUB_SHA"] or info["path"] != WORKFLOW
            or info["head_repository"]["full_name"] != REPO or info["event"] != "workflow_dispatch"
            or info["head_branch"] != os.environ["GITHUB_REF_NAME"]):
        raise ValueError("Worker must build this exact ref, workflow and commit.")
    jobs = api(f"runs/{run}/jobs?per_page=100")["jobs"]
    worker = next((job for job in jobs if job["name"] == f"Build on {image}"), None)
    if info["status"] == "completed":
        if info["conclusion"] != "success" or not worker or worker["conclusion"] != "success":
            raise ValueError(f"Mac build {run} did not pass. Inspect the worker before retrying.")
        return "ok"
    return "running" if worker and (worker["runner_name"] or worker["steps"]) else "waiting"


def build(arch):
    primary, backup = POOLS[arch]
    runs = {primary: dispatch(primary)}
    started = time.monotonic()
    while True:
        current = {image: state(run, image) for image, run in runs.items()}
        assigned = [image for image, status in current.items() if status != "waiting"]
        if not assigned and backup not in runs and time.monotonic() - started >= QUEUE_LIMIT:
            print(f"No runner on {primary} after {QUEUE_LIMIT}s. Also requesting {backup}.", flush=True)
            runs[backup] = dispatch(backup)
            continue
        # Keep the first pool in line until a runner actually starts. Never
        # cancel a running build to bypass failed tests. If both start together,
        # require both to pass and consistently choose the primary artifact.
        if len(assigned) == 1 and len(runs) == 2:
            other = next(image for image in runs if image not in assigned)
            if state(runs[other], other) == "waiting":
                try:
                    api(f"runs/{runs[other]}/cancel", {})
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    if state(runs[other], other) == "waiting":
                        raise
                else:
                    del runs[other]
        if all(current[image] == "ok" for image in runs):
            return next(iter(runs.values()))
        time.sleep(10)


if __name__ == "__main__":
    run_id = build(sys.argv[1])
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"run_id={run_id}", file=output)
