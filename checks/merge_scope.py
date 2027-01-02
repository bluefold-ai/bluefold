"""Fast local checks for a merged checkout. CI still runs the complete suites."""

from pathlib import Path

# Only reviewed offline entry points. In particular, clicks.mjs trains a real
# model. A test compares this list with the complete smoke matrix in CI.
OFFLINE = frozenset("""
    research deep-research switch-agent agent-accounts agent-investigation assistant resources usage research-search research-investigation agent-sessions
    eval cycle efficiency harness optimization agent-run verification version-review reproduction automatic-diagnosis
    connect connect-app project-overview understand improve settings workspaces project-reports training-start training-workspace
    training-inputs post-training training-agent code team windows home remote-gpu inference-benchmark research-workflow reading-project
    auto-improve code-experiments tool-integrations extra-tools remote-jobs training-integrations
    training-lab training-loop training-hardware inference-range inference-live inference-local
    inference-agent kernel-profile gpu-topology
""".split())

# An exact match (e.g. training-loop.tsx) takes precedence over a family.
UI = {
    "project-overview": ("project-import", "project-map", "project-insights", "project-inspector", "project-reader", "project-review"),
    "reading-project": ("reading-experiment", "reading-method", "reading-retry", "reading-training", "reading-inference",
                        "reading-source", "reading-analysis", "reading-advisor", "reading-loop", "reading-reuse", "project-research"),
    "agent-accounts": ("claude-login",),
    "switch-agent": ("agent-", "agents", "turn-input"),
    "research-search": ("research-browser", "research-questions"),
    "research": ("research", "reading", "paper", "reader", "pdf", "excerpt", "picture", "post", "citation", "bilingual"),
    "deep-research": ("study-", "finding-review"),
    "training-start": ("start", "training-setup", "dropzone"),
    "training-inputs": ("new-run", "training-source", "file"),
    "training-agent": ("training-agent-", "training-practice-evidence"),
    "post-training": ("training-", "watch", "run"),
    "inference-agent": ("inference-agent-", "inference-flow-agent"),
    "inference-benchmark": ("benchmark", "inference", "vllm"),
    "inference-live": ("gpu-", "live-inference"),
    "code": ("code-",),
    "team": ("team-", "goal-check"),
    "tool-integrations": ("tool-", "profile-", "serving-"),
    "resources": ("tools", "resource-", "model", "computer", "hub-search", "completion", "input"),
    "settings": ("settings-", "preferences", "updates"),
    "project-reports": ("goal-", "report-evidence"),
    "version-review": ("version-inputs", "version-review"),
    "workspaces": ("workspace", "quick-open", "experiment"),
    "eval": ("trace", "eval", "baseline", "regression", "compare", "case-review"),
}


def browser(path: Path) -> set[str]:
    name = path.stem
    if path.parent == Path("ui") and path.suffix == ".mjs":
        if name in OFFLINE:
            return {name} if path.is_file() else set()
        # Helpers are exercised through their parents. Never invoke an
        # unrecognised script directly, even if its name resembles a test.
        if name.endswith(("-check", "-checks")):
            return {entry.stem for entry in Path("ui").glob("*.mjs")
                    if entry.stem in OFFLINE and f'"./{path.name}"' in entry.read_text(encoding="utf-8")}
        return set()
    if name in OFFLINE:
        return {name}
    if name == "agent-session":
        return {"agent-sessions", "agent-investigation", "research-investigation"}
    if name in ("home-investigation", "regression"):
        return {"agent-sessions", "agent-investigation" if name == "home-investigation" else "eval"}
    if name == "research-compare":
        return {"research-search", "research-investigation"}
    if name.startswith(("investigation", "observation-", "training-investigation")):
        return {"training-hardware", "inference-live"}
    if name.startswith(("inference-codesign", "inference-stage-evidence", "inference-pair", "inference-paths",
                        "inference-layer-map", "inference-trace-detail",
                        "inference-design-settings", "inference-capacity", "live-dashboard")):
        return {"inference-live", "inference-local"}
    for suite, prefixes in UI.items():
        if name.startswith(prefixes):
            return {suite}
    return {"home"}


# Tests usually mirror the source filename. Shared boundaries have additional
# coverage, and a few modules have differently named tests.
RELATED = {
    "api": "test_catalog test_server",
    "project_overview": "test_project_overview test_project_remote_imports test_project_review_stream test_project_service",
    "project_review": "test_project_overview test_project_review_stream test_project_service",
    "project_scan_signals": "test_project_scan",
    "project_sources_ssh": "test_project_sources test_project_remote_imports",
    "team_plan": "test_team", "team_store": "test_team",
    "team_worker": "test_team test_team_terminal test_team_review test_team_tools",
    "team_tools": "test_team_tools test_team_runtime test_team_workspace",
    "team_trials": "test_team_loop", "team_terminal": "test_team_terminal test_team_loop",
    "cli": "test_catalog test_regression_cli",
    "agent_login": "test_agent_login test_account_routing test_choices",
    **{name: "test_agent_runs test_research_runs test_agent_sessions test_agent_manager"
       for name in ("agent_loop", "agent_runs", "agent_store", "agent_manager")},
    "agent_reviews": "test_agent_manager test_home_training test_agent_metrics",
    "research_investigation": "test_research_runs test_agent_sessions",
    "research_answers": "test_research_answers test_research_runs",
    "agents": "test_agents test_chat_recipients test_account_routing test_choices test_servers test_model_stream",
    "model_stream": "test_model_stream test_servers",
    "agent_accounts": "test_agent_accounts test_account_routing",
    "choices": "test_choices test_account_routing",
    "papers": "test_paper_library test_paper_reader test_paper_import",
    "reading": "test_reading_passage test_reading_list test_reading_place",
    "preferences": "test_client_preferences test_agent_preference",
    "model_servers": "test_servers",
    "models": "engine/test_model_search engine/test_tools_and_models",
    "preview": "test_integrate",
}


def select(paths: list[str]) -> tuple[list[str], list[str]]:
    """Accept repo-relative changed paths, including both sides of renames."""
    tests, suites = set(), set()
    for name in paths:
        path = Path(name)
        if name.startswith("ui/"):
            suites.update(browser(path))
            if path.suffix == ".mjs" and not path.is_file():
                tests.add("tests/test_release_workflow.py")
        elif name.startswith("bluefold/web/"):
            continue  # Derived from ui/. The build checks the generated tree.
        elif name.startswith("tests/"):
            tests.add(name if path.match("test_*.py") and path.is_file() else "tests")
        elif name == "docs/api.md":
            tests.update(("tests/test_catalog.py", "tests/engine/test_tools_and_models.py", "tests/engine/test_passes.py"))
        elif name.startswith("examples/inference/kv-profile/"):
            tests.update(("tests/test_site.py", "tests/test_kv_profile.py"))
        elif name.startswith(("site/", "examples/")) or name in ("README.md", "checks/site_layout.mjs"):
            tests.add("tests/test_site.py")
        elif name.startswith((".github/workflows/", ".github/actions/")) or name == "checks/ci_release.cjs":
            tests.add("tests/test_release_workflow.py")
        elif name.startswith("desktop/"):
            tests.add("tests/test_platforms.py")
        elif name.startswith("docs/") or path.suffix == ".md":
            continue
        elif name.startswith("bluefold/core/"):
            tests.update(("tests/test_agent_core.py", "tests/test_agent_runs.py", "tests/test_agent_tools.py", "tests/test_research_runs.py",
                          "tests/test_agent_sessions.py", "tests/test_agent_manager.py",
                          "tests/test_team_tools.py", "tests/test_team_review.py", "tests/test_team_runtime.py"))
        elif name.startswith(("checks/", "bluefold/")):
            if path.stem in RELATED:
                tests.update(f"tests/{test}.py" for test in RELATED[path.stem].split())
            else:
                folder = "tests/engine" if name.startswith("bluefold/engine/") else "tests"
                tests.add(f"{folder}/test_{path.stem}.py")
        else:
            tests.add("tests")
    # Deleted tests, shared fixtures or unmapped backend modules should not
    # silently turn into a no-op, or try to run a nonexistent file.
    if any(not Path(test).is_file() for test in tests):
        tests = {"tests"}
    return sorted(tests), sorted(suites)
