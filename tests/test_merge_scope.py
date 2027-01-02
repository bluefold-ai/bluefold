"""The local shortcut should stay focused, deterministic and offline."""

from pathlib import Path

import pytest
import yaml

from checks.merge_scope import OFFLINE, UI, select


@pytest.fixture(autouse=True)
def checkout(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])


def test_only_offline_entries_from_the_ci_matrix():
    checks = yaml.safe_load(Path(".github/workflows/checks.yml").read_text())
    groups = checks["jobs"]["ui-smoke"]["strategy"]["matrix"]["include"]
    assert OFFLINE == {name for group in groups for name in group["suites"].split()}
    assert set(UI) <= OFFLINE
    assert select(["ui/clicks.mjs", "ui/notices.mjs", "ui/nsight.test.mjs"]) == ([], [])
    assert select(["ui/switch-agent.mjs", "ui/reader-tabs-check.mjs", "ui/profile-checks.mjs"])[1] == [
        "research", "switch-agent", "tool-integrations",
    ]
    assert not select(["ui/new-external-script.mjs"])[1]


def test_changes_to_auth_include_routing_and_the_affected_ui_once():
    paths = ["bluefold/agent_login.py", "tests/test_choices.py", "tests/test_agent_login.py",
             "ui/src/parts/claude-login.ts", "ui/src/parts/agent-row.tsx", "ui/agent-accounts.mjs"]
    assert select(paths) == select(paths[::-1]) == (
        ["tests/test_account_routing.py", "tests/test_agent_login.py", "tests/test_choices.py"],
        ["agent-accounts", "switch-agent"],
    )


def test_docs_and_generated_paths_do_not_invoke_browser_or_full_suite():
    assert select(["docs/reference.md", "CONTRIBUTING.md", "bluefold/web/assets/app.js"]) == ([], [])
    assert select(["README.md", "site/index.html"]) == (["tests/test_site.py"], [])
    assert select(["checks/site_layout.mjs"]) == (["tests/test_site.py"], [])
    assert select(["examples/inference/kv-profile/retest.json.gz"]) == (
        ["tests/test_kv_profile.py", "tests/test_site.py"], [],
    )
    tests, suites = select(["docs/api.md", ".github/workflows/checks.yml", "checks/merge_scope.py"])
    assert {"tests/test_catalog.py", "tests/test_release_workflow.py", "tests/test_merge_scope.py"} <= set(tests)
    assert "tests" not in tests and not suites


def test_precise_source_and_shared_fallbacks():
    assert select(["bluefold/engine/models.py", "ui/src/pages/models.tsx"]) == (
        ["tests/engine/test_model_search.py", "tests/engine/test_tools_and_models.py"], ["resources"],
    )
    assert select(["ui/src/app.tsx", "ui/src/pages/new-run.tsx", "ui/src/parts/training-loop.tsx"])[1] == [
        "home", "training-inputs", "training-loop",
    ]
    for path in ("tests/conftest.py", "tests/test_deleted.py", "bluefold/future.py", "pyproject.toml"):
        assert select([path, "tests/test_agents.py", "ui/src/pages/code.tsx"]) == (["tests"], ["code"])


def test_shared_agent_loop_covers_all_hosts_and_model_reply_checks():
    tests, _ = select(["bluefold/core/agent/loop.py"])
    assert {"tests/test_agent_core.py", "tests/test_agent_runs.py", "tests/test_team_tools.py",
            "tests/test_team_review.py", "tests/test_research_runs.py"} <= set(tests)
    for path in ("bluefold/agents.py", "bluefold/model_stream.py"):
        assert {"tests/test_servers.py", "tests/test_model_stream.py"} <= set(select([path])[0])


def test_shared_evidence_picker_covers_both_approval_flows():
    assert select(["ui/src/parts/research-compare.tsx", "ui/src/parts/research-investigation.tsx"])[1] == [
        "research-investigation", "research-search",
    ]
    assert select(["bluefold/research_investigation.py"])[0] == ["tests/test_agent_sessions.py", "tests/test_research_runs.py"]
    assert set(select(["ui/src/parts/agent-session.tsx"])[1]) == {"agent-sessions", "agent-investigation", "research-investigation"}
    for module in ("memory/evidence.py", "control/sessions.py", "agent/skills.py"):
        tests, _ = select(["bluefold/core/" + module])
        assert {"tests/test_agent_sessions.py", "tests/test_agent_manager.py"} <= set(tests)
