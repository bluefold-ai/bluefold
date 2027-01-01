"""Research calls are explicit, bounded and grounded in the supplied abstracts."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from bluefold import agents, paper_agent, platforms, projects
from bluefold.engine import Problem

from .test_agents import FAKE, called

TOPIC = "How can I check agent reliability on repeated tasks?"
PAPER = {
    "id": "2601.00001v2",
    "title": "Repeated evaluations of tool use",
    "published": "2026-01-05",
    "abstract": "We measure task reliability across ten repetitions. Outcomes vary by task difficulty.",
    "authors": ["An author"],
    "url": "https://arxiv.org/abs/2601.00001v2",
    "pdf": "https://arxiv.org/pdf/2601.00001v2",
    "source": "arXiv",
}
NOTE = {
    "id": PAPER["id"],
    "why": "The authors study variability between attempts on identical tasks.",
    "experiment": "Compare two prompts on the same ten tasks with five repeats and measure the fraction passing every repeat.",
    "limitation": "Check the difficulty distribution before using the reported rates.",
    "evidence": "We measure task reliability across ten repetitions.",
}


@pytest.fixture(autouse=True)
def no_real_agent(monkeypatch, tmp_path):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(agents, "every", agents.own)


@pytest.mark.skipif(
    sys.platform == "win32", reason="The stand-in is an executable Python script"
)
def test_plan_and_single_paper_using_configured_cli(planner):
    planner.plan({"query": "agent reliability"}, {"recommendations": [NOTE]})
    assert paper_agent.plan(TOPIC, "planner") == "agent reliability"
    assert paper_agent.recommend(
        TOPIC, [dict(PAPER, private="Do not send this")], "planner"
    ) == [NOTE]
    query, guide = planner.prompts()
    for message in (query, guide):
        assert TOPIC in message and paper_agent.ROLE in message
        assert "Do not send this" not in message and PAPER["pdf"] not in message
    assert PAPER["abstract"] not in query and PAPER["abstract"] in guide


def test_selected_agent_and_only_public_fields(monkeypatch, tmp_path):
    project = tmp_path / "private-project"
    projects.remember(project)
    second = dict(
        PAPER,
        id="2602.01121",
        title="Other task",
        abstract="A separate study of prompt sensitivity.",
    )
    other_note = dict(NOTE, id=second["id"], evidence=second["abstract"])

    def ask(agent, prompt, schema, *, model, keep_out, effort, role, use):
        assert (agent, model, effort, role, use) == ("codex", "small", "low", paper_agent.ROLE, "research")
        assert str(project) in keep_out and tmp_path / "home" in keep_out
        assert str(project) not in prompt and "PRIVATE" not in prompt
        data = json.loads(prompt.split("\n\n")[-1])
        assert data["topic"] == TOPIC
        if schema == paper_agent.QUERY:
            assert set(data) == {"topic"}
            return {"answer": {"query": "  multi-agent   evaluation  "}}
        assert schema == paper_agent.GUIDE_SCHEMA
        assert data["papers"] == [
            {k: p[k] for k in ("id", "title", "abstract", "published")}
            for p in (PAPER, second)
        ]
        return {"answer": {"recommendations": [other_note, NOTE]}}

    monkeypatch.setattr(agents, "ask", ask)
    assert paper_agent.plan(TOPIC, "codex", "small", "low") == "multi-agent evaluation"
    assert paper_agent.recommend(
        TOPIC, [dict(PAPER, notes="PRIVATE"), second], "codex", "small", "low"
    ) == [other_note, NOTE]


@pytest.mark.parametrize(
    "query",
    [
        None,
        4,
        "",
        " ",
        "all:agent",
        "a AND b",
        "a OR b",
        "a ANDNOT b",
        "a not b",
        "(agent)",
        "a*",
        "cat:cs.AI",
        "012",
        "a " * 9,
        "x" * 101,
        "\ud800",
    ],
)
def test_reject_query_operators_and_malformed_answers(monkeypatch, query):
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: {"answer": {"query": query}})
    with pytest.raises(Problem) as exc:
        paper_agent.plan(TOPIC, "claude")
    assert exc.value.code == "agent_reply"


@pytest.mark.parametrize(
    "answer",
    [
        None,
        [],
        {},
        {"recommendations": [], "extra": "private"},
        *(
            {"recommendations": rows}
            for rows in [
                None,
                {},
                [None],
                [NOTE, NOTE],
                [NOTE] * 5,
                [dict(NOTE, id="9999.99999")],
            ]
        ),
        *(
            {"recommendations": [dict(NOTE, **delta)]}
            for delta in [
                {"why": ""},
                {"why": "a" * 601},
                {"experiment": 2},
                {"limitation": "bad\ud800"},
                {"evidence": "We measure reliability across repetitions."},
                {"evidence": "We"},
                {"evidence": PAPER["title"]},
                {"extra": "new field"},
            ]
        ),
    ],
)
def test_invalid_or_unsubstantiated_notes(monkeypatch, answer):
    monkeypatch.setattr(agents, "ask", lambda *a, **kw: {"answer": answer})
    with pytest.raises(Problem) as exc:
        paper_agent.recommend(TOPIC, [PAPER], "claude")
    assert exc.value.code == "agent_reply"


def test_note_cannot_quote_another_papers_abstract():
    second = dict(PAPER, id="2602.01121", abstract="A separate study of prompt sensitivity.")
    misattributed = dict(NOTE, evidence=second["abstract"])
    other_note = dict(NOTE, id=second["id"], evidence=second["abstract"])
    assert paper_agent.validate_notes([other_note, NOTE], [PAPER, second]) == [other_note, NOTE]
    with pytest.raises(Problem, match="cited abstract") as exc:
        paper_agent.validate_notes([other_note, misattributed], [PAPER, second])
    assert exc.value.code == "agent_reply"


def test_no_suitable_paper_and_local_verification(monkeypatch):
    monkeypatch.setattr(
        agents, "ask", lambda *a, **kw: {"answer": {"recommendations": []}}
    )
    assert paper_agent.recommend(TOPIC, [PAPER], "claude") == []
    monkeypatch.setattr(
        agents, "ask", lambda *a, **kw: pytest.fail("Unexpected agent call")
    )
    assert paper_agent.validate_notes([NOTE], [PAPER]) == [NOTE]
    with pytest.raises(Problem, match="abstract"):
        paper_agent.validate_notes(
            [NOTE], [dict(PAPER, abstract="This paper contains no such passage.")]
        )


def test_invalid_requests_never_reach_an_agent(monkeypatch):
    monkeypatch.setattr(
        agents, "ask", lambda *a, **kw: pytest.fail("Unexpected agent call")
    )
    for topic in (None, "", "x" * 501):
        with pytest.raises(Problem):
            paper_agent.plan(topic, "codex")
    for agent, model in (
        ("fixed", None),
        ("", None),
        ([], "ok"),
        ("codex", "--flag"),
        ("codex", "\x00"),
    ):
        with pytest.raises(Problem):
            paper_agent.plan(TOPIC, agent, model)
    for papers in (
        [],
        [PAPER] * 13,
        [PAPER, PAPER],
        [None],
        [{}],
        [dict(PAPER, abstract="x" * 8001)],
    ):
        with pytest.raises(Problem):
            paper_agent.recommend(TOPIC, papers, "claude")
    monkeypatch.setattr(platforms, "WINDOWS", True)
    with pytest.raises(Problem, match="WSL"):
        paper_agent.recommend(TOPIC, [PAPER], "codex")


@pytest.mark.skipif(sys.platform == "win32", reason="Agent CLIs require WSL 2 on Windows")
@pytest.mark.parametrize("provider", ["codex", "claude"])
def test_research_through_builtin_cli(provider, tmp_path, monkeypatch):
    """Run both production adapters. Only the executable and its sign-in files are stand-ins."""
    folder = tmp_path / "bin"
    folder.mkdir()
    executable = folder / provider
    monkeypatch.setattr(agents, "every", lambda: agents.AGENTS)
    credentials = {tmp_path / ".codex/auth.json", tmp_path / ".claude/.credentials.json"}
    for path in credentials:
        path.parent.mkdir()
        path.write_text('{"token":"DUMMY_SIGN_IN"}')
    original_open = Path.open

    def guard(path, *args, **kwargs):
        assert path not in credentials, "Only the CLI may read its own credentials"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)

    def reply(answer):
        executable.write_text(FAKE.format(python=sys.executable, folder=str(folder), answer=answer))
        executable.chmod(0o700)

    def check_call(schema):
        call = called(folder, provider)
        args, text = call["argv"], call["text"]
        assert TOPIC in text and TOPIC not in " ".join(args)
        assert "DUMMY_SIGN_IN" not in json.dumps(call)
        assert args[args.index("--model") + 1] == "test-model" and args[args.index("--effort") + 1] == "low"
        assert not Path(call["cwd"]).exists()
        if provider == "codex":
            assert call["files"] == ["schema.json"] and paper_agent.ROLE in text
            assert args[args.index("--sandbox") + 1] == "read-only"
            assert args[args.index("--web-search") + 1] == "disabled"
            assert {args[i + 1] for i, flag in enumerate(args) if flag == "--disable"} == {"shell_tool", "view_image"}
            assert {"--ignore-user-config", "--ignore-rules", "--ephemeral"} <= set(args)
        else:
            assert call["files"] == [] and args[args.index("--system-prompt") + 1] == paper_agent.ROLE
            assert args[args.index("--tools") + 1] == ""
            assert {"--restricted", "--strict-mcp-config", "--no-session-persistence"} <= set(args)
            assert json.loads(args[args.index("--json-schema") + 1]) == schema
        assert (PAPER["abstract"] in text) == (schema == paper_agent.GUIDE_SCHEMA)

    # The common CLI stub records its environment, so give it only these synthetic paths.
    env = {"HOME": str(tmp_path), "BLUEFOLD_HOME": str(tmp_path / "home"), "PATH": str(folder)}
    with patch.dict(os.environ, env, clear=True):
        reply({"query": "agent reliability"})
        assert paper_agent.plan(TOPIC, provider, "test-model", "low") == "agent reliability"
        check_call(paper_agent.QUERY)
        reply({"recommendations": [NOTE]})
        assert paper_agent.recommend(TOPIC, [PAPER], provider, "test-model", "low") == [NOTE]
        check_call(paper_agent.GUIDE_SCHEMA)
        reply({"recommendations": [dict(NOTE, evidence="An unsupported claim of success.")]})
        with pytest.raises(Problem, match="abstract") as exc:
            paper_agent.recommend(TOPIC, [PAPER], provider, "test-model", "low")
        assert exc.value.code == "agent_reply"
