"""Keep the paper demo's recorded votes and Loopomi regression scores in sync."""

import json
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

from bluefold import api

ROOT = Path(__file__).resolve().parents[1]
DEMO = runpy.run_path(str(ROOT / "examples/paper-to-experiment/replay.py"))


def generation(answer):
    return dict(answer=answer, input=10, output=2)


def case(name, expected, greedy, samples):
    return dict(id=name, question=f"Question {name}?", expected=expected,
                greedy=generation(greedy), samples=[generation(a) for a in samples])


def test_replay_answers_and_tokens(tmp_path, capsys):
    cases = [
        case("A", 0, None, [None, 0, 1, 1, 0]),  # Tied at two votes. Zero appeared first.
        case("B", 1, 1, [None] * 5),  # Failed parsing must count as a failure.
        case("C", 2, 3, [1, 2, 1, 2, 2]),
    ]
    path, project = tmp_path / "fresh.json", tmp_path / "study"
    path.write_text(json.dumps(dict(model="fixture", cases=cases)), encoding="utf-8")
    DEMO["main"]([str(project), "--recording", str(path)])
    summary = capsys.readouterr().out
    assert "greedy  1/3 correct  36 tokens" in summary
    assert "vote-5  2/3 correct  180 tokens" in summary
    assert "2 fixed, 1 regressed" in summary
    assert "Goal missed" in summary

    rows = {t["version"] + t["name"]: api.trace(project, t["id"]) for t in api.traces(project)}
    assert len(rows) == 6
    source = rows["greedyA"]
    assert source["status"] == "unknown" and source["durationMs"] is None
    assert source["actual"] == "unparsed"
    assert "arxiv.org/abs/2203.11171" in source["changeNote"]
    assert rows["vote-5A"]["actual"] == "0"
    assert rows["vote-5B"]["actual"] == "unparsed"
    assert rows["vote-5C"]["answerOnly"] and rows["vote-5C"]["actual"] == "2"
    with pytest.raises(SystemExit):
        DEMO["main"]([str(project), "--recording", str(path)])
    assert "already exists" in capsys.readouterr().err
    assert len(api.traces(project)) == 6


@pytest.mark.parametrize("cases", [
    [case("A", 1, 2, [1] * 4)],
    [case("A", 1, 2, [1] * 7)] * 2,
    [case("A", 1, 2, [True] * 5)],
])
def test_invalid_recording_before_writing(tmp_path, cases):
    path, project = tmp_path / "invalid.js", tmp_path / "study"
    path.write_text("window.bluefoldRecording = " + json.dumps(dict(model="fixture", cases=cases)) + ";",
                    encoding="utf-8")
    with pytest.raises(ValueError):
        DEMO["replay"](project, path, 5)
    assert not project.exists()


def test_perfect_baseline_cannot_improve(tmp_path, capsys):
    path = tmp_path / "perfect.json"
    data = dict(model="fixture", cases=[case("A", 1, 1, [1] * 5)])
    path.write_text(json.dumps(data), encoding="utf-8")
    DEMO["main"]([str(tmp_path / "study"), "--recording", str(path)])
    assert "Goal missed" in capsys.readouterr().out


def test_recording_uses_the_published_questions():
    questions = ROOT / "examples/paper-to-experiment/questions.json"
    data = DEMO["read_recording"](DEMO["RECORDING"], 7)
    assert [dict(id=c.id, question=c.question, expected=c.expected) for c in data.cases] == json.loads(
        questions.read_text(encoding="utf-8")
    )
    assert all(len(c.samples) == 7 for c in data.cases)


@pytest.mark.skipif(not shutil.which("node"), reason="Browser scoring runs in JavaScript")
@pytest.mark.parametrize("k", [3, 5, 7])
def test_paper_browser_matches_bluefold(tmp_path, k):
    script = """
        global.window = {}
        require("./site/paper/recording.js")
        require("./site/paper/experiment.js")
        const score = window.bluefoldExperiment.score(window.bluefoldRecording, Number(process.argv[1]))
        console.log(JSON.stringify(score))
    """
    browser = json.loads(subprocess.check_output(["node", "-e", script, str(k)], cwd=ROOT, timeout=10))
    score = DEMO["replay"](tmp_path / "study", DEMO["RECORDING"], k)
    assert score["cases"] == len(browser["rows"]) and not score["excluded"] and not score["unknown"]
    for arm in ("before", "after"):
        for metric in ("pass", "totalTokens"):
            assert score[arm][metric] == browser[arm][metric]
    assert score["fixed"] == browser["fixed"] and score["regressed"] == browser["regressed"]
    assert (score.get("goal", {}).get("status") == "met") == browser["met"]

    actual = {t["name"]: api.trace(tmp_path / "study", t["id"])["actual"]
              for t in api.traces(tmp_path / "study") if t["version"] == f"vote-{k}"}
    assert actual == {r["id"]: str(r["answer"]) if r["answer"] is not None else "unparsed" for r in browser["rows"]}


def test_optional_library_citation(tmp_path, monkeypatch):
    from bluefold import paper_sources

    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "demo-home"))
    paper = dict(id=DEMO["PAPER"], title="Test citation", authors=["A. Example"], published="2022-03-21",
                 abstract="Abstract for the demo.", source="arXiv", url="", pdf="")
    monkeypatch.setattr(paper_sources, "lookup", lambda identifier: paper)
    project = tmp_path / "study"
    DEMO["replay"](project, DEMO["RECORDING"], 5, save_paper=True)
    assert api.paper_library()[0]["id"] == DEMO["PAPER"]
    trace = next(t for t in api.traces(project) if t["version"] == "greedy" and t["name"] == "Q01")
    assert api.trace(project, trace["id"])["changePaper"] == dict(id=DEMO["PAPER"], title=paper["title"])


@pytest.mark.parametrize(("text", "expected"), [
    ("4 + 3 = 7\nAnswer: 7.", 7), ("**Answer: -12**", -12), ("Answer: 0", 0),
    ("7", None), ("Answer: 7.5", None), ("Answer: 3 boxes", None), ("Answer: 1,000", None),
])
def test_recording_parser(text, expected):
    record = runpy.run_path(str(ROOT / "examples/paper-to-experiment/record.py"))
    assert record["parse_answer"](text) == expected
