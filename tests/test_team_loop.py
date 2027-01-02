"""Offline integration tests: genuine checks and isolated Git, with a deterministic advisor."""

import json
import os
import shutil
from pathlib import Path

import pytest

from bluefold import api, team, team_loop, team_memory, team_runtime, team_trials
from bluefold.engine import Problem, tasks

from .test_team import AFTER, BEFORE, desk, git  # noqa: F401
from .test_team_terminal import console  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX Git")

CHECK = """n=$(awk '{print $3}' agent.py)
printf '{"p95_ms":%s,"cases":{"easy":true,"hard":%s}}\\n' "$((100 - n))" "$([ "$n" -gt 4 ] && echo false || echo true)" """


def params(console, **updates):  # noqa: F811
    key = api.team_settings(*console.worker())[0]["key"]
    return dict(dict(setting=key, metric="p95_ms", values=[3, 4, 8], trials=3, seconds=60,
                     retries=1, command=CHECK, advisor=False), **updates)


def begin(console, **updates):  # noqa: F811
    config = params(console, **updates)
    preview = api.team_loop_preview(*console.worker(), config)
    api.start_team_loop(*console.worker(), config, preview["stamp"], approved=True)
    return preview


def test_numeric_candidates_only_and_matched_output():
    rows = dict(config='{"batch": 8, "lr":1e-5}', env="count=10 # chosen\nURL=123bad\na=4+3\nlr = 0.5\n")
    assert [v["value"] for v, _ in team_trials.options(rows)] == [8, 1e-5, 10, 0.5]
    assert team_trials.result('log\n{"cases":{"a":true,"b":false}}', "pass_rate")[0] == .5
    for text in ['{"loss":1,"cases":{"a":true,"a":false}}', '{"loss":1,"cases":{}}',
                 '{"loss":NaN,"cases":{"a":true}}', '{"loss":true,"cases":{"a":1}}']:
        with pytest.raises(Problem):
            team_trials.result(text, "loss")
    a = dict(value=.1, cases={"a": True})
    assert team_trials.verdict("loss", a, dict(value=0, cases={"b": True})) == "inconclusive"
    assert team_trials.verdict("loss", a, dict(value=0, cases={"a": False})) == "regression"


def test_measure_repeat_and_accept_only_in_worktree(console):  # noqa: F811
    key = console.worker()
    plan = begin(console)
    assert plan["maxRuns"] == 11 and plan["maxRequests"] == 0
    with pytest.raises(Problem):
        team.team_terminal(*key, "echo interference", approved=True)
    console.run()
    loop = console.status()["loop"]
    assert loop["state"] == "verified", loop
    search, repeats = loop["runs"][:4], loop["runs"][4:]
    assert [r["verdict"] for r in search] == ["baseline", "improved", "improved", "regression"]
    # Three fresh runs of each side, and they take turns going first.
    assert [r["label"] for r in repeats] == ["Confirm " + side for side in ("candidate", "baseline", "baseline", "candidate", "candidate", "baseline")]
    assert [r["verdict"] for r in repeats] == ["improved", "baseline", "baseline", "improved", "improved", "baseline"]
    assert (loop["winner"]["value"], loop["winner"]["baseline"], loop["winner"]["score"]) == (4, 98, 96)
    report = api.team_context(*key)["history"][-1]
    assert report["type"] == "experiment" and "p95_ms" in report["text"]
    assert "easy" not in report["text"] and "hard" not in report["text"] and "printf" not in report["text"]
    assert team.team_file(*key, "agent.py")["text"] == AFTER
    assert (console.root / "agent.py").read_text() == BEFORE
    assert git(console.root, "worktree", "list", "--porcelain").count("worktree ") == 2
    memory = team_memory.team_memory(console.project, "agent")
    assert sorted(r["result"] for r in memory) == ["improved", "inconclusive", "regression"]
    stamp = loop["winner"]["stamp"]
    with pytest.raises(Problem):
        api.keep_team_trial(*key, stamp)
    api.keep_team_trial(*key, stamp, approved=True)
    with pytest.raises(Problem):
        api.keep_team_trial(*key, stamp, approved=True)
    assert team.team_file(*key, "agent.py")["text"] == "limit = 4\n"
    assert (console.root / "agent.py").read_text() == BEFORE


def test_perfect_pass_rate_skips_search_but_never_skips_confirmation(console, monkeypatch):  # noqa: F811
    monkeypatch.setattr(team_runtime, "invoke", lambda *a, **kw: pytest.fail("No advisor needed at the ceiling"))
    begin(console, metric="pass_rate", advisor=True)
    console.run()
    loop = console.status()["loop"]
    assert loop["state"] == "inconclusive" and loop["winner"] is None
    assert len(loop["runs"]) == 1 and loop["requests"] == 0
    assert "passed every case" in loop["reason"]
    assert not team_memory.team_memory(console.project, "agent")

    begin(console, metric="pass_rate", command=CHECK.replace("-gt 4", "-lt 3"))
    console.run()
    loop = console.status()["loop"]
    assert loop["state"] == "verified" and loop["winner"]["value"] == 3
    assert len(loop["runs"]) == 2 + 2 * team_trials.REPEATS
    assert all(r["label"].startswith("Confirm ") for r in loop["runs"][2:])


def test_approved_only_limit_retry_and_stale_winner(console):  # noqa: F811
    key = console.worker()
    config = params(console)
    plan = api.team_loop_preview(*key, config)
    for change in [dict(command="other"), dict(values=[3, 3, 4]), dict(values=[4, True, 8]), dict(seconds=3600), dict(trials=10)]:
        with pytest.raises(Problem):
            api.start_team_loop(*key, config | change, plan["stamp"], approved=True)
    with pytest.raises(Problem):
        api.start_team_loop(*key, config, plan["stamp"])
    marker = console.root.parent / "retry"
    begin(console, values=[4], trials=1, command=f"if [ ! -e '{marker}' ]; then touch '{marker}'; exit 6; fi\n" + CHECK)
    console.run()
    loop = console.status()["loop"]
    assert loop["retries"] == 1 and loop["runs"][0]["code"] == 6
    assert len(loop["runs"]) == 9
    (Path(console.status()["tree"]) / "agent.py").write_text("limit = 999\n")
    with pytest.raises(Problem, match="changed"):
        api.keep_team_trial(*key, loop["winner"]["stamp"], approved=True)


def test_advisor_sees_only_aggregate_data_and_cannot_run_commands(console, monkeypatch):  # noqa: F811
    prompts = []

    def decide(profile, prompt, *args, **kwargs):
        prompts.append(json.loads(prompt))
        return {"answer": {"choice": 1, "message": "not an instruction"}}

    monkeypatch.setattr(team_runtime, "invoke", decide)
    begin(console, values=[8, 4, 3], trials=2, advisor=True)
    console.run()
    assert len(prompts) == 2
    assert not any(s in str(prompts) for s in ("agent.py", "easy", "hard", "printf", str(console.root), "not an instruction"))
    assert prompts[1]["measurements"][-1]["setting"] == 4
    assert console.status()["loop"]["winner"]["value"] == 4


def test_stopped_failed_and_nonrepeatable_checks_cannot_win(console):  # noqa: F811
    begin(console, command="exit 3")
    with pytest.raises(Problem, match="baseline failed"):
        console.run()
    loop = console.status()["loop"]
    assert len(loop["runs"]) == 2 and loop["state"] == "failed"
    begin(console)
    api.team_control(*console.worker(), "stop_terminal")
    with pytest.raises(tasks.Cancelled):
        console.run()
    assert console.status()["loop"]["state"] == "stopped"
    flag = console.root.parent / "repeat"
    unstable = f"""if grep -q 'limit = 4' agent.py; then
 if [ -e '{flag}' ]; then echo '{{"p95_ms":200,"cases":{{"easy":true,"hard":true}}}}'; exit; fi
 touch '{flag}'
fi
"""
    begin(console, values=[4], trials=1, command=unstable + CHECK)
    console.run()
    loop = console.status()["loop"]
    assert loop["state"] == "inconclusive" and loop["winner"] is None
    assert team.team_file(*console.worker(), "agent.py")["text"] == AFTER


@pytest.mark.parametrize(("baselines", "candidates", "runs", "winner"), [
    ((100, 100, 104, 102), (90, 95, 93, 97), 8, (102, 95)),  # the lucky 90 of the search decides nothing and is not reported
    ((100, 100, 96), (90, 95, 97), 6, None),  # one repeat of the baseline beats one of the candidate
    ((100, 100), (90, 101), 4, None),  # the first pair does not hold, so nothing more is run
])
def test_only_fresh_repeats_decide(console, baselines, candidates, runs, winner):  # noqa: F811
    folder = console.root.parent / "numbers"
    folder.mkdir()
    for side, numbers in (("2", baselines), ("4", candidates)):
        (folder / side).write_text("\n".join(map(str, numbers)) + "\n")
    check = f"""file='{folder}'/$(awk '{{print $3}}' agent.py)
printf '{{"p95_ms":%s,"cases":{{"easy":true}}}}\\n' "$(head -1 "$file")"
sed 1d "$file" > "$file.next" && mv "$file.next" "$file" """
    begin(console, values=[4], trials=1, retries=0, command=check)
    console.run()
    loop = console.status()["loop"]
    assert len(loop["runs"]) == runs and loop["state"] == ("verified" if winner else "inconclusive"), loop
    assert (loop["winner"] and (loop["winner"]["baseline"], loop["winner"]["score"])) == winner
    lesson, = team_memory.team_memory(console.project, "agent")
    assert lesson["result"] == ("improved" if winner else "inconclusive")
    assert ("102 → 95" if winner else "100 → 90") in lesson["detail"]


def test_time_budget_stops_a_command_and_cleans_up(console):  # noqa: F811
    begin(console, seconds=5, command="sleep 15")
    with pytest.raises(Problem) as error:
        console.run()
    assert error.value.code == "budget"
    row = console.status()
    assert not row["terminal"]["running"] and not row["loop"]["winner"]
    assert git(console.root, "worktree", "list", "--porcelain").count("worktree ") == 2


def test_large_case_set_and_command_timeout_use_shared_retry(console, monkeypatch):  # noqa: F811
    command = team_loop._command

    def first_timeout(*args, **kwargs):
        monkeypatch.setattr(team_loop, "_command", command)
        raise Problem("Command timed out.", "timeout")

    monkeypatch.setattr(team_loop, "_command", first_timeout)
    check = """awk 'BEGIN { printf "{\\"cases\\":{"
    for (i=0; i<500; i++) printf "%s\\"%0128d\\":true", i ? "," : "", i
    print "}}" }'"""
    begin(console, values=[4], trials=1, metric="pass_rate", command=check)
    console.run()
    loop = console.status()["loop"]
    assert loop["state"] == "inconclusive" and loop["retries"] == 1
    assert loop["runs"][0]["reason"] == "Command timed out."
    assert [r["passed"] for r in loop["runs"]] == [None, 500, 500]
    assert all(len(r["output"]) <= 2048 for r in loop["runs"])
