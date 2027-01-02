"""Exercise the public regression command and the reports consumed by CI."""

import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from bluefold import api, cli, regression_cli, regression_reports

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "regression-ci"
TASK = dict(id="PRIVATE_CASE", prompt="PRIVATE_REQUEST", expected="PRIVATE_EXPECTED",
            response="PRIVATE_EXPECTED", durationMs=100, costUsd=.25, inputTokens=9, outputTokens=3)


def files(candidate):
    return ["--baseline", str(EXAMPLE / "baseline.jsonl"), "--candidate", str(EXAMPLE / (candidate + ".jsonl"))]


def report(capsys, code, *args):
    assert cli.main(["regression", *args, "--json"]) == code
    streams = capsys.readouterr()
    assert streams.err == ""
    result = json.loads(streams.out)
    assert result["schemaVersion"] == 1
    assert result["exitCode"] == code
    assert result["status"] == ("passed", "failed", "invalid", "inconclusive")[code]
    return result


def verify_artifacts(markdown, xml, result):
    text = markdown.read_text(encoding="utf-8")
    assert "**" + result["status"].upper() + "**" in text
    assert f"{result['cases']} matched, {result['excluded']} excluded" in text
    assert f"{result['fixed']} fixed, {result['regressed']} regressed" in text
    suite = ET.parse(xml).getroot()
    checks = result["checks"]
    assert suite.tag == "testsuite" and int(suite.get("tests")) == len(checks)
    assert [test.get("name") for test in suite.findall("testcase")] == [c["id"] for c in checks]
    for key, status, tag in (("failures", "failed", "failure"), ("errors", "inconclusive", "error")):
        names = [c["id"] for c in checks if c["status"] == status]
        assert int(suite.get(key)) == len(names)
        assert [test.get("name") for test in suite.findall("testcase") if test.find(tag) is not None] == names
    for check in checks:
        assert f"| {check['id']} | {check['status']} |" in text
    return text + xml.read_text(encoding="utf-8")


@pytest.mark.parametrize(("candidate", "code", "passed"), [("candidate", 1, 9), ("fixed", 0, 10)])
def test_module_exit_status_matches_json(candidate, code, passed):
    completed = subprocess.run([sys.executable, "-m", "bluefold", "regression", *files(candidate),
                                "--min-pass-rate", "90", "--require-checks", "--json"],
                               cwd=ROOT, text=True, capture_output=True, timeout=30)
    assert completed.stderr == ""
    parsed = json.loads(completed.stdout)
    assert completed.returncode == parsed["exitCode"] == code
    assert parsed["before"]["pass"] == 8 and parsed["after"]["pass"] == passed
    assert parsed["fixed"] == 2 and parsed["regressed"] == (1 if code else 0)


@pytest.mark.parametrize(("name", "options", "code"), [
    ("candidate", ["--min-pass-rate", "90"], 1),
    ("fixed", ["--require-checks"], 0),
    ("fixed", ["--max-cost-per-pass", "0.01"], 3),
])
def test_json_markdown_and_junit_agree(place, capsys, name, options, code):
    md, xml = place / "summary.md", place / "results.xml"
    result = report(capsys, code, *files(name), *options, "--markdown", str(md), "--junit", str(xml))
    artifacts = verify_artifacts(md, xml, result)
    assert "T-0" not in artifacts + json.dumps(result)
    assert result["cases"] == 10 and result["excluded"] == 0
    if name == "candidate":
        checks = {c["id"]: c["status"] for c in result["checks"]}
        assert checks["min_pass_rate"] == "passed" and checks["regressions"] == "failed"
        assert result["issues"] == [dict(reason="regressed", count=1)]
        assert "| Passed | 8/10 | 9/10 |" in artifacts
    elif code == 3:
        assert result["after"]["costPerPass"] is None
        assert dict(reason="missing_cost", count=10) in result["issues"]


def test_text_reports_affected_tasks_only_on_request(capsys):
    args = ["regression", *files("candidate"), "--min-pass-rate", "90"]
    assert cli.main(args) == 1
    public = capsys.readouterr()
    assert public.err == ""
    assert "FAILED" in public.out and "8/10 -> 9/10" in public.out
    assert "2 fixed, 1 regressed" in public.out and "T-03" not in public.out
    assert cli.main([*args, "--show-case-ids"]) == 1
    local = capsys.readouterr()
    assert local.err == "" and "T-03" in local.out and "T-01" not in local.out


def test_private_case_ids_only_in_opted_in_stdout(place, capsys):
    case = dict(TASK, id='PRIVATE_CASE "<tag>"', verdict="pass",
                check=dict(id="PRIVATE_RULE", kind="state", fingerprint="PRIVATE_LOGIC"))
    base = dict(case, state=dict(source="live", fingerprint="PRIVATE_BASE", runId="PRIVATE_ORIGINAL"))
    changed = dict(case, response="PRIVATE_REPLY", verdict="fail",
                   state=dict(source="live", fingerprint="PRIVATE_CHANGED", runId="PRIVATE_SECOND"))
    args = ["--baseline", "PRIVATE_old.jsonl", "--candidate", "PRIVATE_new.jsonl"]
    for path, row in zip((args[1], args[3]), (base, changed), strict=True):
        Path(path).write_text(json.dumps(row), encoding="utf-8")
    public = report(capsys, 1, *args)
    assert "PRIVATE" not in json.dumps(public)
    md, xml = place / "review.md", place / "report.xml"
    local = report(capsys, 1, *args, "--show-case-ids", "--markdown", str(md), "--junit", str(xml))
    assert "PRIVATE" not in verify_artifacts(md, xml, local)
    assert local["issues"] == [dict(reason="regressed", count=1, caseIds=[case["id"]])]
    del local["issues"][0]["caseIds"]
    assert local == public


def test_project_plan_goal_and_desktop_stamp_are_bound_to_current_evidence(place, capsys):
    before, after = "PRIVATE_OLD", "PRIVATE_NEW"
    source = api.import_agent_run(place, before, [TASK])["focus"]
    api.import_agent_run(place, after, [dict(TASK, durationMs=80)])
    args = ["--project", str(place), "--baseline", before, "--candidate", after]
    plan = api.plan_trace_change(place, source, 1, "tools", "PRIVATE_PLAN", metric="latency", threshold=20)
    planned = [*args, "--plan-id", source]
    stamp = api.agent_scorecard(place, before, after, plan_id=source)["stamp"]
    store = place / "eval" / "traces.sqlite3"
    original = store.read_bytes()
    passed = report(capsys, 0, *planned, "--stamp", stamp)
    assert passed["after"]["p95Ms"] == 80
    assert "PRIVATE" not in json.dumps(passed) and source not in json.dumps(passed)
    assert store.read_bytes() == original
    # Tightening the saved goal affects only the planned check. The old review expires.
    updated = api.plan_trace_change(place, source, plan["revision"], "tools", "PRIVATE_EDIT", metric="latency", threshold=25)
    report(capsys, 0, *args)
    failed = report(capsys, 1, *planned)
    assert any(c["id"] == "evidence" and c["status"] == "failed" for c in failed["checks"])
    stale = report(capsys, 3, *planned, "--stamp", stamp)
    assert any(c["id"] == "snapshot" and c["status"] == "inconclusive" for c in stale["checks"])
    api.plan_trace_change(place, source, updated["revision"], "", "")
    invalid = report(capsys, 2, *planned)
    assert "plan" in invalid["error"].lower() and "PRIVATE" not in json.dumps(invalid)


def test_limits_in_toml_and_flags_match_and_compose(place, capsys):
    check = dict(id="PRIVATE_CHECK", kind="reply", fingerprint="PRIVATE_VERIFIER")
    for filename in ("left.jsonl", "right.jsonl"):
        (place / filename).write_text(json.dumps(dict(TASK, verdict="pass", check=check)), encoding="utf-8")
    args = ["--baseline", "left.jsonl", "--candidate", "right.jsonl"]
    policy = place / "PRIVATE_policy.toml"
    policy.write_text("require_checks = true\nmin_pass_rate = 100\ndeadline_ms = 100\nbudget_usd = 0.25\n"
                      "max_p95_ms = 100\nmax_tokens_per_pass = 12\n", encoding="utf-8")
    configured = report(capsys, 0, *args, "--policy", str(policy), "--max-cost-per-pass", "0.25")
    assert configured == report(capsys, 0, *args, "--require-checks", "--min-pass-rate", "100",
                                "--deadline-ms", "100", "--budget-usd", "0.25", "--max-p95-ms", "100",
                                "--max-tokens-per-pass", "12", "--max-cost-per-pass", "0.25")
    assert configured["policy"]["require_checks"] is True and "PRIVATE" not in json.dumps(configured)
    missed = report(capsys, 1, *args, "--policy", str(policy), "--max-cost-per-pass", "0.24")
    assert [c["id"] for c in missed["checks"] if c["status"] == "failed"] == ["max_cost_per_pass"]
    policy.write_text("deadline_ms = 99\nbudget_usd = 0.24\n", encoding="utf-8")
    exceeded = report(capsys, 1, *args, "--policy", str(policy))
    assert {issue["reason"] for issue in exceeded["issues"]} == {"deadline", "budget"}


def test_invalid_file_is_redacted_in_json_and_text(place, capsys):
    path = place / "PRIVATE_title.jsonl"
    path.write_text('{"response":"PRIVATE_REPLY"}', encoding="utf-8")
    args = ["--baseline", str(path), "--candidate", "PRIVATE_other.jsonl"]
    invalid = report(capsys, 2, *args)
    assert "PRIVATE" not in json.dumps(invalid)
    assert cli.main(["regression", *args]) == 2
    result = capsys.readouterr()
    assert "line 1" in result.err and "PRIVATE" not in result.err and result.out == ""


def test_desktop_policy_command_is_reusable_and_private(place, capsys):
    row = dict(TASK, verdict="pass", check=dict(id="PRIVATE_CHECK", kind="reply", fingerprint="PRIVATE_CODE"))
    candidate = dict(row, durationMs=103.5, costUsd=.30)
    left, right = (json.dumps(value) for value in (row, candidate))
    (place / "baseline.jsonl").write_text(left)
    (place / "candidate.jsonl").write_text(right)
    policy = """# PRIVATE_comment
min_pass_rate = 0
require_checks = true
deadline_ms = 100
budget_usd = 0.25
max_p95_ms = 100.123456789
max_tokens_per_pass = 12
max_cost_per_pass = 0.25
"""
    review, cases = regression_cli.review_data(left, right, policy)
    assert cases == [dict(id="PRIVATE_CASE", before="pass", after="pass", change="same",
                          reasons=["deadline", "budget", "above_p95_limit"], beforeMs=100, afterMs=103.5)]
    command = regression_reports.command(review)
    markdown = regression_reports.markdown(review)
    assert command in markdown and "## Next step" in markdown
    assert "PRIVATE" not in json.dumps(review) + markdown
    assert "require-checks" in command and "show-case-ids" not in command
    rerun = report(capsys, 1, *command.split()[2:])
    assert review == rerun
    assert markdown == regression_reports.markdown(rerun)


def test_copied_command_preserves_explicit_false_and_rejects_conflicting_flags(place, capsys):
    text = json.dumps(TASK)
    for name in ("baseline", "candidate"):
        (place / (name + ".jsonl")).write_text(text)
    review, _ = regression_cli.review_data(text, text, "require_checks = false")
    options = regression_reports.command(review).split()[2:]
    assert "--no-require-checks" in options
    assert report(capsys, 0, *options) == review
    report(capsys, 2, *options, "--require-checks")


def test_project_command_keeps_private_flags_as_placeholders(place, capsys):
    api.import_agent_run(place, "PRIVATE_OLD", [TASK])
    api.import_agent_run(place, "PRIVATE_NEW", [TASK])
    md = place / "PRIVATE.md"
    report(capsys, 3, "--project", str(place), "--baseline", "PRIVATE_OLD", "--candidate", "PRIVATE_NEW",
           "--stamp", "0" * 64, "--markdown", str(md), "--show-case-ids")
    text = md.read_text(encoding="utf-8")
    assert "--project . --baseline BASELINE --candidate CANDIDATE --stamp STAMP" in text
    assert "Reopen" in text and "PRIVATE" not in text and "0" * 64 not in text and str(place) not in text


def test_local_case_details_distinguish_absent_and_unverified_sides():
    def rows(*tasks):
        return "\ufeff\r\n" + "\r\n".join(json.dumps(row) for row in tasks)

    left = rows(TASK, dict(TASK, id="removed"), dict(TASK, id="unknown"), dict(TASK, id="different"))
    right = rows(TASK, dict(TASK, id="different", prompt="PRIVATE_other"), dict(TASK, id="unknown", response=""),
                 dict(TASK, id="added", durationMs=0))
    result, cases = regression_cli.review_data(left, right)
    assert result["status"] == "inconclusive" and result["exitCode"] == 3
    details = {row["id"]: row for row in cases}
    assert set(details) == {"removed", "added", "different", "unknown"}
    assert details["removed"]["after"] is None and details["removed"]["afterMs"] is None
    assert details["added"]["before"] is None and details["added"]["afterMs"] == 0
    assert details["different"]["reasons"] == ["changed"]
    assert details["unknown"]["after"] == "unverified" and details["unknown"]["reasons"] == ["unverified"]
    assert "PRIVATE" not in json.dumps((result, cases))


@pytest.mark.parametrize("modified", [
    dict(id="other", simulated=True),
    dict(simulated=True),
    dict(id="other", verdict="pass", check=dict(id="q", fingerprint="g", kind="state"),
         state=dict(source="simulation", fingerprint="sim")),
])
def test_excluded_demo_cases_still_identify_simulation(modified):
    result, cases = regression_cli.review_data(json.dumps(TASK), json.dumps(dict(TASK, **modified)))
    assert result["cases"] == 0 and result["status"] == "inconclusive"
    assert dict(reason="simulated", count=1) in result["issues"]
    assert sum("simulated" in row["reasons"] for row in cases) == 1


@pytest.mark.parametrize("policy", [
    "", {}, "min_pass_rate=100\nmin_pass_rate=0", "min_pass_rate = true", "max_p95_ms=inf",
    "require_checks=1", "max_cost_per_pass=-0.1", "max_tokens_per_pass=9007199254740992",
    "min_pass_rate=101", 'unknown="PRIVATE_VALUE"', "\ud800", "# " + "✓" * 22000,
])
def test_desktop_policy_rejects_invalid_text_and_values(policy):
    with pytest.raises(api.Problem) as exc:
        regression_cli.review_data(json.dumps(TASK), json.dumps(TASK), policy)
    assert "PRIVATE" not in str(exc.value)


def test_text_input_cannot_open_paths_or_change_parser_rules():
    source = json.dumps(TASK)
    for invalid in (str(EXAMPLE / "candidate.jsonl"), {"id": "PRIVATE"}, "\ud800", "✓" * (3 * 1024 * 1024),
                    source[:-1] + ', "response":"PRIVATE"}', source[:-1] + ', "extra":"PRIVATE"}',
                    (source + "\n") * 5001):
        with pytest.raises(api.Problem, match="[Cc]andidate") as exc:
            regression_cli.review_data(source, invalid)
        assert "PRIVATE" not in str(exc.value)
    # Different files are allowed to contain the same results.
    result, cases = regression_cli.review_data(source, source)
    assert result["status"] == "passed" and cases == []
