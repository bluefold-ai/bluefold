"""CI artifacts contain aggregate measurements and trusted check descriptions only."""

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from .engine import Problem


def summarize(result, show_ids):
    groups = defaultdict(list)
    for problem in result["issues"]:
        groups[problem["reason"]].append(problem["id"])
    issues = []
    for reason, names in sorted(groups.items()):
        group = dict(reason=reason, count=len(names))
        if show_ids:
            group["caseIds"] = sorted(names)
        issues.append(group)
    return {**result, "issues": issues}


def local_cases(card, result):
    """Keep case identifiers out of every shared artifact, including Markdown."""
    reasons = defaultdict(list)
    for issue in result["issues"]:
        reasons[issue["id"]].append(issue["reason"])

    def grade(side):
        if not side:
            return None
        return side["checked"] if side.get("checked") in ("pass", "fail") else "unverified"

    # A P95 cap applies to the whole suite, never to an individual request.
    # Only list slow requests as context when the aggregate check actually failed.
    slow = any(c["id"] == "max_p95_ms" and c["status"] == "failed" for c in result["checks"])
    cases = []
    for row in card["rows"]:
        name, change = row["name"], row["change"]
        left, right = row["before"], row["after"]
        if slow and right and right.get("durationMs") is not None and right["durationMs"] > result["policy"]["max_p95_ms"]:
            reasons[name].append("above_p95_limit")
        if change != "fixed" and name not in reasons:
            continue
        cases.append(dict(id=name, change=change, before=grade(left), after=grade(right), reasons=reasons[name],
                          beforeMs=left and left.get("durationMs"), afterMs=right and right.get("durationMs")))
    order = ("regressed", "unknown", "changed", "missing", "same", "fixed")
    return sorted(cases, key=lambda case: order.index(case["change"]))


def _number(value):
    return "n/a" if value is None else format(value, ".8g")


def _metrics(report):
    a, b = report["before"], report["after"]
    yield "Passed", f"{a['pass']}/{a['count']}", f"{b['pass']}/{b['count']}"
    for key, label in (("passRate", "Pass rate (%)"), ("unverified", "Unverified"),
                       ("p95Ms", "P95 duration (ms)"), ("tokensPerPass", "Tokens per pass"),
                       ("costPerPass", "Cost per pass (USD)")):
        yield label, _number(a[key]), _number(b[key])


def _counts(report):
    repeated = any(report[side]["attempts"] > 1 for side in ("before", "after"))
    fixes = "fixed in selected attempts" if repeated else "fixed"
    return (f"{report['cases']} matched, {report['excluded']} excluded, "
            f"{report['fixed']} {fixes}, {report['regressed']} regressed")


def text(report):
    lines = ["Yoomi regression  " + report["status"].upper(), _counts(report), ""]
    for label, a, b in _metrics(report):
        if a != "n/a" or b != "n/a":
            lines.append(f"{label:<22} {a} -> {b}")
    lines.append("")
    for check in report["checks"]:
        lines.append(f"{check['status'].upper():<13} {check['id']}  {check['message']}")
    for issue in report["issues"]:
        line = f"{issue['reason']} ({issue['count']})"
        if names := issue.get("caseIds"):
            line += "  " + ", ".join(json.dumps(name) for name in names[:20])
            if len(names) > 20:
                line += " ... (use --json for the full list)"
        lines.append(line)
    if report["issues"] and "caseIds" not in report["issues"][0]:
        lines.append("Use --show-case-ids locally to identify affected tasks.")
    return "\n".join(lines)


def command(report, *, project=False, plan=False, stamped=False):
    """Use placeholders for private file paths, version labels and project identifiers."""
    args = ["yoomi regression"]
    if project:
        args.append("--project . --baseline BASELINE --candidate CANDIDATE")
        if plan:
            args.append("--plan-id PLAN_ID")
        if stamped:
            args.append("--stamp STAMP")
    else:
        args.append("--baseline baseline.jsonl --candidate candidate.jsonl")
    rules = report["policy"]
    for key in ("min_pass_rate", "deadline_ms", "budget_usd", "max_p95_ms", "max_tokens_per_pass", "max_cost_per_pass"):
        value = rules.get(key)
        if type(value) in (int, float):
            # The CLI parses all flags as floats, while TOML accepts integers too.
            number = int(value) if value == int(value) else value
            args.append("--" + key.replace("_", "-") + " " + str(number))
    if "require_checks" in rules:
        args.append("--require-checks" if rules["require_checks"] else "--no-require-checks")
    return " ".join(args)


def next_step(report, *, desktop=False):
    """Give the reviewer one action using only public evidence."""
    if report["status"] == "invalid":
        return "Check the inputs and regression policy before retrying."
    if report["status"] == "passed":
        return "Confirm the candidate revision and workload match the intended change before deployment."
    rules = {check["id"] for check in report["checks"] if check["status"] != "passed"}
    issues = {issue["reason"] for issue in report["issues"]}
    if "snapshot" in rules:
        return "Reopen the comparison in Yoomi and review the current evidence before running the check again."
    if report["regressed"]:
        if desktop:
            return "Review the tasks that changed from pass to fail below. Fix the regressions and rerun the full suite."
        return "Inspect previously passing tasks with `--show-case-ids` locally. Fix the regressions and rerun the full suite."
    if "simulated" in issues:
        return "Record real executions of both versions on the same tasks and run the check again."
    if "coverage" in rules:
        return "Match task IDs, inputs and reference answers across both versions, then rerun both evaluations."
    if issues & {"missing_duration", "missing_cost", "missing_tokens"}:
        return "Collect the missing measurements for both versions and rerun the check on the same workload."
    failed = {check["id"] for check in report["checks"] if check["status"] == "failed"}
    if failed & {"max_p95_ms", "max_tokens_per_pass", "max_cost_per_pass"} or issues & {"budget", "deadline"}:
        return "Review the failed limits and rerun the candidate on the same workload with the same policy."
    if report["status"] == "inconclusive":
        return "Rerun both versions on the same tasks with matching checks and complete measurements."
    if desktop:
        return "Review the failing tasks below. Correct the candidate and rerun the full suite."
    return "Inspect failing tasks with `--show-case-ids` locally. Correct the candidate and rerun the full suite."


def markdown(report, *, project=False, plan=False, stamped=False):
    if report["status"] == "invalid":
        return "# Yoomi regression\n\n**INVALID**\n\nCheck the inputs and regression policy before retrying.\n"
    lines = ["# Yoomi regression", "", f"**{report['status'].upper()}**", "", _counts(report), "",
             "| Measure | Baseline | Candidate |", "| --- | ---: | ---: |"]
    lines.extend(f"| {label} | {a} | {b} |" for label, a, b in _metrics(report))
    if any(report[side]["attempts"] > 1 for side in ("before", "after")):
        lines.extend(["", "Measurements include all verified workflow attempts."])
    lines.extend(["", "## Checks", "", "| Rule | Status | Finding |", "| --- | --- | --- |"])
    for check in report["checks"]:
        lines.append(f"| {check['id']} | {check['status']} | {check['message']} |")
    if report["issues"]:
        lines.extend(["", "## Affected tasks", ""])
        lines.extend(f"- {issue['count']} {issue['reason']}" for issue in report["issues"])
    template = command(report, project=project, plan=plan, stamped=stamped)
    note = ("Run in the original project and replace the uppercase placeholders with the reviewed values."
            if project else "Use the two recorded files with these names to repeat the check.")
    lines.extend(["", "## Next step", "", next_step(report), "", note, "", "```sh", template, "```", "",
                  "This check compares recorded results. Review the evidence before deployment."])
    return "\n".join(lines) + "\n"


def junit(report):
    checks = report.get("checks", [dict(id="input", status="inconclusive", message="Invalid inputs or policy.")])
    suite = ET.Element("testsuite", name="Yoomi regression", tests=str(len(checks)),
                       failures=str(sum(c["status"] == "failed" for c in checks)),
                       errors=str(sum(c["status"] == "inconclusive" for c in checks)))
    for check in checks:
        test = ET.SubElement(suite, "testcase", classname="yoomi.regression", name=check["id"])
        if check["status"] != "passed":
            tag = "failure" if check["status"] == "failed" else "error"
            ET.SubElement(test, tag, type=check["status"], message=check["message"])
    ET.indent(suite)
    return ET.tostring(suite, encoding="unicode") + "\n"


def save(report, args):
    outputs = []
    protected = [Path(args.policy)] if args.policy is not None else []
    if args.project is None:
        protected.extend((Path(args.baseline), Path(args.candidate)))
    else:
        protected.append(Path(args.project).expanduser() / "eval" / "traces.sqlite3")
    for target, render in ((args.markdown, markdown), (args.junit, junit)):
        if target is None:
            continue
        path = Path(target)
        if render is markdown:
            data = markdown(report, project=args.project is not None, plan=args.plan_id is not None,
                            stamped=args.stamp is not None)
        else:
            data = render(report)
        if path.is_symlink() or any(path.resolve() == p.resolve() or
                                    (path.exists() and p.exists() and os.path.samefile(path, p)) for p in protected):
            raise Problem("Use distinct report paths separate from the inputs.")
        if path.exists() and not path.is_file():
            raise Problem("Choose regular files for reports.")
        if path.exists() and path.stat().st_size:
            # Rerunning CI in the same directory can replace a previous report.
            # A typo must not replace a project file or an unrelated document.
            prefix = (b"# %s regression\n\n**" if render is markdown else
                      b'<testsuite name="%s regression" tests="')
            with path.open("rb") as file:
                # Keep CI reruns working with reports produced before the rename.
                headers = tuple(prefix % name for name in (b"Yoomi", b"Bluefold", b"pomi", b"Loopomi"))
                if not file.read(max(map(len, headers))).startswith(headers):
                    raise Problem("Choose new output files or existing Yoomi reports.")
        protected.append(path)
        outputs.append((path, data))
    # Stage every file before replacing any previous result. A missing or
    # unwritable destination must not publish half of a successful check.
    staged = []
    try:
        for path, data in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                staged.append((Path(tmp.name), path))
                tmp.write(data.encode("utf-8"))
        for tmp, path in staged:
            os.replace(tmp, path)
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
