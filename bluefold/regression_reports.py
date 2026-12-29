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
    lines = ["pomi regression  " + report["status"].upper(), _counts(report), ""]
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


def markdown(report):
    if report["status"] == "invalid":
        return "# pomi regression\n\n**INVALID**\n\nCheck the inputs and regression policy before retrying.\n"
    lines = ["# pomi regression", "", f"**{report['status'].upper()}**", "", _counts(report), "",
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
    lines.extend(["", "This check compares recorded results. Review the evidence before deployment."])
    return "\n".join(lines) + "\n"


def junit(report):
    checks = report.get("checks", [dict(id="input", status="inconclusive", message="Invalid inputs or policy.")])
    suite = ET.Element("testsuite", name="pomi regression", tests=str(len(checks)),
                       failures=str(sum(c["status"] == "failed" for c in checks)),
                       errors=str(sum(c["status"] == "inconclusive" for c in checks)))
    for check in checks:
        test = ET.SubElement(suite, "testcase", classname="pomi.regression", name=check["id"])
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
        data = render(report)
        if path.is_symlink() or any(path.resolve() == p.resolve() or
                                    (path.exists() and p.exists() and os.path.samefile(path, p)) for p in protected):
            raise Problem("Use distinct report paths separate from the inputs.")
        if path.exists() and not path.is_file():
            raise Problem("Choose regular files for reports.")
        if path.exists() and path.stat().st_size:
            # Rerunning CI in the same directory can replace a previous report.
            # A typo must not replace a project file or an unrelated document.
            prefix = (b"# pomi regression\n\n**" if render is markdown else
                      b'<testsuite name="pomi regression" tests="')
            with path.open("rb") as file:
                # Keep CI reruns working with reports produced before the rename.
                headers = tuple(prefix.replace(b"pomi", name) for name in (b"pomi", b"Bluefold", b"Loopomi"))
                if not file.read(max(map(len, headers))).startswith(headers):
                    raise Problem("Choose new output files or existing pomi reports.")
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
