"""Read-only regression checks for recorded versions or independent JSONL files."""

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

from . import api, regression_gate, regression_inputs, regression_reports
from .engine import Problem

_EXIT = {"passed": 0, "failed": 1, "invalid": 2, "inconclusive": 3}
_INPUT_ERRORS = (OSError, ValueError, TypeError, LookupError, AttributeError, ArithmeticError, RuntimeError)
_NUMBERS = {
    "min_pass_rate": "candidate pass rate in percent (0 to 100). An explicit floor allows existing failures only",
    "deadline_ms": "maximum duration of each candidate request in milliseconds",
    "budget_usd": "maximum cost of each candidate request in USD",
    "max_p95_ms": "maximum candidate P95 duration in milliseconds",
    "max_tokens_per_pass": "maximum candidate tokens spent per passed task, including failed attempts",
    "max_cost_per_pass": "maximum candidate USD spent per passed task, including failed attempts",
}


def register(commands):
    _options(commands.add_parser("regression", help="check two agent versions for regressions locally or in CI"))


def _options(parser):
    parser.allow_abbrev = False
    parser.description = ("Compare two recorded JSONL files. With --project, use two existing version names instead. "
                          "Requires every candidate task to pass by default. New regressions always fail.")
    parser.epilog = "Exit codes: 0 passed, 1 failed, 2 invalid input or output, 3 inconclusive evidence."
    parser.set_defaults(call=run)
    parser.add_argument("--baseline", required=True, help="reference JSONL file or recorded version")
    parser.add_argument("--candidate", required=True, help="new JSONL file or recorded version")
    parser.add_argument("--project", help="read recorded versions from this local project")
    parser.add_argument("--plan-id", help="also verify the selected plan and its goal in the project")
    parser.add_argument("--stamp", help="require the exact comparison reviewed in the desktop app")
    policy = parser.add_argument_group("checks")
    policy.add_argument("--policy", help="flat TOML file with the checks below, using underscores for dashes")
    policy.add_argument("--require-checks", action=argparse.BooleanOptionalAction, default=None,
                        help="require identified, decisive external checks on both sides")
    for key, description in _NUMBERS.items():
        policy.add_argument("--" + key.replace("_", "-"), metavar="N", help=description)
    output = parser.add_argument_group("reports")
    output.add_argument("--json", action="store_true", help="print a single JSON report instead of text")
    output.add_argument("--show-case-ids", action="store_true", help="include affected case IDs in stdout only")
    output.add_argument("--markdown", metavar="FILE", help="write an aggregate Markdown summary")
    output.add_argument("--junit", metavar="FILE", help="write one JUnit test per regression rule")


def _policy(args):
    raw = None
    if args.policy is not None:
        path = Path(args.policy)
        try:
            if not path.is_file():
                raise Problem("Choose a regular TOML file for --policy.")
            with path.open("rb") as file:
                raw = file.read(65537)
        except (OSError, ValueError):
            raise Problem("Cannot read --policy. Use a UTF-8 TOML file with one setting per line.") from None
    return _rules(raw, args)


def _rules(raw, flags=None):
    rules = {}
    if raw is not None:
        if len(raw) > 65536:
            raise Problem("Keep the regression policy under 64 KiB.")
        try:
            rules = tomllib.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError, OverflowError):
            raise Problem("Cannot read --policy. Use a UTF-8 TOML file with one setting per line.") from None
        if not rules or rules.keys() - {*_NUMBERS, "require_checks"}:
            raise Problem("Use a nonempty policy with supported keys only. See yoomi regression --help.")
    for name in (*_NUMBERS, "require_checks"):
        value = getattr(flags, name, None)
        flag = "--" + name.replace("_", "-")
        if value is not None:
            if name in rules:
                raise Problem(f"Specify {flag} either in the policy or on the command line.")
            try:
                rules[name] = value if name == "require_checks" else float(value)
            except (ValueError, OverflowError):
                raise Problem(f"Give a number for {flag}.") from None
        if name in rules:
            value = rules[name]
            if name == "require_checks":
                if type(value) is not bool:
                    raise Problem("Use true or false for require_checks.")
            elif type(value) not in (int, float) or not 0 <= value < 2**53:
                raise Problem(f"Give {flag} a finite nonnegative number below 2^53.")
    if rules.get("min_pass_rate", 0) > 100:
        raise Problem("Give --min-pass-rate as a percentage from 0 to 100.")
    return rules


def _limits(rules):
    return {k: rules[k] for k in ("deadline_ms", "budget_usd", "require_checks") if k in rules}


def _score(args, rules):
    limits = _limits(rules)
    if args.project is None:
        if args.plan_id is not None or args.stamp is not None:
            raise Problem("--plan-id and --stamp require --project.")
        return regression_inputs.score_files(args.baseline, args.candidate, **limits)
    if not args.project.strip() or not (Path(args.project).expanduser() / "eval" / "traces.sqlite3").is_file():
        raise Problem("Open a Yoomi project with saved regression versions.")
    if args.stamp is not None and not re.fullmatch("[a-f0-9]{64}", args.stamp):
        raise Problem("Use the full comparison stamp from the desktop app.")
    try:
        return api.agent_scorecard(args.project, args.baseline, args.candidate, plan_id=args.plan_id,
                                   for_regression=True, **limits)
    except Problem as error:
        if error.code == "not_ready" and args.plan_id:
            raise Problem("Cannot verify this plan. Reopen the current comparison in Yoomi.") from None
        raise Problem("Cannot compare these versions. Check the project and choose two distinct versions.") from None


def _evaluate(card, rules, stamp=None):
    thresholds = {key: value for key, value in rules.items() if key not in ("deadline_ms", "budget_usd")}
    report = regression_gate.evaluate(card, **thresholds)
    report["policy"] = rules
    if stamp is not None and stamp != card["stamp"]:
        # Never describe results for changed evidence as the approved comparison.
        report["checks"].append(dict(id="snapshot", status="inconclusive",
                                     message="The comparison changed. Review the current evidence in Yoomi."))
        report["status"] = "inconclusive"
    report["exitCode"] = _EXIT[report["status"]]
    return report


def _check(args):
    rules = _policy(args)
    result = _evaluate(_score(args, rules), rules, args.stamp)
    return regression_reports.summarize(result, args.show_case_ids)


def review_data(baseline, candidate, policy=None):
    """Return the public CLI report and separate affected cases for local review."""
    if policy is not None and not isinstance(policy, str):
        raise Problem("Supply the regression policy as UTF-8 TOML text.")
    try:
        rules = _rules(policy.encode("utf-8") if policy is not None else None)
        card = regression_inputs.score_data(baseline, candidate, **_limits(rules))
        result = _evaluate(card, rules)
        return regression_reports.summarize(result, False), regression_reports.local_cases(card, result)
    except _INPUT_ERRORS:
        raise Problem("Cannot verify these inputs. Check the files and regression policy.") from None


def _invalid(message):
    return dict(schemaVersion=1, status="invalid", exitCode=_EXIT["invalid"], error=message)


def _emit(report, as_json):
    if as_json:
        print(json.dumps(report, allow_nan=False, sort_keys=True))
    elif "error" in report:
        print("yoomi regression: " + report["error"], file=sys.stderr)
    else:
        print(regression_reports.text(report))
    return report["exitCode"]


def run(args):
    try:
        report = _check(args)
    except Problem as error:
        report = _invalid(str(error))
    except _INPUT_ERRORS:
        report = _invalid("Cannot verify these inputs. Check the files and project records.")
    try:
        # Replace any previous green reports even if the inputs are now invalid.
        regression_reports.save(report, args)
    except Problem as error:
        report = _invalid(str(error))
    except (OSError, ValueError, RuntimeError):
        report = _invalid("Cannot write reports. Check output paths and permissions.")
    return _emit(report, args.json)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unrecognized arguments, including private
        # paths, and exits before callers can collect the JSON result.
        raise Problem("Check the arguments. Run yoomi regression --help for usage.")


def main(argv):
    parser = _Parser(prog="yoomi regression")
    _options(parser)
    seen = set()
    try:
        for token in argv:
            if token.startswith("--"):
                key = token.partition("=")[0]
                if key == "--no-require-checks":
                    key = "--require-checks"
                if key in seen:
                    raise Problem("Each regression option may be supplied only once.")
                seen.add(key)
        args = parser.parse_args(argv)
    except Problem as error:
        return _emit(_invalid(str(error)), "--json" in argv)
    return run(args)
