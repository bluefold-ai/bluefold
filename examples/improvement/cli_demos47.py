"""Generate CLI demonstrations from retired workflows and check their effects.

The original wordings, replicas and the retired P43 panel are training data.
A group is one whole workflow in one rendering. Only the prompt goes to a
predictor. Its output can select a registered command but never supply flags,
paths or code to the execution fixture.
"""

from concurrent.futures import ThreadPoolExecutor

from . import cli_acceptance43, cli_ledger43, cli_metric_execution
from .cli_discovery import _catalog

# Context comes from the same pool for every task. Never select it by label.
_CONTEXT = (
    "I'm preparing our project handoff. Here's the only step I need now.",
    "We can discuss retraining later. For the current request, please focus on this.",
    "I have the dashboard open already. The next thing I need is the following.",
    "We can look at team usage next week. For now I need help with this request.",
    "The release notes can wait. Please help with this item first.",
    "I'm working through a checklist for a colleague. Here's the current item.",
    "Our last project is archived. For this project I have the following request.",
    "We already finished the environment setup. Here is what I need next.",
)


def _panels():
    prior = [
        dict(id=k, input=c.request, expected=c.action.split()[0], task=k)
        for k, c in cli_acceptance43._cases().items()
    ]
    return dict(**cli_ledger43.panels(), prior=prior)


def demos():
    """Keep seed identities explicit so variants stay on the same split."""
    rows = []
    for panel, seeds in _panels().items():
        for variant in ("seed", "context"):
            prefix = f"demo47/{panel}/{variant}/"
            for seed in seeds:
                source = panel + "/" + seed["id"]
                text = seed["input"]
                if variant == "context":
                    # Choose independent of the expected answer and table order.
                    index = int(cli_ledger43._digest(text)[:8], 16) % len(_CONTEXT)
                    text = _CONTEXT[index] + " " + text[0].upper() + text[1:]
                rows.append(
                    dict(
                        id=prefix + seed["id"],
                        input=text,
                        expected=seed["expected"],
                        group=prefix + seed["task"],
                        source=source,
                        variant=variant,
                    )
                )
    return rows


def _groups(choices):
    rows = demos()
    catalog = _catalog()
    if (
        not isinstance(choices, dict)
        or choices.keys() != {r["id"] for r in rows}
        or any(type(v) is not str or v not in catalog for v in choices.values())
    ):
        raise ValueError("Submit one known command per demonstration step.")
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    for group, steps in groups.items():
        task = group.split("/")[-1]
        commands = tuple(choices[r["id"]] for r in steps)
        match = commands == tuple(r["expected"] for r in steps)
        yield (task.split("-")[0], task, commands), steps, match


def _record(row, prediction, receipt):
    return dict(
        group=row["group"],
        expected=row["expected"],
        prediction=prediction,
        passed=receipt is not None,
        receipt=receipt,
        sha256=cli_ledger43._digest([row, prediction, receipt]),
    )


def execute(choices):
    """Run matching workflows once per distinct fixture and command tuple.

    A wrong step rejects its entire group before execution. Wordings do not
    change the fixture, so identical action sequences share a receipt.
    """
    groups = list(_groups(choices))
    jobs = list(dict.fromkeys(job for job, _, match in groups if match))
    workflows = [job for job in jobs if job[0] != "accept"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = dict(
            zip(
                workflows,
                pool.map(cli_metric_execution._execute, workflows),
                strict=True,
            )
        )
    # The prior grader expects the complete panel. Select an actual submitted
    # answer per fixture, preferring a match if either wording was correct.
    prior = {}
    for (kind, task, commands), _, match in groups:
        if kind == "accept" and (match or task not in prior):
            prior[task] = commands[0]
    results = cli_acceptance43.evaluate(prior)
    receipts.update({job: results[job[1]] for job in jobs if job[0] == "accept"})
    evidence = {
        row["id"]: _record(row, choices[row["id"]], receipts[job] if match else None)
        for job, steps, match in groups
        for row in steps
    }
    validate(choices, evidence)
    return evidence


def _check_prior(case, receipt):
    label = case.action.split()[0]
    expected = dict(
        expected=label,
        prediction=label,
        passed=True,
        stage="passed",
        source="tests/" + case.source,
        expectedExit=case.exit,
        exitCode=case.exit,
    )
    if cli_ledger43._digest(receipt) != cli_ledger43._digest(expected):
        raise ValueError("Missing or inconsistent retired workflow evidence.")


def validate(choices, evidence):
    """Recheck submissions and recorded outcomes offline, never running the CLI."""
    groups = list(_groups(choices))
    if not isinstance(evidence, dict) or evidence.keys() != choices.keys():
        raise ValueError("Expected complete demonstration evidence.")
    cli_acceptance43._assets()
    prior = cli_acceptance43._cases()
    fixtures = cli_ledger43.Ledger().fixtures
    seen = {}
    try:
        for job, steps, match in groups:
            kind, task, _ = job
            receipt = None
            if match:
                receipt = evidence[steps[0]["id"]]["receipt"]
                if seen.setdefault(job, receipt) != receipt:
                    raise ValueError("Inconsistent receipts for repeated workflows.")
                if kind == "accept":
                    _check_prior(prior[task], receipt)
                elif not cli_ledger43._check(receipt, job, fixtures[task]):
                    raise ValueError("Expected a verified CLI workflow.")
            for row in steps:
                key = row["id"]
                expected = _record(row, choices[key], receipt)
                if cli_ledger43._digest(evidence[key]) != cli_ledger43._digest(
                    expected
                ):
                    raise ValueError("Changed demonstration or workflow evidence.")
    except (IndexError, KeyError, TypeError) as e:
        raise ValueError("Malformed demonstration evidence.") from e
