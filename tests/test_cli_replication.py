"""Keep the alternate wording panel aligned with its public offline fixtures."""

import re

from examples.improvement import (
    assistant,
    cli_benchmark_reader,
    cli_replication,
    cli_tasks,
    cli_workflows,
)
from yoomi import benchmark


def test_alternate_requests_preserve_all_workflow_clause_ids_and_nothing_else():
    originals = cli_tasks.requests() + cli_workflows.requests()
    rows = cli_replication.requests()
    assert [r["id"] for r in rows] == [r["id"] for r in originals]
    assert len({r["id"] for r in rows}) == len(rows) == 43
    assert (
        len(
            {
                r["id"].rsplit("-", 1)[0] if r["id"].startswith("work-") else r["id"]
                for r in rows
            }
        )
        == 34
    )
    assert all(set(r) == {"id", "input"} and r["input"].strip() for r in rows)
    rows[0].clear()
    assert cli_replication.requests()[0]["id"] == "work-01-0"


def test_no_direct_command_names_or_cli_invocations():
    labels = [step for task in cli_tasks._tasks() for step in task["expected"]]
    labels.extend(task["expected"] for task in cli_workflows._tasks())
    for row, label in zip(cli_replication.requests(), labels, strict=True):
        assert label not in re.findall(r"\w+", row["input"].casefold())
        assert "--" not in row["input"]


def test_distinct_from_public_training_and_development_and_original_workflows():
    source = assistant.training_cases(include_validation=False)
    replicas = [
        dict(id="replica-" + row["id"], input=row["input"])
        for row in cli_replication.requests()
    ]
    for rows in (
        source["training"],
        source["development"],
        cli_benchmark_reader.requests(),
    ):
        assert not benchmark.separation(dict(public=rows, replica=replicas))[
            "nearPairs"
        ]
