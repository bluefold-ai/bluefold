"""Run date parsers on small, synthetic imports with a shared local history."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from yoomi.experiment import Case, History, run

INVOICES = {"field": "invoice date", "format": "csv", "region": "US"}


def parser(*formats):
    def predict(text):
        for pattern in formats:
            try:
                return datetime.strptime(text, pattern).date().isoformat()
            except ValueError:
                continue
        return text  # Keep existing ISO dates intact.

    return predict


HISTORICAL = {
    "month-first-slash": lambda: parser("%m/%d/%Y"),
    "month-first": lambda: parser("%m/%d/%Y", "%m-%d-%Y"),
}
LOCAL = {"day-first": lambda: parser("%d/%m/%Y", "%d-%m-%Y"), **HISTORICAL}


def domestic_check():
    return [
        Case("v1", "2025-03-06", "2025-03-06"),
        Case("v2", "11-23-2025", "2025-11-23"),
        Case("v3", "06/02/2025", "2025-06-02"),
    ]


def overseas_check():
    return [
        Case("v1", "2025-10-17", "2025-10-17"),
        Case("v2", "25/04/2025", "2025-04-25"),
        Case("v3", "03-08-2025", "2025-08-03"),
    ]


def reports():
    with TemporaryDirectory() as folder:
        memory = Path(folder) / "dates.json"

        def history(project, context):
            return History(project, "iso-date-v1", memory, context=context)

        def learn(project, context, *pairs):
            cases = [Case(str(i), text, iso) for i, (text, iso) in enumerate(pairs)]
            run(
                str,
                HISTORICAL,
                development=cases,
                history=history(project, context),
                budget=2,
            )

        # Two suppliers used both month-first formats. A booking import used neither.
        learn(
            "paper",
            INVOICES,
            ("04/20/2024", "2024-04-20"),
            ("08-05-2024", "2024-08-05"),
        )
        learn(
            "tools",
            INVOICES,
            ("11/03/2024", "2024-11-03"),
            ("02-29-2024", "2024-02-29"),
        )
        learn(
            "booking",
            {"field": "arrival", "format": "json", "region": "US"},
            ("30/06/2024", "2024-06-30"),
            ("13-01-2024", "2024-01-13"),
        )

        domestic = run(
            str,
            LOCAL,
            development=[
                Case("d1", "2025-01-30", "2025-01-30"),
                Case("d2", "10/12/2025", "2025-10-12"),
                Case("d3", "04-18-2025", "2025-04-18"),
            ],
            history=history("ink", INVOICES),
            budget=1,
            validation=domestic_check,
        )
        overseas = run(
            str,
            LOCAL,
            development=[
                Case("d1", "2025-07-03", "2025-07-03"),
                Case("d2", "01/09/2025", "2025-09-01"),
                Case("d3", "28-02-2025", "2025-02-28"),
            ],
            history=history("fabric", {**INVOICES, "region": "GB"}),
            budget=2,
            validation=overseas_check,
        )
        return domestic, overseas


if __name__ == "__main__":
    for label, report in zip(("Domestic", "Overseas"), reports(), strict=True):
        plan = report["plan"]
        match = plan["applicability"]
        print(label, match["decision"], report["decision"])
        first = plan["transfer"][0]
        support = plan["evidence"][first]
        print(
            f"  {first} qualified on {support['accepted']}/{support['projects']} voting projects"
        )
        print(
            "  Source similarity",
            ", ".join(
                f"{s['similarity']:.0%} ({s['reason']})" for s in match["sources"]
            ),
        )
        print("  Planned", " -> ".join(plan["transfer"]))
        print("  Tried  ", " -> ".join(row["name"] for row in report["history"]))
        if "fallback" in report:
            print(
                "  Returned to local choices", ", ".join(report["fallback"]["reasons"])
            )
        check = report["validation"]
        if check:
            score = check["metrics"]
            print(
                f"  Held out  {check['baseline']['correct']} -> {score['correct']}/{score['total']}"
            )
