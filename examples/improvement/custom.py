"""Fit a library request router on CPU under two per-request work limits."""

import re

from yoomi.experiment import Case, Goal, run

TRAINING = {
    "loans": ("Renew borrowed books", "Dispute overdue fines", "Reserve a title"),
    "facilities": ("Quiet study rooms", "Printer paper jam", "Broken locker key"),
    "digital": ("Download an ebook", "Reset portal password", "Stream archive videos"),
}

DEVELOPMENT = [
    Case("d1", "Can I renew my novels?", "loans"),
    Case("d2", "Where are the quiet rooms?", "facilities"),
    Case("d3", "My password expired", "digital"),
    Case("d4", "Why was I charged overdue fines?", "loans"),
    Case("d5", "The locker is stuck", "facilities"),
    Case("d6", "Can I stream documentaries?", "digital"),
]


def terms(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def fit(per_desk):
    """Index prior requests and route by highest Jaccard similarity."""
    index = [
        (terms(request), desk)
        for desk, requests in TRAINING.items()
        for request in requests[:per_desk]
    ]

    def predict(text):
        query = terms(text)
        best, route, comparisons = 0, "unknown", 0
        for words, desk in index:
            comparisons += 1
            similarity = len(query & words) / len(query | words)
            if similarity > best:
                best, route = similarity, desk
        return {"desk": route, "comparisons": comparisons}

    return predict


# Predeclare both budgets and use separate unseen requests for each check.
def small_check():
    return [
        Case("s1", "How do I download another ebook?", "digital"),
        Case("s2", "I borrowed three guides yesterday", "loans"),
        Case("s3", "The lobby printer needs paper", "facilities"),
        Case("s4", "What is my portal username?", "digital"),
        Case("s5", "Can I reserve a copy until tomorrow?", "loans"),
        Case("s6", "I lost my locker key", "facilities"),
    ]


def large_check():
    return [
        Case("l1", "Can I get an ebook on my tablet?", "digital"),
        Case("l2", "Where can we study after lunch?", "facilities"),
        Case("l3", "How do I dispute this fee?", "loans"),
        Case("l4", "The printer stopped working", "facilities"),
        Case("l5", "Please reserve the newest mystery", "loans"),
        Case("l6", "Is the film archive online?", "digital"),
    ]


def experiment(limit, validation):
    """Require at least ten percentage points more accuracy within the work limit."""
    return run(
        fit(1),
        {"two-per-desk": lambda: fit(2), "three-per-desk": lambda: fit(3)},
        development=DEVELOPMENT,
        validation=validation,
        goal=Goal(maximums={"maxComparisons": limit}, min_gain=10),
        budget=2,
        check=lambda prediction, expected: prediction["desk"] == expected,
        metrics=lambda predictions: {
            "maxComparisons": max(p["comparisons"] for p in predictions)
        },
    )


if __name__ == "__main__":
    for limit, validation in [(6, small_check), (9, large_check)]:
        report = experiment(limit, validation)
        check = report["validation"]
        print(
            f"Up to {limit} comparisons per request  {report['selected']}  {report['decision']}"
        )
        for trial in report["history"]:
            score = trial["metrics"]
            reason = ", ".join(trial["reasons"]) or "accepted"
            print(
                f"  {trial['name']}  {score['correct']}/{score['total']} development  {reason}"
            )
        if check:
            before, after = check["baseline"], check["metrics"]
            print(
                f"  Held out  {before['correct']} -> {after['correct']} of {after['total']} correct"
            )
