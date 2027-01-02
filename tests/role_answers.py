"""Scripted provider responses for the public exercises, shared with the desktop smoke test."""

_ANSWERS = {
    "Fresh correct answers increased by at least 5": (True, False, True),
    "Every fresh answer was correct": (False, False, True),
    "No previous fresh pass was lost": (False, True, False),
    "Every paired speedup was at least 1.45x": (True, True, True),
    "The scripts define a dev command": (False, True, False),
    "No predictions changed": (True, False, True),
    "Candidate throughput exceeded 30 articles/s": (True, False, False),
    "At least two more practice cases passed": (True, True, False),
    "No previous pass was lost": (False, True, False),
    "At least 80 percent of practice cases passed after training": (True, False, True),
}


def solve(case):
    first, second, third = _ANSWERS[case["requirements"][0]]
    action = {"inference": "C", "training": "A", "agent": "B", "project": "B"}[case["area"]]
    return dict(first=first, second=second, third=third, accept=first and second and third, nextAction=action)
