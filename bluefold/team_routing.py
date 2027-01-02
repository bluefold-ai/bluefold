"""Local team sizing and the boundaries of an approved round."""

import re

from .engine import Problem

_SMALL = re.compile(
    r"\b(?:typos?|spelling|punctuation|grammar|wording|docstring|broken link|unused import|indentation)\b"
    r"|^(?:rename|relabel)\b.+\bto\b"
    r"|^(?:set|change|update|bump)\b.+(?:\bto\s+|=\s*)(?:\d+|true|false)\b", re.I)
_ACTION = re.compile(
    r"^(?:add|build|change|create|design|extend|fix|implement|integrate|migrate|modify|optimi[sz]e|"
    r"refactor|remove|replace|rewrite|support|update|upgrade|write|benchmark|profile|test|document)"
    r"\s+(?!(?:it|this|that|everything)[.!]?$)\S", re.I)
_CHECK = re.compile(r"\b(?:tests?|benchmarks?|docs?|documentation|readme)\b", re.I)


def split_goal(goal):
    """Return a suggested size and independent work items. Length alone never adds workers."""
    text = "\n".join(line for line in goal.splitlines() if not line.lstrip().startswith((">", "“", '"'))).strip()
    parts = re.split(r"(?:\n+|[.,;]\s+|\s+(?:and|then|plus)\s+)", text, flags=re.I)
    items = [re.sub(r"^(?:[-*]|\d+[.)]|and|then|please)\s+", "", p.strip(), flags=re.I) for p in parts]
    actions = list(dict.fromkeys(p.rstrip(".") for p in items if _ACTION.match(p)))
    changes = [p for p in actions if not _CHECK.search(p) and not _SMALL.search(p)]
    if len(actions) >= 3 and changes:
        return 4, actions
    if len(changes) == 2:
        return 3, actions
    if len(parts) == 1 and len(text) <= 160 and _SMALL.search(items[0]):
        return 1, []
    return 2, []


def approved_manager(manager, workers):
    """Validate explicit first-stage dependencies and preserve the original two-wave format."""
    indexes = manager.get("reviewers") if isinstance(manager, dict) else None
    if (not isinstance(indexes, list) or len(indexes) >= len(workers)
            or any(type(i) is not int or not 0 <= i < len(workers) for i in indexes)
            or len(set(indexes)) != len(indexes)):
        raise Problem("Choose distinct reviewers and at least one member to work first.")
    if manager.keys() == {"reviewers"}:
        return dict(reviewers=list(indexes))
    if (manager.keys() != {"reviewers", "blind", "repair", "dependencies"}
            or type(manager["blind"]) is not bool or type(manager["repair"]) is not bool
            or not isinstance(manager["dependencies"], list) or len(manager["dependencies"]) != len(workers)):
        raise Problem("Review the manager settings and dependencies for each team member.")
    first = set(range(len(workers))) - set(indexes)
    for i, row in enumerate(manager["dependencies"]):
        if (not isinstance(row, list) or bool(row) != (i in indexes) or len(row) > len(first)
                or any(type(j) is not int or j not in first for j in row) or len(set(row)) != len(row)):
            raise Problem("Each reviewer must select one or more distinct members who work first.")
    if manager["blind"] and any(workers[i]["edit"] for i in indexes):
        raise Problem("Blind review requires read-only reviewers.")
    if manager["repair"] and (not manager["blind"] or not any(
            workers[j]["edit"] for row in manager["dependencies"] for j in row)):
        raise Problem("Automatic repair requires blind review of an editable assignment.")
    return dict(manager, reviewers=list(indexes), dependencies=[list(row) for row in manager["dependencies"]])


def request_limit(workers, manager):
    """One initial turn per member, optional tool calls, one possible repair pass and a summary."""
    from .team_tools import LIMIT

    total = len(workers) + sum(w.get("budget", LIMIT) for w in workers if w.get("tools"))
    if not manager or len(workers) == 1:
        return total
    if manager.get("repair"):
        dependencies = manager["dependencies"]
        editors = {j for row in dependencies for j in row if workers[j]["edit"]}
        total += len(editors) + sum(not editors.isdisjoint(row) for row in dependencies)
    return total + 1
