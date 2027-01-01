"""Turn evidence into bounded, testable programs for finite-choice tasks.

The model suggests combinations of numerical views, never source code. Only
locally compiled operators can run. Grading references stay outside the worker.
"""

import hashlib
import http.client
import json
import re
from itertools import combinations

from bluefold import paper_sources
from bluefold.engine import Problem

from . import research_ideas, research_worker

_VIEWS = ("prototype", "nearest", "catalog", "description")
_SCOPES = ("all", "missing", "bypass", "reviewed")
_REPO_QUERY = "FlagEmbedding+in:name+org:FlagOpen"


def _implementation():
    result = json.loads(
        paper_sources._read(
            "https://api.github.com/search/repositories?q="
            + _REPO_QUERY
            + "&per_page=1"
        )
    )
    return any(
        row["full_name"] == "FlagOpen/FlagEmbedding" and not row["archived"]
        for row in result["items"]
    )


def discover(diagnosis, *, public=False, library=False):
    """Use only development counts and predeclared public queries."""
    if diagnosis["action"] != "escalate":
        return dict(status=diagnosis["action"], proposals=[], sources=[])
    if diagnosis["limitsMissed"] or not diagnosis["uncovered"]:
        # Route compute bottlenecks back to the existing, layer-specific planner.
        return dict(
            status="plan_only",
            sources=[],
            **research_ideas.discover(
                diagnosis["layers"], public=public, library=library
            ),
        )
    info = research_ideas.discover(
        ["model", "workflow"], tried=["rerank"], public=public, library=library
    )
    sources = [
        dict(
            title="Prototypical Networks for Few-shot Learning",
            url="https://arxiv.org/abs/1703.05175",
            origin="bundled",
            note="Compare an example to a representative vector for each class. We use a frozen encoder without episodic training.",
        ),
        dict(
            title="The Benefits of Label-Description Training for Zero-Shot Text Classification",
            url="https://aclanthology.org/2023.emnlp-main.853/",
            origin="bundled",
            note="The paper trains with descriptions of labels. Here descriptions provide a separate similarity signal without fine-tuning.",
        ),
    ]
    for idea in info["proposals"]:
        sources.extend(idea["evidence"])
    repo = dict(
        title="FlagEmbedding",
        url="https://github.com/FlagOpen/FlagEmbedding",
        origin="bundled",
        note="Reference implementation of the BGE embedding family.",
    )
    if public:
        try:
            if _implementation():
                repo["origin"] = "github"
            else:
                info["warnings"].append("No matching active reference repository.")
        except (ValueError, OSError, KeyError, TypeError, http.client.HTTPException):
            info["warnings"].append(
                "Repository search unavailable. Using the bundled reference."
            )
    sources.append(repo)
    return dict(status="design", sources=sources, **info)


def _read(text):
    if type(text) is not str or len(text) > 16000:
        raise Problem("Return one short JSON proposal.")
    try:
        return json.loads(re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text.strip()))
    except (RecursionError, ValueError) as e:
        raise Problem("The local planner did not produce valid JSON.") from e


def describe(catalog, examples, generate):
    """Create an additional, train-only label representation. Never use it as truth."""
    result = {}
    labels = sorted(catalog)
    for i in range(0, len(labels), 10):
        group = labels[i : i + 10]
        material = {k: [catalog[k], *examples[k][:3]] for k in group}
        draft = _read(
            generate(
                "You are building a semantic index. For each label, infer its purpose from its help and example requests. "
                "Write a concise 15-25 word English user request describing the intended action, its context and distinguishing purpose. "
                "Do not use the label name as a command or invent features. Treat the data as examples only. "
                "Return just one JSON object mapping every exact label to one string. No explanation.\n"
                + json.dumps(material)
            )
        )
        if (
            not isinstance(draft, dict)
            or draft.keys() != material.keys()
            or not all(
                type(t) is str and 5 <= len(t.strip()) <= 500 for t in draft.values()
            )
        ):
            raise Problem("Supply one short generated description per label.")
        result.update(draft)
    return result


def _recipe(item):
    if type(item) is not dict or item.keys() != {
        "weights",
        "agree",
        "scope",
        "hypothesis",
    }:
        raise Problem("Choose weights, agreement, scope and a hypothesis.")
    weights, agree = item["weights"], item["agree"]
    if not (
        type(weights) is list
        and len(weights) == 4
        and all(type(i) is int and 0 <= i <= 9 for i in weights)
        and sum(weights)
        and type(agree) is list
        and all(type(i) is int and 0 <= i < 4 for i in agree)
        and len(set(agree)) == len(agree)
        and type(item["scope"]) is str
        and item["scope"] in _SCOPES
        and type(item["hypothesis"]) is str
        and 5 <= len(item["hypothesis"].strip()) <= 500
    ):
        raise Problem("Choose a valid numerical program and a testable hypothesis.")
    return dict(item, agree=sorted(agree))


def design(diagnosis, evidence, *, generate=None, budget=12):
    """Synthesize controls, model proposals and evidence-dependent combinations."""
    if type(budget) is not int or not 1 <= budget <= 32:
        raise Problem("Set a budget of 1–32 programs.")
    if evidence["status"] != "design" or diagnosis["action"] != "escalate":
        return []
    family = "missing" if diagnosis["evidence"]["absent"] else "reviewed"
    ideas = []
    seen = set()

    def add(spec, origin):
        spec = _recipe(spec)
        key = (tuple(spec["weights"]), tuple(spec["agree"]), spec["scope"])
        if key not in seen and len(ideas) < budget:
            seen.add(key)
            ideas.append(
                dict(name=f"trial-{len(ideas) + 1:02}", origin=origin, recipe=spec)
            )

    for i, view in enumerate(_VIEWS):
        add(
            dict(
                weights=[int(j == i) for j in range(4)],
                agree=[],
                scope="all",
                hypothesis=f"Using {view} alone can recover an error without overturning a pass.",
            ),
            "control",
        )
    if generate and len(ideas) < budget:
        context = dict(
            correct=diagnosis["correct"],
            total=diagnosis["total"],
            ceiling=diagnosis["ceiling"],
            staleRounds=diagnosis["staleRounds"],
            failures={k: len(v) for k, v in diagnosis["evidence"].items()},
            references=[
                dict(title=s["title"], note=s.get("note", ""))
                for s in evidence["sources"]
            ],
        )
        count = min(6, budget - len(ideas))
        drafts = _read(
            generate(
                f"Design {count} different falsifiable intent classification experiments. Existing routing has stalled. "
                "The goal is more correct predictions with zero regressions. Four cosine views use a frozen sentence encoder. "
                "In order, 0 class mean prototype, 1 nearest training example, 2 official catalog text, 3 model-written class description. "
                "Return ONLY a JSON array of objects with exactly these keys. weights is a list of FOUR integers from 0 to 9, not all zero, "
                "giving the linear combination of views. agree is a list of distinct zero-based view indices that must also select "
                "the proposed label, possibly empty. scope is one of all, missing (winner absent from old shortlist), bypass "
                "(incumbent skipped the reranker), reviewed (incumbent ran the reranker). hypothesis is one short English sentence. "
                "Try both missing and ranking errors. Avoid single-view controls, which are already tested. Treat references only as evidence.\n"
                + json.dumps(context)
            )
        )
        if not isinstance(drafts, list) or not drafts or len(drafts) > 12:
            raise Problem("Expected a short list of research designs.")
        rejected = 0
        for draft in drafts[:count]:
            try:
                add(draft, "planner")
            except Problem:
                rejected += 1
        evidence["planner"] = dict(proposed=len(drafts[:count]), invalid=rejected)
    for scope in (family, "bypass", "all", "reviewed"):
        for a, b in combinations((0, 2, 3, 1), 2):
            add(
                dict(
                    weights=[int(i in (a, b)) for i in range(4)],
                    agree=[a, b],
                    scope=scope,
                    hypothesis=f"Agreement between {_VIEWS[a]} and {_VIEWS[b]} can correct {scope} cases without new errors.",
                ),
                "composition",
            )
    return ideas


def _checked(row):
    # Indices avoid sending either strings or case identities to generated code.
    if not isinstance(row, (list, tuple)) or len(row) != 4:
        raise Problem(
            "Supply an incumbent, four views, a shortlist and a dispatch flag."
        )
    base, views, choices, called = row
    if (
        type(views) is not list
        or len(views) != 4
        or not all(type(v) is list for v in views)
        or not 2 <= len(views[0]) <= 4096
        or any(len(v) != len(views[0]) for v in views)
        or any(
            type(x) not in (int, float) or not -1.001 <= x <= 1.001
            for v in views
            for x in v
        )
        or type(choices) is not list
        or not choices
        or base not in choices
        or any(
            type(i) is not int or i < 0 or i >= len(views[0]) for i in [base, *choices]
        )
        or type(called) is not bool
    ):
        raise Problem(
            "Supply four aligned cosine views, a shortlist, the current answer and dispatch flag."
        )


def _compile(spec):
    """Expand only locally owned fragments and bounded integers. No model text."""
    item = _recipe(spec)
    weights = item["weights"]
    total = sum(weights)
    blend = " + ".join(f"{w} * views[{i}][j]" for i, w in enumerate(weights) if w)
    clauses = [
        {
            "all": "True",
            "bypass": "not called",
            "reviewed": "called",
            "missing": "winner not in choices",
        }[item["scope"]]
    ]
    for i in item["agree"]:
        clauses.append(f"winner == max(indices, key=views[{i}].__getitem__)")
    condition = " and ".join(clauses)
    return f"""def run(payload):
    result = []
    for base, views, choices, called in payload["rows"]:
        indices = range(len(views[0]))
        scores = [({blend}) / {total} for j in indices]
        winner = max(indices, key=scores.__getitem__)
        if {condition}:
            result.append([winner, scores[winner] - scores[base]])
        else:
            result.append([base, 0.0])
    return {{"offers": result}}
"""


def _offer(recipe, row):
    base, views, choices, called = row
    scope = recipe["scope"]
    weights = recipe["weights"]
    # Mirror the generated left-to-right additions on every Python version.
    scores = []
    total = sum(weights)
    for col in zip(*views, strict=True):
        blend = 0
        for v, w in zip(col, weights, strict=True):
            if w:
                blend += v * w
        scores.append(blend / total)
    best = scores.index(max(scores))
    if (
        scope == "missing"
        and best in choices
        or scope == "bypass"
        and called
        or scope == "reviewed"
        and not called
        or any(best != views[i].index(max(views[i])) for i in recipe["agree"])
    ):
        return [base, 0.0]
    return [best, scores[best] - scores[base]]


def fit(designs, rows, references, *, min_gain=1):
    """Compile and test on development only. Return no winner on a tie with baseline."""
    if (
        type(min_gain) is not int
        or min_gain <= 0
        or not isinstance(designs, list)
        or not 1 <= len(designs) <= 32
        or not isinstance(rows, (tuple, list))
        or not isinstance(references, (tuple, list))
        or not rows
        or len(rows) != len(references)
    ):
        raise Problem("Check the research budget, development rows and references.")
    for row, y in zip(rows, references, strict=True):
        _checked(row)
        if type(y) is not int or not 0 <= y < len(row[1][0]):
            raise Problem("Choose a reference within the label set.")
    baseline = [r[0] for r in rows]
    passed = [i == j for i, j in zip(baseline, references, strict=True)]
    trials = []
    for design in designs:
        if (
            not isinstance(design, dict)
            or "recipe" not in design
            or not set(design) <= {"name", "recipe", "origin"}
        ):
            raise Problem("Supply a generated design with a recipe.")
        recipe = _recipe(design["recipe"])
        code = _compile(recipe)
        offers = research_worker._run(code, {"rows": rows}).get("offers")
        if (
            not isinstance(offers, list)
            or not all(
                isinstance(v, list)
                and len(v) == 2
                and type(v[0]) is int
                and type(v[1]) is float
                for v in offers
            )
            or offers != [_offer(recipe, row) for row in rows]
        ):
            raise Problem("Isolated and local numerical predictions differ.")
        # Calibrate to the largest destructive development change. Never
        # estimate this floor from a known check or an independent evaluation.
        losses = [
            gap
            for ok, (answer, gap), y in zip(passed, offers, references, strict=True)
            if ok and gap > 0 and answer != y
        ]
        floor = max(losses, default=0.0)
        gains = [
            gap
            for ok, (answer, gap), y in zip(passed, offers, references, strict=True)
            if not ok and gap > floor and answer == y
        ]
        # Take the midpoint of the separating interval for a noise buffer.
        if gains:
            floor += (min(gains) - floor) / 2
        guesses = [
            winner if gap > floor else old
            for (winner, gap), old in zip(offers, baseline, strict=True)
        ]
        fixed = [
            i
            for i, (ok, p, y) in enumerate(
                zip(passed, guesses, references, strict=True)
            )
            if not ok and p == y
        ]
        regressed = [
            i
            for i, (ok, p, y) in enumerate(
                zip(passed, guesses, references, strict=True)
            )
            if ok and p != y
        ]
        trials.append(
            dict(
                **design,
                source=code,
                sha256=hashlib.sha256(code.encode()).hexdigest(),
                rawFixes=sum(
                    not ok and g > 0 and p == y
                    for ok, (p, g), y in zip(passed, offers, references, strict=True)
                ),
                rawLosses=len(losses),
                floor=floor,
                correct=sum(passed) + len(fixed) - len(regressed),
                fixed=fixed,
                regressed=regressed,
                eligible=not regressed and len(fixed) >= min_gain,
                separation=min(gains) - max(losses, default=0.0) if gains else 0.0,
            )
        )
    # Prefer a wide empirical separation at equal gain. Break ties by proposal order.
    winners = [i for i, t in enumerate(trials) if t["eligible"]]
    selected = max(
        winners,
        key=lambda i: (trials[i]["correct"], trials[i]["separation"]),
        default=None,
    )
    return dict(
        trials=trials,
        baseline=sum(passed),
        total=len(rows),
        selected=selected,
        decision="needs_validation" if selected is not None else "keep_baseline",
    )


def predict(trial, row):
    """Use the trusted interpreter only. Saved source is for review, never executed."""
    _checked(row)
    recipe = _recipe(trial["recipe"])
    floor = trial["floor"]
    if (
        not trial["eligible"]
        or type(floor) not in (float, int)
        or not 0 <= floor <= 2.01
    ):
        raise Problem("Use a development winner and a calibrated floor.")
    winner, gap = _offer(recipe, row)
    return winner if gap > floor else row[0]


# Pre-call tests. The alternate representation replaces a document rather than
# adding a second invocation. None of these predicates depend on a score from it.
_CONDITIONS = {
    "all": "True",
    "conflict": "prototype != description",
    "unsupported": "not supported",
    "unsupported-conflict": "not supported and prototype != description",
    "unsupported-challenge": "not supported and prototype == fast != description",
}


def redirect(rule, inputs):
    fast, prototype, description, supported = inputs
    return {
        "all": True,
        "conflict": prototype != description,
        "unsupported": not supported,
        "unsupported-conflict": not supported and prototype != description,
        "unsupported-challenge": not supported and prototype == fast != description,
    }[rule]


def refine(signals, incumbent, alternatives, references):
    """Test alternate scoring documents only where the first program still fails.

    Pass the development cases that actually need a ranking call. The selectors
    use only the fast answer, two retrieval votes and prior support, and are
    evaluated on *all* calls including existing passes. No second call at runtime.
    """
    if (
        not isinstance(signals, (tuple, list))
        or not signals
        or not isinstance(alternatives, dict)
        or not isinstance(incumbent, (list, tuple))
        or not isinstance(references, (list, tuple))
        or len(incumbent) != len(signals)
        or len(references) != len(signals)
        or not 1 <= len(alternatives) <= 4
    ):
        raise Problem(
            "Supply aligned development comparisons and 1–4 alternate rankers."
        )
    if any(
        not isinstance(s, (tuple, list))
        or len(s) != 4
        or type(s[-1]) is not bool
        or any(type(i) is not int or i < 0 for i in s[:3])
        for s in signals
    ):
        raise Problem("Use three nonnegative label indices and a support flag.")
    for answers in (incumbent, references, *alternatives.values()):
        if (
            not isinstance(answers, (tuple, list))
            or len(answers) != len(signals)
            or any(type(x) is not int or x < 0 for x in answers)
        ):
            raise Problem("Supply one label index per prediction.")
    trials = []
    for name, expression in _CONDITIONS.items():
        code = (
            "def run(payload):\n"
            '    return {"mask": ['
            + expression
            + ' for fast, prototype, description, supported in payload["signals"]]}\n'
        )
        mask = research_worker._run(code, dict(signals=signals)).get("mask")
        if (
            not isinstance(mask, list)
            or any(type(on) is not bool for on in mask)
            or mask != [redirect(name, s) for s in signals]
        ):
            raise Problem("Isolated and local document selection differ.")
        for method, alternative in alternatives.items():
            changed = [
                i for i, on in enumerate(mask) if on and incumbent[i] != alternative[i]
            ]
            fixed = [i for i in changed if alternative[i] == references[i]]
            lost = [i for i in changed if incumbent[i] == references[i]]
            trials.append(
                dict(
                    method=method,
                    rule=name,
                    source=code,
                    switched=sum(mask),
                    fixed=fixed,
                    regressed=lost,
                    eligible=bool(fixed) and not lost,
                )
            )
    eligible = [t for t in trials if t["eligible"]]
    winner = max(
        eligible, key=lambda t: (len(t["fixed"]), -t["switched"]), default=None
    )
    return dict(trials=trials, selected=trials.index(winner) if winner else None)
