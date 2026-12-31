"""Learn to exclude the action or object the user wants to leave alone."""

import re
from collections import Counter

from bluefold.auto_improve import key
from bluefold.engine import Problem

from . import pair_experts

# (request, exclusion, connector, protected first, object only).
# Both orientations use the same frame and swap the two supported actions.
FRAMES = (
    ("Please {}", "leave {} alone", " and ", False, True),
    ("{}", "Keep {} unchanged", ", then ", True, True),
    ("How can I {}", "without touching {}", " ", False, True),
    ("please {}", "Leave {} alone", " and ", True, True),
    ("I want to {}", "not {}", ", ", False, False),
    ("{}", "Don't {}", ", instead ", True, False),
    ("Please {}", "do not {}", " but ", False, False),
    ("How do I {}", "rather than {}", " ", False, False),
    ("I need to {}", "instead of having to {}", " ", False, False),
    ("please {}", "Avoid trying to {}", ", ", True, False),
    ("Please {}", "Never {}", ". ", True, False),
    ("Please {}", "keep {} intact", " and ", False, True),
)
# Use phrase boundaries, never a list of task labels or command-specific nouns.
LEAD = re.compile(
    r"^(?:please |now |i now want to |can you help me |how can i |how do i |i need to )",
    re.I,
)
PARTICLE = frozenset("up off out on in down for into to".split())


def _actions(item):
    sources = []
    items = item["examples"]
    for left, right in zip(items[::2], items[1::2], strict=True):
        actions = []
        for ex in (left, right):
            request = ex["request"]
            body = LEAD.sub("", request.rstrip(".?!"))
            if not body.strip():
                raise Problem("Expected a supported action.")
            actions.append(body[0].lower() + body[1:])
        # A source with its own exclusion would give the reversal two scopes.
        if any(len(BOUNDARY(body.casefold())) != 1 for body in actions):
            continue
        if actions not in sources and key(actions[0]) != key(actions[1]):
            sources.append(actions)
    return sources


def _object(action):
    parts = action.split()
    return " ".join(parts[2:] if len(parts) > 1 and parts[1] in PARTICLE else parts[1:])


def _reversals(item):
    actions = _actions(item)
    if not actions:
        return
    for n, (ask, keep, join, reverse, objects) in enumerate(FRAMES):
        bodies = actions[n % len(actions)]
        others = [_object(s) for s in bodies] if objects else bodies
        if not all(key(s) for s in others) or key(others[0]) == key(others[1]):
            continue
        batch = []
        for i, label in enumerate(item["labels"]):
            target = ask.format(bodies[i])
            protected = keep.format(others[1 - i])
            parts = (protected, target) if reverse else (target, protected)
            prompt = join.join(parts) + ("?" if ask.startswith("How") else ".")
            batch.append(
                dict(
                    prompt=prompt,
                    label=label,
                    target=target,
                    protected=protected,
                    frame=n,
                )
            )
        yield batch


def _seen(plan, pairs):
    return {key(q) for q, _ in pairs} | {
        key(e["prompt"]) for item in plan for e in item["examples"]
    }


def contrasts(plan, exclude):
    """If either side collides, drop both. Keep the P13 controls unchanged."""
    seen = _seen(plan, exclude)
    result = []
    for item in plan:
        examples = []
        for batch in _reversals(item):
            keys = {key(e["prompt"]) for e in batch}
            if len(keys) == 2 and seen.isdisjoint(keys):
                examples.extend(batch)
                seen.update(keys)
        result.append(dict(item, scopeExamples=examples))
    return result


def _validated(plan, pairs):
    seen = _seen(plan, pairs)
    for item in plan:
        examples = item.get("scopeExamples")
        if (
            not isinstance(examples, list)
            or len(examples) > 2 * len(FRAMES)
            or len(examples) % 2
        ):
            raise Problem("Expected complete action reversals.")
        allowed = list(_reversals(item))
        for i in range(0, len(examples), 2):
            batch = examples[i : i + 2]
            if batch not in allowed or any(type(e["frame"]) is not int for e in batch):
                raise Problem(
                    "Expected an action and its reverse from supported requests."
                )
            for ex in batch:
                token = key(ex["prompt"])
                if token in seen:
                    raise Problem("Repeated action reversal.")
                seen.add(token)
                yield ex


# Only grammatical cues may enter the exported role model. Shorter prefixes
# let learned exclusions such as "without touching" cover other predicates.
CUES = frozenset(
    {
        "how can i",
        "how do i",
        "please",
        "i want to",
        "i need to",
        "leave",
        "keep",
        "never",
        "don't",
        "do not",
        "not",
        "avoid",
        "avoid trying to",
        "without",
        "without touching",
        "instead of",
        "rather than",
    }
)


def _cues(span):
    words = span.casefold().split(None, 3)
    for size in range(1, min(3, len(words)) + 1):
        phrase = " ".join(words[:size])
        if phrase in CUES:
            yield phrase


def train(plan, pairs):
    """Fit a shared linear role classifier using only the framing words.

    The same command can be requested or protected. Neither its name nor its
    arguments should predict its grammatical role.
    """
    active, protected = Counter(), Counter()
    total = 0
    for ex in _validated(plan, pairs):
        active.update(_cues(ex["target"]))
        protected.update(_cues(ex["protected"]))
        total += 1
    roles = pair_experts._weights(active, protected, total, total) if total else {}
    return dict(roles=roles, scopeExtra=total)


# A conjunction within a noun phrase ("the files and folders") must not
# split a protected object. Split before a marked clause or after its ending.
BOUNDARY = re.compile(
    r"[.!?;]\s+"
    r"|,\s*(?:(?:then|but|and|instead(?! of)) |(?=please |keep |leave |never |avoid |not |don't |do not |i |how ))"
    r"| (?:"
    r"(?:but|while|then|whereas) |(?=without |rather than |instead of )|(?<!do )(?=not (?!only ))"
    r"|and (?=please |leave |keep |don't |do not |avoid |never |i |how )"
    r"|(?:(?<= alone )|(?<= intact )|(?<= unchanged ))and )"
).split


def compile_roles(model):
    roles = model.get("roles")
    total = model.get("scopeExtra")
    if (
        type(total) is not int
        or not 0 <= total <= 2 * len(FRAMES) * len(model["experts"])
        or total % 2
        or not isinstance(roles, dict)
        or bool(roles) != bool(total)
        or any(
            k not in CUES or type(w) is not int or not 0 < abs(w) < 2**31
            for k, w in roles.items()
        )
    ):
        raise Problem("Invalid action role weights.")
    if not roles:
        return None
    negative = tuple(k + " " for k, w in roles.items() if w < 0)
    positive = {k + " ": w for k, w in roles.items() if w > 0}

    def score(span):
        for lead, weight in positive.items():
            if span.startswith(lead):
                return weight
        return 0

    def separate(text):
        if "’" in text:
            text = text.replace("’", "'")
        for marker in negative:
            if marker in text:
                break
        else:
            return text, ()
        targets, excluded = [], []
        for fragment in BOUNDARY(text):
            part = fragment.strip(" .?!;,")
            if not part:
                continue
            probe = part.removeprefix("please ").removeprefix("i ")
            # Do not interpret additive "not only" as exclusion.
            if probe.startswith(negative) and not probe.startswith("not only "):
                excluded.append(part)
            else:
                targets.append(part)
        if not excluded:
            return text, ()
        if len(targets) > 1:
            # Leave a tie to the original clause selector.
            scores = [score(t) for t in targets]
            best = max(scores)
            if best > 0 and scores.count(best) == 1:
                targets = [targets[scores.index(best)]]
        return ". ".join(targets), excluded

    return separate
