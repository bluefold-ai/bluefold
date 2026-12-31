"""Learn which clause is a request and distinguish the action and its object."""

import re
from collections import Counter

from bluefold.auto_improve import key
from bluefold.engine import Problem

from . import contrast_pairs, pair_experts, scope_experts

# (inverse relative gap, inverse override threshold)
MODES = {"intent": (4, 4), "intent_strict": (4, 2), "intent_wide": (2, 4)}
CONTROLS = {name: name + "_plain" for name in MODES}
METHODS = {**MODES, **{v: MODES[k] for k, v in CONTROLS.items()}}
# Adaptive methods store a separate inclusive percentage on every specialist.
GAPS = (10, 25, 40, 50, 75)
ROUTES = {"route": 4, "route_strict": 2}
CONTROLS.update({name: name + "_plain" for name in ROUTES})
ALL_METHODS = {
    **METHODS,
    **{m: (None, t) for k, t in ROUTES.items() for m in (k, CONTROLS[k])},
}


SCOPE = {"scope": "route", "scope_strict": "route_strict"}
ALL_METHODS.update({name: ALL_METHODS[base] for name, base in SCOPE.items()})


def _gap(item):
    value = item.get("gapPct")
    if type(value) is not int or value not in GAPS:
        raise Problem("Invalid expert routing percentage.")
    return value


# Request syntax, never command names. Both orientations appear in every batch.
FRAMES = (
    ("Yesterday I learned how to {}.", "How do I {}?", False),
    ("I may need to {} later.", "Please {}.", True),
    ("After reading how to {},", "I now want to {}.", False),
    ("I already know how to {}.", "Can you help me {}?", True),
    ("I previously tried to {}.", "Now {}.", False),
    ("I was told how to {}.", "How can I {}?", True),
    ("For later I have instructions to {}.", "I need to {}.", False),
    ("Earlier I asked how to {}.", "{}.", True),
)
WORDS = re.compile(r"\w+").findall
BOUNDARY = re.compile(
    r"[.?!;]\s+|,\s+(?=(?:i|we|can|could|now|please|how|which|what|where|so)\b)|\s+(?:but|whereas)\s+"
).split
FUNCTION = frozenset(
    "a an and the as at be by do does did can could i my we me our would you your it its "
    "he she is are was were will should how where what which why when to for from with "
    "of or into on in out that this these those please now want like need help just have "
    "has had already before after yesterday earlier then yet still".split()
)


def contrasts(plan, exclude):
    """Convert supported actions to counterfactual requests with identical context."""
    seen = {key(q) for q, _ in exclude}
    result = []
    for item in plan:
        if not isinstance(item.get("examples"), list) or len(item["examples"]) not in (
            0,
            2,
            4,
        ):
            raise Problem("Expected complete source pairs for intent training.")
        actions = []
        for ex in item["examples"]:
            match = contrast_pairs.REQUEST.fullmatch(ex["prompt"])
            if not match:
                raise Problem("Expected a supported request frame.")
            actions.append((match[1], ex["label"], ex["source"]))
        examples = []
        for turn, (past, ask, request_first) in enumerate(FRAMES if actions else ()):
            offset = 2 * (turn % (len(actions) // 2))
            other = (offset + 2 + (turn // 2) % 2) % len(actions)
            background = past.format(actions[other][0])
            matched = []
            for text, label, source in actions[offset : offset + 2]:
                request = ask.format(text)
                request = request[0].upper() + request[1:]
                clauses = (
                    [request, background] if request_first else [background, request]
                )
                matched.append(
                    dict(
                        prompt=" ".join(clauses),
                        label=label,
                        source=source,
                        background=background,
                        request=request,
                    )
                )
            keys = {key(e["prompt"]) for e in matched}
            if len(keys) == 2 and seen.isdisjoint(keys):
                examples.extend(matched)
                seen.update(keys)
        result.append(dict(item, examples=examples))
    return result


def _validated(plan, pairs):
    seen = {key(q) for q, _ in pairs}
    for item in plan:
        examples = item.get("examples")
        if (
            not isinstance(examples, list)
            or len(examples) > 2 * len(FRAMES)
            or len(examples) % 2
        ):
            raise Problem("Expected complete intent contrasts.")
        for i in range(0, len(examples), 2):
            left, right = examples[i : i + 2]
            for ex, label in zip((left, right), item["labels"], strict=True):
                if (
                    not isinstance(ex, dict)
                    or ex.get("label") != label
                    or not all(
                        isinstance(ex.get(k), str) and key(ex[k])
                        for k in ("background", "request", "prompt")
                    )
                ):
                    raise Problem("Invalid intent example.")
                q, b, r = ex["prompt"], ex["background"], ex["request"]
                if q not in (b + " " + r, r + " " + b) or not key(q) or key(q) in seen:
                    raise Problem("Expected distinct composed requests.")
                seen.add(key(q))
            if left["background"] != right["background"] or left["prompt"].startswith(
                left["background"]
            ) != right["prompt"].startswith(right["background"]):
                raise Problem("Intent contrasts must share the same background.")
            yield left, right


QUESTION = frozenset(
    "can could would how what where which why when will should is does do".split()
)
TEMPORAL = frozenset(
    "previously already yesterday later earlier now after before first next".split()
)


def _role(clause):
    """Share syntax across commands. Keep question and time markers separate from objects."""
    words = clause.rstrip(".?!,;").split()
    if not words:
        return ()
    lead = words[0]
    prefix = " ".join(words[:2])
    features = ["^" + lead, "^" + prefix]
    if lead in QUESTION:
        features.append("?")
    for w in words:
        if w in TEMPORAL:
            features.append("@" + w)
    return features


def _selector(examples):
    """Fit a sparse clause role model over leading words and tense markers."""
    current, context = Counter(), Counter()
    for left, right in examples:
        for ex in (left, right):
            request = ex["request"].casefold()
            cues = set(_role(request))
            # A direct imperative can omit the question frame.
            head = next((w for w in WORDS(request) if w not in FUNCTION), None)
            if head:
                cues.add("^" + head)
            current.update(cues)
            context.update(set(_role(ex["background"].casefold())))
    n = 2 * len(examples)
    return pair_experts._weights(current, context, n, n) if n else {}


def _focus(prompt, selector):
    """When two clauses compete, require a positive and unambiguous request."""
    if not selector:
        return prompt
    parts = BOUNDARY(prompt)
    if len(parts) == 1:
        return prompt
    best = runner = 0
    chosen = ""
    for part in parts:
        score = 0
        for cue in _role(part):
            score += selector.get(cue, 0)
        if score > best:
            best, runner, chosen = score, best, part
        elif score > runner:
            runner = score
    return chosen if best and 4 * runner <= 3 * best else ""


def _features(clause):
    words = [w for w in WORDS(clause) if w not in FUNCTION]
    if not words:
        return set()
    # A token can express an action in one request and its object in another.
    head = words[0]
    features = set(words)
    features.add("v:" + head)
    for i, word in enumerate(words[1:]):
        features.add("o:" + word)
        if i < 3:
            features.add(head + " " + word)
    return features


def train(pairs, labels, plan, method):
    if method in SCOPE:
        model = train(pairs, labels, plan, SCOPE[method])
        model.update(scope_experts.train(plan, pairs))
        return model
    pair_experts._check(plan, labels)
    matched = list(_validated(plan, pairs)) if method in CONTROLS else []
    selector = _selector(matched)
    counts = {y: Counter() for item in plan for y in item["labels"]}
    sizes = Counter()
    for q, y in pairs:
        if y in counts:
            clause = _focus(q.casefold(), selector)
            counts[y].update(_features(clause or q.casefold()))
            sizes[y] += 1
    experts = []
    for item in plan:
        a, b = item["labels"]
        if any(sizes[y] < n for y, n in zip((a, b), item["support"], strict=True)):
            raise Problem("Expert support exceeds training data.")
        local = {y: counts[y].copy() for y in (a, b)}
        added = Counter()
        if method in CONTROLS:
            for ex in item["examples"]:
                local[ex["label"]].update(_features(ex["request"].casefold()))
                added[ex["label"]] += 1
        weights = pair_experts._weights(
            local[a], local[b], sizes[a] + added[a], sizes[b] + added[b]
        )
        experts.append(
            dict(
                labels=[a, b],
                support=item["support"],
                mistakes=item["mistakes"],
                weights=weights,
            )
        )
        if method not in METHODS:
            experts[-1]["gapPct"] = _gap(item)
    return dict(experts=experts, selector=selector, extra=len(matched) * 2)


def _vote(text, selector, table, direction, threshold, audit=None, *, separate=None):
    request = text.casefold()
    if separate is not None:
        request, protected = separate(request)
        if audit is not None:
            audit.update(protected=list(protected))
    clause = _focus(request, selector) if request else ""
    net = mass = hits = 0
    if clause:
        for cue in _features(clause):
            weight = table.get(cue, 0)
            if not weight:
                continue
            weight *= direction
            net += weight
            mass += abs(weight)
            if weight > 0 and ":" not in cue and " " not in cue:
                hits += 1
    if not clause:
        reason = "unclear_request"
    elif mass == 0 or threshold * abs(net) < mass:
        reason = "weak_vote"
    elif net < 0:
        reason = "agree"
    elif hits < 2:
        reason = "insufficient_cues"
    else:
        reason = "override"
    if audit is not None:
        audit.update(clause=clause, net=net, mass=mass, hits=hits, reason=reason)
    return reason == "override"


def compile_intents(model, primary, method, on_review, *, audit=None):
    labels = model["labels"]
    experts = model.get("experts")
    pair_experts._check(experts, labels)
    factor, threshold = ALL_METHODS[method]
    selector = model.get("selector")
    separate = scope_experts.compile_roles(model) if method in SCOPE else None
    lookup = {}
    for table in [selector, *(item.get("weights") for item in experts)]:
        if (
            not isinstance(table, dict)
            or len(table) > 2 * pair_experts.CUES
            or any(
                type(k) is not str or type(w) is not int or not 0 < abs(w) < 2**31
                for k, w in table.items()
            )
        ):
            raise Problem("Invalid intent weights.")
    for item in experts:
        i, j = (labels.index(y) for y in item["labels"])
        limit = _gap(item) if factor is None else 100 // factor
        lookup[i, j] = item["weights"], -1, limit
        lookup[j, i] = item["weights"], 1, limit

    def predict(prompt):
        scores, offset = primary(prompt)
        best = max(scores)
        i = scores.index(best)
        if not lookup or best <= offset:
            return labels[i]
        runner = max(max(scores[:i], default=-1), max(scores[i + 1 :], default=-1))
        j = scores.index(runner, i + 1 if best == runner else 0)
        hit = lookup.get((i, j))
        if hit is None:
            return labels[i]
        table, direction, limit = hit
        if 100 * (best - runner) > limit * (best - offset):
            return labels[i]
        record = {} if audit is not None else None
        take = _vote(
            prompt, selector, table, direction, threshold, record, separate=separate
        )
        answer = labels[j] if take else labels[i]
        if audit is not None:
            audit(dict(record, first=labels[i], second=labels[j], answer=answer))
        if on_review is not None:
            on_review(labels[i], answer)
        return answer

    return predict
