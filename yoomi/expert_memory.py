"""Replay earlier expert decisions on later groups, never on their training rows."""

from collections import Counter, defaultdict

from bluefold import traces
from bluefold.auto_improve import key
from bluefold.engine import Problem
from bluefold.engine.files import digest, locked, read_json, write_json

from . import intent_experts as intents
from . import pair_experts as pairs
from . import research_program as programs

REVISION = "expert-routes-v1"


def _probe(training, held, group, ops, seed, actions):
    """One historical P12 fit. Record the earliest gap that could review each case."""
    plan = programs.discover_intents(training, group, ops, seed=seed, actions=actions)
    if not plan:
        return []
    reserved = {key(r["prompt"]) for r in held}
    if any(
        key(ex[field]) in reserved
        for item in plan
        for ex in item["examples"]
        for field in ("prompt", "background", "request")
    ):
        raise Problem("Expert examples overlap a historical evaluation group.")
    train = [(r["prompt"], r["expected"]) for r in training]
    labels, score = programs._probe(ops, seed)(train)
    return _events([*seed, *train], held, plan, labels, score)


def _events(training, held, plan, labels, score):
    model = intents.train(training, labels, plan, "intent")
    weights = {tuple(e["labels"]): e["weights"] for e in model["experts"]}
    events = []
    for n, row in enumerate(held):
        scores, bias = score(row["prompt"])
        i, j = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
        top, gap = scores[i] - bias, scores[i] - scores[j]
        edge = tuple(sorted((labels[i], labels[j])))
        if top <= 0 or edge not in weights or 100 * gap > intents.GAPS[-1] * top:
            continue
        minimum = next(k for k in intents.GAPS if 100 * gap <= k * top)
        take = intents._vote(
            row["prompt"], model["selector"], weights[edge], 1 if i > j else -1, 4
        )
        events.append([n, labels[i], labels[j], minimum, take])
    return events


def _cache(project, updates=None):
    """Only keyed probe outcomes, never prompts, clauses or transferable weights."""
    if project is None:
        return {}
    path = traces.folder(project) / "expert-routes.json"
    lock = path.with_suffix(".lock")
    if path.is_symlink() or lock.is_symlink():
        raise Problem("Use a local expert history.")
    with locked(lock):
        try:
            data = read_json(path, {})
        except ValueError as exc:
            raise Problem("Cannot read expert history.") from exc
        if not isinstance(data, dict):
            raise Problem("Invalid expert history.")
        if updates:
            data.update(updates)
            write_json(path, dict(list(data.items())[-128:]))
        return data


def _cached_events(record, stamp, training, held):
    """Accept only outcomes a probe could emit, in held-row order."""
    if not isinstance(record, dict) or set(record) != {"events", "digest"}:
        raise Problem("Invalid expert history record.")
    events = record["events"]
    if not isinstance(events, list) or len(events) > len(held):
        raise Problem("Invalid expert history events.")
    labels = {r["expected"] for r in training} if events else set()
    previous = -1
    for event in events:
        if not isinstance(event, list) or len(event) != 5:
            raise Problem("Invalid expert history event.")
        index, first, second, minimum, take = event
        if (
            type(index) is not int
            or not previous < index < len(held)
            or type(first) is not str
            or type(second) is not str
            or first == second
            or first not in labels
            or second not in labels
            or type(minimum) is not int
            or minimum not in intents.GAPS
            or type(take) is not bool
        ):
            raise Problem("Invalid expert history event.")
        previous = index
    if record["digest"] != digest([stamp, events]):
        raise Problem("Expert history has changed.")
    return events


def _windows(count):
    # Keep completed windows stable as groups arrive. Double large prefixes to
    # bound the number of replay fits even for 5,000 individually grouped rows.
    start = 4
    while start < count:
        end = start + 2 if start < 24 else 2 * start
        yield start, min(count, end)
        start = end


def _history(rows, group, ops, seed, actions, project):
    groups = defaultdict(list)
    for row in rows:
        groups[group(row["id"])].append(row)
    if len(groups) <= 4:
        return {}
    names = list(groups)
    prior, new = _cache(project), {}
    evidence = defaultdict(list)
    recipe = digest([REVISION, ops, seed, actions, intents.GAPS])
    stamps = [
        digest([g, [(r["id"], r["prompt"], r["expected"]) for r in groups[g]]])
        for g in names
    ]
    training = [r for g in names[:4] for r in groups[g]]
    for start, end in _windows(len(names)):
        held = [r for g in names[start:end] for r in groups[g]]
        stamp = digest([recipe, stamps[:start], stamps[start:end]])
        if stamp in prior:
            events = _cached_events(prior[stamp], stamp, training, held)
        else:
            events = _probe(training, held, group, ops, seed, actions)
            new[stamp] = dict(events=events, digest=digest([stamp, events]))
        for index, first, second, minimum, take in events:
            row = held[index]
            edge = tuple(sorted((first, second)))
            evidence[edge].append((minimum, take, dict(row, response=first)))
        training.extend(held)
    if new:
        _cache(project, new)
    return evidence


def _calibrate(edge, events, ceiling=100):
    """A loss disqualifies that gap and every wider one. Sparse history stays at 25%."""
    best = None
    for pct in intents.GAPS:
        if pct >= ceiling:
            break
        reviews = fixes = losses = 0
        for minimum, take, row in events:
            if minimum <= pct:
                reviews += 1
                if take:
                    if row["response"] == row["expected"]:
                        losses += 1
                    elif row["expected"] in edge:
                        fixes += 1
        if losses:
            break
        if best is None or fixes > best[1]["fixes"] or (not fixes and pct == 25):
            best = pct, dict(fixes=fixes, losses=losses, reviews=reviews)
    return best


def _guard(plan, rows, ops, seeds, history):
    """In-sample losses may veto a route. In-sample wins never nominate one."""
    if not plan:
        return []
    data = [(r["prompt"], r["expected"]) for r in rows]
    labels, score = programs._probe(ops, seeds)(data)
    while plan:
        ceilings = {}
        for n, first, second, gap, take in _events(
            [*seeds, *data], rows, plan, labels, score
        ):
            if take and first == rows[n]["expected"]:
                edge = tuple(sorted((first, second)))
                ceilings[edge] = min(gap, ceilings.get(edge, 100))
        kept = []
        for item in plan:
            edge = tuple(item["labels"])
            limit = ceilings.get(edge, 100)
            if limit <= item["gapPct"]:
                choice = _calibrate(edge, history.get(edge, ()), limit)
                if not choice or (item["remembered"] and not choice[1]["fixes"]):
                    continue
                item = dict(
                    item, gapPct=choice[0], evidence=choice[1], unsafeFromPct=limit
                )
            kept.append(item)
        if len(kept) == len(plan):
            return kept
        # Dropping a specialist removes its examples from the shared selector.
        plan = kept
    return []


def discover(rows, group, ops, seed, actions, exclude, project, supplements):
    known = {key(q) for q, _ in [*seed, *supplements]}
    if any(key(r["prompt"]) in known for r in rows):
        raise Problem("Keep seed and supplemental examples separate from development.")
    current, correct, misses = pairs.gap_evidence(
        rows, group, programs._probe(ops, seed)
    )
    ordered = sorted(rows, key=lambda r: r.get("sourceOrder", 0))
    history = _history(ordered, group, ops, seed, actions, project)
    index = {tuple(p["labels"]): p for p in current}
    support = Counter(r["expected"] for r in rows)
    candidates = []
    for edge in dict.fromkeys([*index, *history]):
        events = history.get(edge, ())
        if any(support[y] < pairs.MIN_SUPPORT for y in edge):
            continue
        choice = _calibrate(edge, events)
        if choice is None:
            continue
        pct, evidence = choice
        item = index.get(edge)
        if item is None:
            if not evidence["fixes"]:
                continue
            wins = [
                r
                for gap, take, r in events
                if gap <= pct
                and take
                and r["expected"] in edge
                and r["expected"] != r["response"]
            ]
            directions = [sum(r["response"] == y for r in wins) for y in edge]
            item = dict(
                labels=list(edge),
                directions=directions,
                mistakes=len(wins),
                support=[support[y] for y in edge],
                examples=[],
            )
            misses.extend(wins)
        candidates.append(
            dict(item, gapPct=pct, evidence=evidence, remembered=edge not in index)
        )
    candidates.sort(key=lambda p: -p["evidence"]["fixes"])
    reserved = [*seed, *exclude, *supplements]
    plan = pairs.gap_examples(
        candidates[: pairs.LIMIT], correct, misses, rows, actions, reserved
    )
    matched = intents.contrasts(
        plan, [*reserved, *((r["prompt"], r["expected"]) for r in rows)]
    )
    return _guard(matched, rows, ops, [*seed, *supplements], history)
