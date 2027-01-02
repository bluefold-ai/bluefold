"""Spend a finite verification budget on missing actions and observed confusions.

The host supplies the action vocabulary, retired outcomes and trusted task
builders. No request for independent acceptance belongs in this module.
"""

from collections import Counter
from copy import deepcopy

from . import benchmark, optimization, workflow_validation


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check(rows, labels, seen, *, predictions):
    for row in rows:
        if (
            not isinstance(row, dict)
            or not _text(row.get("id"))
            or row["id"] in seen
            or row.get("expected") not in labels
            or (predictions and row.get("prediction") not in labels)
        ):
            raise ValueError(
                "Supply distinct labeled cases from the declared action menu."
            )
        seen.add(row["id"])


def audit(actions, training, development, retired):
    """Count development support separately from training and past mistakes.

    Development and retired records include prediction and expected. Only
    development evidence permits a directed correction. A represented pair
    can still be infeasible because of cost, coverage or retention.
    """
    menu = list(actions)
    if not menu or not all(map(_text, menu)) or len(set(menu)) != len(menu):
        raise ValueError("Declare distinct nonempty actions.")
    seen = set()
    for rows, scored in ((training, False), (development, True), (retired, True)):
        _check(rows, menu, seen, predictions=scored)
    train = Counter(r["expected"] for r in training)
    dev = Counter(r["expected"] for r in development)

    def errors(rows):
        return Counter(
            (r["prediction"], r["expected"])
            for r in rows
            if r["prediction"] != r["expected"]
        )

    mistakes, support = errors(retired), errors(development)
    transitions = [
        dict(source=s, target=t, misses=mistakes[s, t], support=support[s, t])
        for s, t in sorted(mistakes)
    ]
    return dict(
        actions={k: dict(training=train[k], development=dev[k]) for k in sorted(menu)},
        missingTraining=sorted(set(menu) - train.keys()),
        missingDevelopment=sorted(set(menu) - dev.keys()),
        transitions=transitions,
        unsupported=sum(r["misses"] for r in transitions if not r["support"]),
        retiredErrors=sum(mistakes.values()),
    )


def _plan(report, pool, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("Use a nonnegative integer verification budget.")
    _check(pool, report["actions"], set(), predictions=False)
    owners = {}
    parts = {"train": [], "dev": []}
    for row in pool:
        split = row.get("split")
        if split not in parts or not _text(row.get("input")):
            raise ValueError("Assign proposed inputs to train or dev.")
        for field in ("source", "family", "workflow"):
            val = row.get(field)
            if (
                not _text(val)
                or owners.setdefault((field, val.strip().casefold()), split) != split
            ):
                raise ValueError("Keep sources, families and workflows in one split.")
        parts[split].append(row)
    if all(parts.values()) and benchmark.separation(parts)["nearPairs"]:
        raise ValueError("Near-duplicate train and development requests.")
    # Spend first on both sides of a mistake, including negative controls
    # for the mistaken action. Prefer another workflow over a paraphrase.
    need = Counter()
    for pair in report["transitions"]:
        if not pair["support"]:
            need[pair["target"]] += 2 * pair["misses"]
            need[pair["source"]] += pair["misses"]
    counts, used, chosen = Counter(), set(), []
    remaining = list(pool)
    while remaining and len(chosen) < budget:

        def rank(row):
            target, split = row["expected"], row["split"]
            obs = report["actions"][target]
            missing = int(not obs["development"]) + int(not obs["training"])
            priority = 1 + 3 * need[target] + 2 * missing
            return (
                row["workflow"] in used,
                -priority / (1 + counts[split, target]) ** 2,
                counts[split],
                row["id"],
            )

        pick = min(remaining, key=rank)
        remaining.remove(pick)
        target, split = pick["expected"], pick["split"]
        counts[split, target] += 1
        counts[split] += 1
        used.add(pick["workflow"])
        chosen.append(pick["id"])
    return chosen


def acquire(report, pool, verify, *, budget, previous_inputs=()):
    """Select once, execute selected fixtures, quarantine failed and ambiguous labels.

    Verification is a trusted host callback over IDs. It must bind each
    result to source, family, workflow and expected action. A failed attempt
    consumes one unit even when its row is excluded from fitting.
    """
    pool = deepcopy(list(pool))
    order = _plan(report, pool, budget)
    if previous_inputs and pool:
        candidates = [dict(id=r["id"], input=r["input"]) for r in pool]
        if benchmark.separation(dict(previous=previous_inputs, proposed=candidates))[
            "nearPairs"
        ]:
            raise ValueError("Proposed inputs overlap known examples.")
    table = {r["id"]: r for r in pool}
    receipts = verify(order.copy()) if order else {}
    if not isinstance(receipts, dict) or set(receipts) != set(order):
        raise ValueError("Each verification attempt needs a receipt.")
    parts = dict(train=[], dev=[])
    rejected = []
    signatures = {}
    for k in order:
        row, e = table[k], receipts[k]
        if (
            not isinstance(e, dict)
            or type(e.get("passed")) is not bool
            or any(
                e.get(f) != row[f] for f in ("source", "family", "workflow", "expected")
            )
            or signatures.setdefault(row["workflow"], row["expected"])
            != row["expected"]
        ):
            raise ValueError("Verification does not match the proposed task.")
        if not e["passed"]:
            rejected.append(k)
            continue
        parts[row["split"]].append(row)
    return dict(
        **parts,
        attempted=order,
        rejected=rejected,
        budget=budget,
        pool=workflow_validation.digest(sorted(pool, key=lambda r: r["id"])),
        receipts=receipts,
    )


def decide(groups, outcomes, costs, *, deployed, selected, ratio=1.10):
    """Stop after one independent comparison. A win permits replication only."""
    result = optimization.assess(
        groups, outcomes, costs, baseline=deployed, selected=selected, ratio=ratio
    )
    strongest = max(s["complete"] for n, s in result["scores"].items() if n != selected)
    gain = result["scores"][selected]["complete"] - strongest
    if result["decision"] == "improved" and gain <= 0:
        result["decision"] = "no_gain_over_best_reference"
    won = result["decision"] == "improved"
    result.update(
        gainOverBest=gain,
        action="replicate_independently" if won else "stop",
        keep=deployed,
        acceptedImprovements=int(won),
    )
    return result


def contrasts(report, acquisition, render, *, limit):
    """Generate contextual variants of verified cases without new workflow credit.

    The trusted renderer receives the split, original text and confusable
    action. It must leave the current task and fixture unchanged. Variants
    inherit the original family, workflow, split and expected result.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("Use a nonnegative contrast budget.")
    rows = [r for split in ("train", "dev") for r in acquisition[split]]
    texts = {r["input"].casefold().strip() for r in rows}
    options = []
    for pair in report["transitions"]:
        if pair["support"]:
            continue
        for split in ("train", "dev"):
            seeds = [r for r in acquisition[split] if r["expected"] == pair["target"]]
            for i, row in enumerate(seeds):
                if (
                    row["split"] != split
                    or acquisition["receipts"][row["id"]]["passed"] is not True
                ):
                    raise ValueError("Use only verified seeds in their original split.")
                options.append((i, -pair["misses"], pair["source"], row))
    out = []
    for _, _, source, row in sorted(
        options, key=lambda item: (*item[:3], item[3]["id"])
    ):
        if len(out) >= limit:
            break
        text = render(row["split"], row["input"], source)
        if not _text(text) or row["input"] not in text:
            raise ValueError("A contrast must retain the original request.")
        key = text.casefold().strip()
        if key in texts:
            continue
        texts.add(key)
        identity = workflow_validation.digest([row["id"], source, text])
        out.append(
            dict(
                row,
                id="contrast-" + identity[:20],
                input=text,
                parent=row["id"],
                distractor=source,
            )
        )
    return out
