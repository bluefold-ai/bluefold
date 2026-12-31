"""Compare single-pass Qwen3 reviews with the same lexical gate."""

import hashlib
import json

import command_head as h
import confidence_route as prior
import cost_route as old
import select_model
from continue_repair import checked, write

DATA = h.DATA.parent / "review"
FRESH = "c4770d67e13e1e8db691f0a07d6d7c2c2984118be3e8fd3638c4b76cf4a15959"


def dataset():
    train, rows = prior.dataset()
    record = json.loads((prior.DATA / "selection.json").read_text())
    winner = next(t for t in record["finalists"] if t["spec"] == record["spec"])
    for r, a in zip(rows, winner["answers"], strict=True):
        r["after"] = a
    last = checked(prior.DATA / "fresh.json", prior.FRESH)
    outputs = json.loads((prior.DATA / "measurements.json").read_text())["selected"][
        "answers"
    ]
    rows.extend(
        dict(id=f"CONF-{i:02d}", prompt=q, expected=y, after=a)
        for i, ((q, y), a) in enumerate(zip(last, outputs, strict=True), 1)
    )
    return train, rows


def contrast():
    return json.loads((DATA / "contrast.json").read_text())


def prepare(folder, model_dir):
    """Build features for the search without opening the new check."""
    import numpy as np

    prior.prepare(folder, model_dir)
    runtime = h.load("qwen3", None)
    batches = {
        "review": checked(prior.DATA / "fresh.json", prior.FRESH),
        "contrast": contrast(),
    }
    for style in h.PREFIX:
        for name, pairs in batches.items():
            x = h.features(runtime, style, [q for q, _ in pairs])
            np.save(folder / f"{name}-{style}.npy", x)


def search(folder):
    import numpy as np

    train, rows = dataset()
    lex = prior.lookup(prior.train_lex())
    scores = np.stack([lex(r["prompt"]) for r in rows])
    review = old.gap(scores) < 0.4
    truth = np.array([h.LABELS.index(r["expected"]) for r in rows])
    protected = np.array([r["expected"] == r["after"] for r in rows])
    best = {}
    count = 0
    for style in h.PREFIX:
        raw = np.concatenate(
            [prior.raw(folder, "qwen3", style), np.load(folder / f"review-{style}.npy")]
        )
        for n, extra in ((312, False), (384, False), (384, True)):
            y = h.targets(train, rows[:n])
            if extra:
                y = np.concatenate([y, h.targets(contrast(), [])])
                fitted = np.concatenate(
                    [
                        raw[: len(y) - len(contrast())],
                        np.load(folder / f"contrast-{style}.npy"),
                    ]
                )
            else:
                fitted = raw
            for pool in ("mean", "last", "both"):
                for penalty in (0.001, 0.01, 0.03, 0.1, 0.3, 1.0):
                    params = old.fit(fitted, y, pool, penalty)
                    base = old.evaluate(raw[len(train) :][review], pool, params)
                    for weight in (0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
                        pred = scores.argmax(1)
                        pred[review] = (base + weight * scores[review]).argmax(1)
                        count += 1
                        errors = pred != truth
                        key = (
                            int((errors & protected).sum()),
                            int(errors.sum()),
                            bool(weight),
                            pool == "both",
                            extra,
                            n,
                            weight,
                        )
                        spec = dict(
                            style=style,
                            extra=extra,
                            n=n,
                            pool=pool,
                            penalty=penalty,
                            weight=weight,
                        )
                        group = (style, n, extra)
                        if group not in best or key < best[group][0]:
                            best[group] = (
                                key,
                                dict(spec=spec, answers=[h.LABELS[i] for i in pred]),
                            )
    for key, v in best.values():
        print(
            key,
            v["spec"],
            [
                r["id"]
                for r, a in zip(rows, v["answers"], strict=True)
                if r["expected"] != a
            ],
        )
    return dict(
        count=count,
        calls=int(review.sum()),
        trials=[v for _, v in sorted(best.values(), key=lambda x: x[0])],
    )


def blend(folder):
    from itertools import combinations_with_replacement

    import numpy as np

    train, rows = dataset()
    lex = prior.lookup(prior.train_lex())
    lexical_scores = np.stack([lex(r["prompt"]) for r in rows])
    mask = old.gap(lexical_scores) < 0.4
    target = np.array([h.LABELS.index(r["expected"]) for r in rows])
    protected = np.array([r["expected"] == r["after"] for r in rows])
    raw = np.concatenate(
        [prior.raw(folder, "qwen3", "task"), np.load(folder / "review-task.npy")]
    )
    candidates = []
    trials = 0
    for repeats in (1, 2):
        x = np.concatenate(
            [raw[:-72]] + [np.load(folder / "contrast-task.npy")] * repeats
        )
        y = np.concatenate(
            [h.targets(train, rows[:384]), h.targets(contrast() * repeats, [])]
        )
        options = {}
        for pool in ["mean", "both", "last"]:
            for pen in [0.01, 0.1, 0.3, 1, 3, 10]:
                options[pool, pen] = old.evaluate(
                    raw[len(train) :][mask], pool, old.fit(x, y, pool, pen)
                )
        for a, b in combinations_with_replacement(options, 2):
            for w in [0] if a == b else [0.25, 0.5, 0.75]:
                avg = (1 - w) * options[a] + w * options[b]
                for v in [0, 0.02, 0.05, 0.1, 0.2, 0.3]:
                    trials += 1
                    pred = lexical_scores.argmax(1)
                    pred[mask] = (avg + v * lexical_scores[mask]).argmax(1)
                    wrong = pred != target
                    key = (
                        int((protected & wrong).sum()),
                        int(wrong.sum()),
                        a != b,
                        repeats,
                        v,
                    )
                    spec = dict(a=a, b=b, w=w, v=v, repeats=repeats)
                    candidates.append((key, spec, pred))
    key, spec, pred = min(candidates, key=lambda t: t[0])
    print(trials, key, spec, flush=True)
    return trials, dict(spec=spec, answers=[h.LABELS[i] for i in pred])


def fit(spec, folder=None):
    import numpy as np

    train, rows = dataset()
    extra = contrast() * spec["repeats"]
    if folder:
        x = np.concatenate(
            [prior.raw(folder, "qwen3", "task")]
            + [np.load(folder / "contrast-task.npy")] * spec["repeats"]
        )
    else:
        questions = (
            [q for q, _ in train]
            + [r["prompt"] for r in rows[:384]]
            + [q for q, _ in extra]
        )
        x = h.features(h.load("qwen3", None), "task", questions)
    y = np.concatenate([h.targets(train, rows[:384]), h.targets(extra, [])])
    params = prior.train_lex()
    for k in ("a", "b"):
        params[k + "center"], params[k + "weights"] = old.fit(x, y, *spec[k])
    return params


def respond(spec, params, runtime, *, threshold=0.4, style="task"):
    lex = prior.lookup(params)

    def predict(q):
        lexical_scores = lex(q)
        if old.gap(lexical_scores[None, :])[0] >= threshold:
            return h.LABELS[lexical_scores.argmax()], 0
        x = h.features(runtime, style, [q])

        def vote(k):
            return old.evaluate(
                x, spec[k][0], (params[k + "center"], params[k + "weights"])
            )

        w = spec["w"]
        s = (1 - w) * vote("a") + w * vote("b") + spec["v"] * lexical_scores
        return h.LABELS[s.argmax()], 1

    return predict


def compare(project, report):
    _, rows = dataset()
    mem = select_model.baseline(project, "prior-456", rows)
    if set(mem["unresolved"]) != set(
        json.loads((prior.DATA / "report.json").read_text())["next_failures"]
    ):
        raise ValueError("Prior failures changed")
    best = None
    for i, t in enumerate(report["trials"]):
        card = select_model.compare(
            project, "prior-456", f"review-{i}", rows, t["answers"]
        )
        if not card["regressed"] and (best is None or card["after"] > best[0]["after"]):
            best = card, t
    if not best or best[0]["status"] != "passed":
        raise ValueError("Development regression gate failed")
    return best


def run(project, folder, archive):
    import numpy as np

    report = search(folder)
    count, t = blend(folder)
    report["trials"].append(t)
    report["count"] += count
    project.mkdir(parents=True)
    report["development"], winner = compare(project, report)
    if winner != t:
        raise ValueError("No improvement over the first grid")
    spec = t["spec"]
    params = fit(spec, folder)
    weights = project / "review.npz"
    np.savez(weights, **params)
    report.update(spec=spec, sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    routes = dict(
        prior=prior.load_route(archive, None),
        review=respond(spec, params, h.load("qwen3", None)),
    )
    _, rows = dataset()
    timing = old.time_routes(routes, [r["prompt"] for r in rows], 2)
    if (
        timing["review"]["answers"] != t["answers"]
        or timing["prior"]["answers"] != [r["after"] for r in rows]
        or timing["review"]["calls"] != timing["prior"]["calls"]
    ):
        raise ValueError("Live predictions changed")
    report["timing"] = {k: v["timing"] for k, v in timing.items()}
    print(report["timing"])
    write(DATA / "selection.json", report)


def load_route(weights, model_dir=None, *, threshold=0.4):
    import numpy as np

    result = json.loads((DATA / "selection.json").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != result["sha256"]:
        raise ValueError("Weights changed")
    with np.load(weights) as params:
        return respond(result["spec"], dict(params), h.load("qwen3", model_dir), threshold=threshold)


def measure(project, archive):
    routes = dict(
        prior=prior.load_route(archive, None), review=load_route(project / "review.npz")
    )
    pairs = checked(DATA / "fresh.json", FRESH)
    data = old.time_routes(routes, [q for q, _ in pairs], 5)
    write(DATA / "measurements.json", data)


def verify(project, replay=True):
    from yoomi import api

    report = json.loads((DATA / "selection.json").read_text())
    if replay:
        project.mkdir(parents=True)
        card, winner = compare(project, report)
        if card != report["development"] or winner["spec"] != report["spec"]:
            raise ValueError("Selection changed")
    winner = next(t for t in report["trials"] if t["spec"] == report["spec"])
    pairs = checked(DATA / "fresh.json", FRESH)
    runs = json.loads((DATA / "measurements.json").read_text())
    before, after = runs["prior"], runs["review"]
    if before["calls"] != after["calls"] or len(after["calls"]) != len(pairs):
        raise ValueError("Routing changed")
    fresh = [
        dict(id=f"REVIEW-{i:02d}", prompt=q, expected=y, after=a)
        for i, ((q, y), a) in enumerate(zip(pairs, before["answers"], strict=True), 1)
    ]
    select_model.baseline(project, "prior-new", fresh)
    result = select_model.compare(
        project, "prior-new", "review-new", fresh, after["answers"]
    )
    _, rows = dataset()
    combined = rows + fresh
    predictions = winner["answers"] + after["answers"]
    select_model.baseline(project, "prior-528", combined)
    select_model.compare(project, "prior-528", "review-528", combined, predictions)
    memory = api.regression_memory(project, "prior-528", ["review-528"])
    pending = set(memory["unresolved"])
    priority = set(memory["priority"]) | {r["id"] for r in rows[:111]}
    for directory in (h.DATA, old.DATA, prior.DATA):
        priority.update(
            json.loads((directory / "report.json").read_text())["next_failures"]
        )
    queue = sorted(
        memory["inputs"],
        key=lambda r: (
            r["id"] not in result["regressed"],
            r["id"] not in pending,
            r["id"] not in priority,
        ),
    )
    if len({r["id"] for r in queue}) != 528:
        raise ValueError("Unexpected coverage")
    failures = {
        r["id"]: dict(**r, candidate=p)
        for r, p in zip(combined, predictions, strict=True)
        if r["id"] in pending
    }
    (project / "next.jsonl").write_text("".join(json.dumps(r) + "\n" for r in queue))
    (project / "failures.jsonl").write_text(
        "".join(
            json.dumps(failures[r["id"]]) + "\n" for r in queue if r["id"] in pending
        )
    )
    speed = all(
        after["timing"][k] <= before["timing"][k] for k in ("mean_ms", "p95_ms")
    )
    return dict(
        fresh=result,
        calls=sum(after["calls"]),
        speed_met=speed,
        next_failures=sorted(pending),
        decision="review"
        if not pending and speed and result["status"] == "passed"
        else "blocked",
    )


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    report = verify(args.project)
    if report != json.loads((DATA / "report.json").read_text()):
        raise ValueError("Results changed")
    print(report)
    if args.rebuild:
        import numpy as np

        selection = json.loads((DATA / "selection.json").read_text())
        weights = args.project / "review.npz"
        np.savez(weights, **fit(selection["spec"]))
        if hashlib.sha256(weights.read_bytes()).hexdigest() != selection["sha256"]:
            raise ValueError("Weights changed")


if __name__ == "__main__":
    main()
