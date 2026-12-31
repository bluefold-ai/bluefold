"""Select a fast confidence rule and replay Yoomi comparisons."""

import hashlib
import json

import command_head as h
import cost_route as old
import select_model
from continue_repair import checked, write

DATA = h.DATA.parent / "confidence"
FRESH = "8254be34d393d81d745faa71fd3575010837199025e01b9c4843c8e79eb09a65"
MODELS = ("smol", "qwen2", "qwen3")


def dataset():
    train, rows = old.dataset()
    for row, p in zip(
        rows,
        json.loads((old.DATA / "selection.json").read_text())["refit"]["answers"],
        strict=True,
    ):
        row["after"] = p
    pairs = json.loads((old.DATA / "fresh.json").read_text())
    answers = json.loads((old.DATA / "measurements.json").read_text())["cascade"][
        "answers"
    ]
    rows.extend(
        dict(id=f"COST-{i:02d}", prompt=q, expected=y, after=p)
        for i, ((q, y), p) in enumerate(zip(pairs, answers, strict=True), 1)
    )
    return train, rows


def raw(folder, m, style):
    import numpy as np

    return np.concatenate(
        [np.load(folder / "verify-features" / f"{m}-{style}.npy")]
        + [np.load(folder / f"{m}-{style}-{n}.npy") for n in [96, 72]]
    )


def scores(folder):
    train, rows = dataset()
    y = h.targets(train, rows[:312])
    for m in MODELS:
        for style in h.PREFIX:
            x = raw(folder, m, style)
            for pool in ["mean", "both", "last"]:
                for pen in h.PENALTIES:
                    params = old.fit(x, y, pool, pen)
                    yield (
                        (m, style, pool, pen),
                        old.evaluate(x[len(train) :], pool, params),
                    )


def terms(question):
    import re

    words = re.findall("[a-z0-9]+", question.lower())
    text = " " + " ".join(words) + " "
    return set(words) | {":" + text[i : i + 3] for i in range(len(text) - 2)}


def lexical(questions, y):
    """A sparse bag of words and character trigrams, fitted on training rows only."""
    from collections import Counter

    import numpy as np

    docs = [terms(q) for q in questions]
    counts = Counter(t for row in docs for t in row)
    vocab = sorted(t for t, n in counts.items() if n >= 2)
    ids = {t: i for i, t in enumerate(vocab)}
    idf = np.log((len(docs) + 1) / np.array([1 + counts[t] for t in vocab]))
    x = np.zeros((len(docs), len(ids)))
    for i, row in enumerate(docs):
        idx = [ids[t] for t in row if t in ids]
        x[i, idx] = idf[idx]
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    w = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), y)
    return dict(vocab=np.array(vocab), idf=idf, weights=w)


def lookup(params):
    import numpy as np

    ids = {t: i for i, t in enumerate(params["vocab"].tolist())}
    idf = params["idf"]
    w = params["weights"]

    def score(q):
        idx = sorted(ids[t] for t in terms(q) if t in ids)
        values = idf[idx]
        return (values @ w[idx]) / max(np.linalg.norm(values), 1e-12)

    return score


def train_lex():
    train, rows = dataset()
    return lexical(
        [q for q, _ in train] + [r["prompt"] for r in rows[:312]],
        h.targets(train, rows[:312]),
    )


def search(folder):
    from collections import defaultdict
    from itertools import combinations_with_replacement

    import numpy as np

    _, rows = dataset()
    y = np.array([h.LABELS.index(r["expected"]) for r in rows])
    protected = np.array([r["expected"] == r["after"] for r in rows])
    lex = lookup(train_lex())
    s = np.stack([lex(r["prompt"]) for r in rows])
    groups = defaultdict(dict)
    for (model, style, pool, pen), score in scores(folder):
        groups[model, style][pool, pen] = score
    best = {}
    count = 0
    for (model, style), options in groups.items():
        for a, b in combinations_with_replacement(options, 2):
            for weight in [0.0] if a == b else [0.25, 0.5, 0.75]:
                mix = (1 - weight) * options[a] + weight * options[b]
                for cutoff in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0):
                    fast = old.gap(s) >= cutoff
                    predicted = np.where(fast, s.argmax(1), mix.argmax(1))
                    wrong = y != predicted
                    calls = int((~fast).sum())
                    key = (
                        int((wrong & protected).sum()),
                        int(wrong.sum()),
                        calls,
                        len({a, b}),
                    )
                    count += 1
                    if model not in best or key < best[model][0]:
                        spec = dict(
                            model=model,
                            style=style,
                            a=a,
                            b=b,
                            weight=weight,
                            cutoff=cutoff,
                        )
                        best[model] = (
                            key,
                            dict(
                                spec=spec,
                                calls=calls,
                                answers=[h.LABELS[i] for i in predicted],
                            ),
                        )
    for key, v in best.values():
        print(key, v["spec"], flush=True)
    return dict(count=count, finalists=[v for _, v in best.values()])


def fit(folder, spec):
    train, rows = dataset()
    y = h.targets(train, rows[:312])
    x = raw(folder, spec["model"], spec["style"])
    params = train_lex()
    for k in ("a", "b"):
        params[k + "center"], params[k + "weights"] = old.fit(x, y, *spec[k])
    return params


def respond(spec, params, runtime):
    lex = lookup(params)

    def predict(q):
        s = lex(q)
        if old.gap(s[None, :])[0] >= spec["cutoff"]:
            return h.LABELS[s.argmax()], 0
        x = h.features(runtime, spec["style"], [q])

        def vote(k):
            return old.evaluate(
                x, spec[k][0], (params[k + "center"], params[k + "weights"])
            )

        w = spec["weight"]
        mix = (1 - w) * vote("a") + w * vote("b")
        return h.LABELS[mix.argmax()], 1

    return predict


def select(project, report):
    _, rows = dataset()
    memory = select_model.baseline(project, "cascade-384", rows)
    if set(memory["unresolved"]) != set(
        json.loads((old.DATA / "report.json").read_text())["next_failures"]
    ):
        raise ValueError("Prior failures changed")
    candidates = []
    for t in report["finalists"]:
        name = t["spec"]["model"]
        card = select_model.compare(
            project, "cascade-384", "confidence-" + name, rows, t["answers"]
        )
        print(name, card, flush=True)
        if (
            card["fixed"]
            and not card["regressed"]
            and t["calls"] <= report["prior_calls"]
            and t["timing"]["mean_ms"] <= report["prior"]["mean_ms"]
        ):
            candidates.append(((-card["after"], t["calls"], t["timing"]["mean_ms"]), t))
    return min(candidates, key=lambda p: p[0])[1]


def run(folder, project, archive, model_dir):
    import numpy as np

    report = search(folder)
    project.mkdir(parents=True)
    runtimes = {m: h.load(m, model_dir) for m in MODELS}
    routes = dict(prior=old.load_route(archive, model_dir, runtimes))
    for t in report["finalists"]:
        spec = t["spec"]
        name = spec["model"]
        routes[name] = respond(spec, fit(folder, spec), runtimes[name])
    _, rows = dataset()
    measured = old.time_routes(routes, [r["prompt"] for r in rows], 2)
    if measured["prior"]["answers"] != [r["after"] for r in rows]:
        raise ValueError("Incumbent answers changed")
    report.update(
        prior=measured["prior"]["timing"], prior_calls=sum(measured["prior"]["calls"])
    )
    for t in report["finalists"]:
        result = measured[t["spec"]["model"]]
        if t["answers"] != result["answers"] or t["calls"] != sum(result["calls"]):
            raise ValueError("Search predictions changed")
        t.update(timing=result["timing"], per_case=result["calls"])
    winner = select(project, report)
    weights = project / "confidence.npz"
    np.savez(weights, **fit(folder, winner["spec"]))
    report.update(
        spec=winner["spec"], sha256=hashlib.sha256(weights.read_bytes()).hexdigest()
    )
    write(DATA / "selection.json", report)
    print(report["prior"], winner["timing"])


def load_route(weights, model_dir):
    import numpy as np

    selection = json.loads((DATA / "selection.json").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != selection["sha256"]:
        raise ValueError("Weights changed")
    spec = selection["spec"]
    with np.load(weights) as a:
        return respond(spec, dict(a), h.load(spec["model"], model_dir))


def measure(project, archive, model_dir):
    pairs = checked(DATA / "fresh.json", FRESH)
    routes = dict(
        prior=old.load_route(archive, model_dir),
        selected=load_route(project / "confidence.npz", model_dir),
    )
    return old.time_routes(routes, [q for q, _ in pairs], 5)
