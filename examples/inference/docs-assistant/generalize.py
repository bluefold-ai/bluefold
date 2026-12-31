"""Select a fast CLI classifier without using the final reserved set."""

import argparse
import json
from functools import partial
from pathlib import Path

import strategy_candidate
import strategy_run as prior
from continue_repair import checked, write

from bluefold.auto_improve import key
from yoomi import api
from yoomi.auto_improve import run
from yoomi.generalization import assess, choose_route, contrasts, cross_validate

DATA = prior.DATA.parent / "generalization"
FRESH = "960239dfcd8d8e7fc35f29a56994e647242477e264a5d618695bd919f939535c"
CONFIRM = "9ac64307e0fd68e26a3c235875c4ce142f6ee8802b1767d47b665f54f4ce7592"
lex = prior.review.prior
head = prior.review.h


def development():
    rows, last, policy = prior.inputs()
    saved = json.loads((prior.DATA / "answers.json").read_text())["fresh-after"]
    return [
        dict(
            id=r["id"],
            prompt=r["prompt"],
            expected=r["expected"],
            response=saved.get(r["id"], r["expected"]),
        )
        for r in rows + last
    ], policy


def fit(seed, pairs, penalty, augment):
    data = list(seed) + list(pairs)
    extra = contrasts(data) if augment else []
    data.extend(extra)
    params = lex.lexical([q for q, _ in data], head.targets(data, []), penalty=penalty)
    return params, len(extra)


def classifier(params, review=None, threshold=0):
    import numpy as np

    ids = {t: i for i, t in enumerate(params["vocab"].tolist())}
    idf = params["idf"]
    table = idf[:, None] * params["weights"]

    def predict(q):
        idx = sorted(ids[t] for t in lex.terms(q) if t in ids)
        scores = table[idx].sum(axis=0)
        if review is not None:
            best = np.partition(scores, -2)[-2:]
            if best[1] - best[0] <= threshold * np.linalg.norm(idf[idx]):
                return review(q)
        return head.LABELS[scores.argmax()]

    return predict


def search(rows):
    seed, _ = prior.review.dataset()
    if {key(q) for q, _ in seed} & {key(r["prompt"]) for r in rows}:
        raise ValueError("Seed data overlaps development")
    specs = {
        f"{'contrast' if aug else 'plain'}-{p}": (p, aug)
        for p in (0.1, 0.5, 1.0, 0.03)
        for aug in (False, True)
    }

    def build(pairs, spec):
        return classifier(fit(seed, pairs, *spec)[0])

    cv = cross_validate(
        rows,
        lambda name: name.split("-")[0],
        {k: partial(build, spec=v) for k, v in specs.items()},
    )
    pairs = [(r["prompt"], r["expected"]) for r in rows]
    for name in cv["ranking"]:
        params, n = fit(seed, pairs, *specs[name])
        candidate = classifier(params)
        if all(candidate(q) == y for q, y in pairs):
            return dict(cv=cv, selected=name, extra=n), params
    raise ValueError("No model preserved development accuracy")


def check_budget(rows, selection, baseline, weights):
    """Time actual low-margin Qwen3 calls on the largest excluded source fold."""
    seed, _ = prior.review.dataset()
    assignment = selection["cv"]["groups"]
    train, test = [], []
    for r in rows:
        if assignment[r["id"].split("-")[0]] == 0:
            test.append(r)
        else:
            train.append((r["prompt"], r["expected"]))
    style, p = selection["selected"].split("-")
    params, _ = fit(seed, train, float(p), style == "contrast")
    review = prior.review.load_route(weights, threshold=float("inf"))

    def second(q):
        answer, n = review(q)
        if n != 1:
            raise ValueError("Reviewer did not execute")
        return answer

    return choose_route(test, baseline, partial(classifier, params), second)


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    project = args.project
    project.mkdir(parents=True)
    rows, policy = development()
    with np.load(args.baseline) as archive:
        baseline = strategy_candidate.classifier(dict(archive), policy)
    if any(baseline(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("Changed P2 baseline")
    selection, params = search(rows)
    routes, review = check_budget(rows, selection, baseline, args.review)
    threshold = routes[-1]["threshold"]
    predict = classifier(params, review, threshold)
    selection.update(routes=routes, threshold=threshold)
    write(project / "selection.json", selection)
    np.savez_compressed(project / "candidate.npz", **params)
    api.import_agent_run(project, "p2-672", rows)
    pilot = checked(DATA / "fresh.json", FRESH)
    confirmation = checked(DATA / "confirm.json", CONFIRM)
    if {key(q) for q, _ in pilot} & {key(q) for q, _ in confirmation}:
        raise ValueError("Confirmation overlap")
    for name, pairs in (("gen", pilot), ("confirm", confirmation)):
        evaluate(project, name, pairs, baseline, predict, selection)


def evaluate(project, name, pairs, baseline, predict, selection):
    seed, _ = prior.review.dataset()
    if {key(q) for q, _ in seed + prior.review.contrast()} & {key(q) for q, _ in pairs}:
        raise ValueError("Training overlap")
    fresh = [
        dict(id=f"{name.upper()}-{i:02}", prompt=q, expected=y)
        for i, (q, y) in enumerate(pairs, 1)
    ]
    report = run(
        project,
        "p2-672",
        baseline,
        fresh,
        strategies={"refit": {selection["selected"]: lambda _: predict}},
        prefix=name,
        rounds=10,
        trials=1,
    )
    report = assess(report)
    write(project / f"{name}.json", report)
    print(json.dumps(report.get("live", report), indent=2))


if __name__ == "__main__":
    main()
