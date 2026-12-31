"""Search for a cheaper second opinion on the previous CLI queue."""

import json

import command_head as head
import continue_repair as previous
import numpy as np
import select_model

DATA = head.DATA.parent / "cascade"
MODELS = ("smol", "qwen2", "qwen3")


def dataset():
    train, dev = head.datasets()
    last = json.loads((head.DATA / "independent.json").read_text())
    refit = json.loads((head.DATA / "selection.json").read_text())["refit"]["picks"]
    rows = [
        dict(
            id=r["id"],
            prompt=r["prompt"],
            expected=r["expected"],
            after=p or r["after"],
        )
        for r, p in zip(dev, refit, strict=True)
    ]
    fallback = json.loads((head.DATA / "independent-explicit.json").read_text())["rows"]
    import auto_repair

    index = auto_repair.index(previous.frozen()["aliases"])
    for (q, y), r, p in zip(
        last,
        fallback,
        json.loads((head.DATA / "independent-picks.json").read_text()),
        strict=True,
    ):
        rows.append(
            dict(
                id=r["id"],
                prompt=q,
                expected=y,
                after=p or auto_repair.route(q, index) or r["reuse_answer"],
            )
        )
    return train, rows


def fit(raw, targets, pool, penalty):
    x, center = head.design(raw[: len(targets)], pool)
    dual = np.linalg.solve(x @ x.T + np.eye(len(x)) * penalty, targets)
    return center, x.T @ dual


def evaluate(raw, pool, params):
    center, weight = params
    return head.design(raw, pool, center)[0] @ weight


def gap(scores):
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def search(folder):
    train, rows = dataset()
    y = head.targets(train, rows[:216])
    best = {}
    count = 0
    labels = np.array(head.LABELS)
    truth = np.array([r["expected"] for r in rows])
    correct = truth == [r["after"] for r in rows]
    for style in head.PREFIX:
        raw = {
            m: np.concatenate(
                [
                    np.load(folder / "verify-features" / f"{m}-{style}.npy"),
                    np.load(folder / f"{m}-{style}-96.npy"),
                ]
            )
            for m in MODELS
        }
        for pool in ("mean", "last", "both"):
            for penalty in head.PENALTIES:
                scores = {
                    m: evaluate(x[len(train) :], pool, fit(x, y, pool, penalty))
                    for m, x in raw.items()
                }
                for first in MODELS:
                    a = scores[first]
                    lead = gap(a)
                    for second in MODELS:
                        if first == second:
                            continue
                        for weight in (0.25, 0.5, 0.75, 1.0):
                            combined = (1 - weight) * a + weight * scores[second]
                            for cutoff in (
                                0,
                                0.025,
                                0.05,
                                0.075,
                                0.1,
                                0.15,
                                0.2,
                                0.3,
                                0.4,
                            ):
                                if not cutoff and (
                                    weight != 0.5
                                    or second != next(m for m in MODELS if m != first)
                                ):
                                    continue
                                count += 1
                                defer = lead < cutoff
                                pred = labels[
                                    np.where(defer, combined.argmax(1), a.argmax(1))
                                ]
                                reg = int((correct & (pred != truth)).sum())
                                total = int((pred == truth).sum())
                                calls = len(rows) + int(defer.sum())
                                if calls >= 629:
                                    continue
                                key = (reg, -total, calls)
                                if first not in best or key < best[first][0]:
                                    spec = dict(
                                        first=first,
                                        second=second,
                                        style=style,
                                        pool=pool,
                                        penalty=penalty,
                                        weight=weight,
                                        cutoff=cutoff,
                                    )
                                    best[first] = (
                                        key,
                                        dict(
                                            spec=spec,
                                            calls=calls,
                                            correct=total,
                                            regressed=reg,
                                            answers=pred.tolist(),
                                        ),
                                    )
    print(count)
    for key, v in best.values():
        print(
            key,
            v["spec"],
            [
                r["id"]
                for r, p in zip(rows, v["answers"], strict=True)
                if p != r["expected"]
            ],
        )
    previous.write(
        folder / "screen.json",
        dict(count=count, finalists=[v for _, v in best.values()]),
    )


def responder(spec, params, runtimes):
    def score(name, q):
        raw = head.features(runtimes[name], spec["style"], [q])
        return evaluate(
            raw, spec["pool"], (params[name + "_center"], params[name + "_weight"])
        )

    def answer(q):
        s = score(spec["first"], q)
        defer = bool(gap(s)[0] < spec["cutoff"])
        if defer:
            w = spec["weight"]
            s = (1 - w) * s + w * score(spec["second"], q)
        return head.LABELS[s.argmax()], 1 + int(defer)

    return answer


def parameters(folder, spec, refit):
    train, rows = dataset()
    y = head.targets(train, rows if refit else rows[:216])
    params = {}
    for m in (spec["first"], spec["second"]):
        style = spec["style"]
        x = np.concatenate(
            [
                np.load(folder / "verify-features" / f"{m}-{style}.npy"),
                np.load(folder / f"{m}-{style}-96.npy"),
            ]
        )
        params[m + "_center"], params[m + "_weight"] = fit(
            x, y, spec["pool"], spec["penalty"]
        )
    return params


def old_route(archive, runtimes, model_dir):
    import time_head

    old = time_head.incumbent(model_dir)
    spec = json.loads((head.DATA / "selection.json").read_text())["spec"]
    with np.load(archive) as a:
        params = dict(a)

    def answer(q):
        p = head.infer(spec, params, [q], model_dir, runtimes=runtimes)[0]
        if p is not None:
            return p, 2
        result, called = old(q)
        return result, 2 + int(called)

    return answer


def time_routes(routes, questions, rounds):
    from time import perf_counter_ns

    import time_head

    results = {k: [] for k in routes}
    times = {k: [[] for _ in range(rounds)] for k in routes}
    for i in range(-1, rounds):
        for j, q in enumerate(questions):
            for k in reversed(routes) if (i + j) % 2 else routes:
                start = perf_counter_ns()
                pair = routes[k](q)
                elapsed = perf_counter_ns() - start
                if i < 0:
                    results[k].append(pair)
                else:
                    if results[k][j] != pair:
                        raise ValueError("Unstable answer")
                    times[k][i].append(elapsed)
        print("pass", i, flush=True)
    return {
        k: dict(
            answers=[v[0] for v in results[k]],
            calls=[v[1] for v in results[k]],
            timing=time_head.summarize(times[k]),
        )
        for k in routes
    }


def screen(folder, archive, model_dir):
    train, rows = dataset()
    head.verify(folder / "verify-features", train, head.datasets()[1])
    report = json.loads((folder / "screen.json").read_text())
    runtimes = {m: head.load(m, model_dir) for m in MODELS}
    routes = {"prior": old_route(archive, runtimes, model_dir)}
    for trial in report["finalists"]:
        spec = trial["spec"]
        routes[spec["first"]] = responder(
            spec, parameters(folder, spec, False), runtimes
        )
    results = time_routes(routes, [r["prompt"] for r in rows], 2)
    assert results["prior"]["answers"] == [r["after"] for r in rows]
    for trial in report["finalists"]:
        r = results[trial["spec"]["first"]]
        assert r["answers"] == trial["answers"] and sum(r["calls"]) == trial["calls"]
        trial.update(timing=r["timing"])
    report["prior"] = results["prior"]["timing"]
    previous.write(folder / "timed.json", report)
    print([(k, v["timing"]["mean_ms"]) for k, v in results.items()])


def choose(project, rows, report):
    memory = select_model.baseline(project, "pair-312", rows)
    if (
        memory["unresolved"]
        != json.loads((head.DATA / "report.json").read_text())["next_failures"]
    ):
        raise ValueError("Unexpected prior failures")
    good = []
    for t in report["finalists"]:
        checked = select_model.compare(
            project, "pair-312", "first-" + t["spec"]["first"], rows, t["answers"]
        )
        if (
            checked["after"] != t["correct"]
            or len(checked["regressed"]) != t["regressed"]
        ):
            raise ValueError("Yoomi disagrees with local score")
        if (
            not checked["regressed"]
            and checked["fixed"]
            and t["calls"] < 629
            and t["timing"]["mean_ms"] < report["prior"]["mean_ms"]
        ):
            good.append(t)
    return min(good, key=lambda t: (-t["correct"], t["calls"], t["timing"]["mean_ms"]))


def finalize(folder, project, model_dir):
    import hashlib

    _, rows = dataset()
    report = json.loads((folder / "timed.json").read_text())
    project.mkdir(parents=True)
    winner = choose(project, rows, report)
    spec = winner["spec"]
    print("Selected", spec, flush=True)
    params = parameters(folder, spec, True)
    weights = project / "cascade.npz"
    np.savez(weights, **params)
    runtimes = {m: head.load(m, model_dir) for m in (spec["first"], spec["second"])}
    fitted = time_routes(
        {"refit": responder(spec, params, runtimes)}, [r["prompt"] for r in rows], 2
    )["refit"]
    comparison = select_model.compare(
        project, "pair-312", "refit-312", rows, fitted["answers"]
    )
    report.update(
        selected=spec,
        refit=fitted,
        comparison=comparison,
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
    )
    print(comparison, sum(fitted["calls"]), fitted["timing"])
    previous.write(DATA / "selection.json", report)


def load_route(weights, model_dir, runtimes=None):
    import hashlib

    selection = json.loads((DATA / "selection.json").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != selection["sha256"]:
        raise ValueError("Changed cascade weights")
    spec = selection["selected"]
    with np.load(weights) as a:
        params = dict(a)
    if runtimes is None:
        runtimes = {m: head.load(m, model_dir) for m in (spec["first"], spec["second"])}
    return responder(spec, params, runtimes)


def fresh(project, archive, model_dir):
    pairs = previous.checked(
        DATA / "fresh.json",
        "6625c20f7b151a2a517d91658142117ea6f6e90640cfad0cee743df7e49c9f4a",
    )
    runtime = {m: head.load(m, model_dir) for m in MODELS}
    routes = dict(
        pair=old_route(archive, runtime, model_dir),
        cascade=load_route(project / "cascade.npz", model_dir, runtime),
    )
    return time_routes(routes, [q for q, _ in pairs], 3)
