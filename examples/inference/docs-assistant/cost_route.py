"""Search for a cheaper second opinion on the previous CLI queue."""

import json

import command_head as head
import continue_repair as previous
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
    import numpy as np

    x, center = head.design(raw[: len(targets)], pool)
    dual = np.linalg.solve(x @ x.T + np.eye(len(x)) * penalty, targets)
    return center, x.T @ dual


def evaluate(raw, pool, params):
    center, weight = params
    return head.design(raw, pool, center)[0] @ weight


def gap(scores):
    import numpy as np

    top = np.partition(scores, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def prepare(folder, model_dir):
    """Recreate all encodings from the prior training data and 96 former holdouts."""
    import numpy as np

    folder.mkdir(parents=True)
    head.extract(folder / "verify-features", model_dir)
    questions = [r["prompt"] for r in dataset()[1][216:]]
    for m in MODELS:
        runtime = head.load(m, model_dir)
        for style in head.PREFIX:
            np.save(
                folder / f"{m}-{style}-96.npy", head.features(runtime, style, questions)
            )
    search(folder)


def search(folder):
    import numpy as np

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
    import numpy as np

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
    import hashlib

    import numpy as np
    import time_head

    old = time_head.incumbent(model_dir)
    saved = json.loads((head.DATA / "selection.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != saved["weights_sha256"]:
        raise ValueError("Previous weights changed")
    spec = saved["spec"]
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
    if (
        results["prior"]["answers"] != [r["after"] for r in rows]
        or sum(results["prior"]["calls"]) != 629
    ):
        raise ValueError("Previous model changed")
    for trial in report["finalists"]:
        r = results[trial["spec"]["first"]]
        if r["answers"] != trial["answers"] or sum(r["calls"]) != trial["calls"]:
            raise ValueError("Measured answers disagree with the search")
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

    import numpy as np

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

    import numpy as np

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


def verify(project, *, replay=True):
    from yoomi import api

    _, rows = dataset()
    saved = json.loads((DATA / "selection.json").read_text())
    refit = saved["refit"]
    if replay:
        project.mkdir(parents=True)
        if choose(project, rows, saved)["spec"] != saved["selected"]:
            raise ValueError("Selection changed")
        check = select_model.compare(
            project, "pair-312", "refit-312", rows, refit["answers"]
        )
        if check != saved["comparison"]:
            raise ValueError("Changed development results")
    new = previous.checked(
        DATA / "fresh.json",
        "6625c20f7b151a2a517d91658142117ea6f6e90640cfad0cee743df7e49c9f4a",
    )
    trials = json.loads((DATA / "measurements.json").read_text())
    pair, cascade = trials["pair"], trials["cascade"]
    requests = [
        dict(id=f"COST-{i:02d}", prompt=q, expected=y, after=a)
        for i, ((q, y), a) in enumerate(zip(new, pair["answers"], strict=True), 1)
    ]
    select_model.baseline(project, "pair-new", requests)
    result = select_model.compare(
        project, "pair-new", "cascade-new", requests, cascade["answers"]
    )
    all_rows = rows + requests
    predictions = refit["answers"] + cascade["answers"]
    select_model.baseline(project, "pair-384", all_rows)
    select_model.compare(project, "pair-384", "cascade-384", all_rows, predictions)
    memory = api.regression_memory(project, "pair-384", ["cascade-384"])
    pending = set(memory["unresolved"])
    prior = {r["id"] for r in rows[:111]} | set(memory["priority"])
    queue = sorted(
        memory["inputs"],
        key=lambda r: (
            r["id"] not in result["regressed"],
            r["id"] not in pending,
            r["id"] not in prior,
        ),
    )
    if len({r["id"] for r in queue}) != 384:
        raise ValueError("Missing requests")
    failures = {
        r["id"]: dict(**r, candidate=p)
        for r, p in zip(all_rows, predictions, strict=True)
        if r["id"] in pending
    }
    (project / "next.jsonl").write_text("".join(json.dumps(r) + "\n" for r in queue))
    (project / "failures.jsonl").write_text(
        "".join(
            json.dumps(failures[r["id"]]) + "\n" for r in queue if r["id"] in failures
        )
    )
    faster = (
        sum(cascade["calls"]) < sum(pair["calls"])
        and cascade["timing"]["mean_ms"] < pair["timing"]["mean_ms"]
    )
    passed = (
        not pending
        and faster
        and result["status"] == "passed"
        and saved["comparison"]["status"] == "passed"
    )
    return dict(
        fresh=result,
        previous_calls=sum(pair["calls"]),
        candidate_calls=sum(cascade["calls"]),
        next_failures=[r["id"] for r in queue if r["id"] in pending],
        decision="review" if passed else "blocked",
    )


def main():
    import argparse
    from pathlib import Path

    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="New replay project")
    parser.add_argument(
        "--fit-from", type=Path, help="Training features from command_head.py"
    )
    parser.add_argument("--model-dir", type=Path, help="Pinned local Qwen2.5 folder")
    args = parser.parse_args()
    report = verify(args.project)
    if report != json.loads((DATA / "report.json").read_text()):
        raise ValueError("Comparison changed")
    if args.fit_from:
        import hashlib

        train, dev = head.datasets()
        head.verify(args.fit_from, train, dev)
        train, rows = dataset()
        spec = json.loads((DATA / "selection.json").read_text())
        y = head.targets(train, rows)
        params = {}
        for m in (spec["selected"]["first"], spec["selected"]["second"]):
            configuration = spec["selected"]
            style = configuration["style"]
            x = np.load(args.fit_from / f"{m}-{style}.npy")
            extra = head.features(
                head.load(m, args.model_dir),
                style,
                [r["prompt"] for r in rows[len(dev) :]],
            )
            params[m + "_center"], params[m + "_weight"] = fit(
                np.concatenate([x, extra]),
                y,
                configuration["pool"],
                configuration["penalty"],
            )
        weights = args.project / "cascade.npz"
        np.savez(weights, **params)
        if hashlib.sha256(weights.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Different fitted weights")
    print(report)


if __name__ == "__main__":
    main()
