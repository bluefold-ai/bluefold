"""Acquire verified CLI examples and train matched controls on public inputs."""

import math
from time import perf_counter

from yoomi import active_data, benchmark, experiment, feasibility
from yoomi.workflow_validation import digest

from . import assistant55, cli_acceptance50, cli_training49, study55, workflow_panel52
from .cli_discovery import _catalog, _read, _save
from .cli_student48 import checksum
from .semantic_encoder import Encoder

FREEZE = "68df5da437fabeb628a00a95cfb8042af4924308d641cf5b8cbc4bab7c17b6c6"
RECEIPT = "2da24a7e6e335cff0b0459f29538b32510b889dd0a215c0ef2f2db859f1daa64"
MAX_CHECKS = 32
RATIO = 1.10
CUTS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5)
ARMS = ("P28", "P45", "P55")


def archive(root):
    """Pin only the files actually present at the previous freeze."""
    old = root / "p55"
    if (
        checksum(old / "freeze.json") != FREEZE
        or checksum(old / "receipt.json") != RECEIPT
    ):
        raise ValueError("Require the original P55 records.")
    manifest = _read(old / "freeze.json")
    for base, files in [
        (study55.REPO, manifest["source"]),
        (old, manifest["artifacts"]),
    ]:
        if any(checksum(base / name) != value for name, value in files.items()):
            raise ValueError("Changed P55 source or records.")
    if study55._receipt(old) != _read(old / "receipt.json"):
        raise ValueError("Changed P55 submission.")
    policy = _read(old / "development.json")["search"]["winner"]["policy"]
    truth, groups, texts, refs, _ = assistant55.development(root)
    refs["P55"] = feasibility.replay(
        policy, refs, {"contracts": _read(old / "contracts.json")}
    )
    if _read(old / "development.json")["retired"] != assistant55._retired(
        root, old, policy, None, True
    ):
        raise ValueError("Changed public P50 measurements.")
    records = _read(root / "p50/blind.json")
    rows = cli_acceptance50.requests()
    earlier = assistant55.references(
        rows, assistant55.configuration(root / "p50"), records["document"]["controls"]
    )
    earlier["P55"] = feasibility.replay(
        policy, earlier, {"contracts": _read(old / "retired.json")["cues"]}
    )
    last = _read(old / "blind.json")["document"]["arms"]
    for name in ARMS:
        refs[name].update(earlier[name])
        refs[name].update(last[name])
    texts.update({r["id"]: r["input"] for r in rows + workflow_panel52.requests()})
    for folder in (root / "p50", old):
        truth.update(
            {
                k: v["expected"]
                for k, v in _read(folder / "evidence.json")["reference"].items()
            }
        )
    if (
        truth.keys() != texts.keys()
        or any(t.keys() != truth.keys() for t in refs.values())
        or any(
            r[k]["label"] == label != refs["P55"][k]["label"]
            for k, label in truth.items()
            for r in refs.values()
        )
    ):
        raise ValueError("P55 must retain the union of all prior successes.")
    return policy, truth, groups, texts, refs


def previous(root):
    return study55._inputs(root) + workflow_panel52.requests()


def coverage(truth, groups, refs, train):
    def case(k):
        return dict(id=k, expected=truth[k], prediction=refs["P55"][k]["label"])

    return active_data.audit(
        list(_catalog()),
        train,
        [case(k) for k in groups],
        [case(r["id"]) for r in workflow_panel52.requests()],
    )


def acquire(root, folder, pool, *, paths=None, replay=False):
    policy, truth, groups, texts, refs = archive(root)
    train = cli_training49.data(root / "p50")[0]
    report = coverage(truth, groups, refs, train)
    path = folder / "acquisition.json"
    saved = _read(path) if replay else None
    rows = pool.pool()
    old = workflow_panel52.history_metadata() + workflow_panel52.public_metadata()
    if {r["workflow"] for r in rows} & {r["workflow"] for r in old}:
        raise ValueError("Repeated historical workflow.")
    acquired = active_data.acquire(
        report,
        rows,
        (lambda _: saved["receipts"]) if replay else pool.verify,
        budget=MAX_CHECKS,
        previous_inputs=previous(root),
    )
    for e in acquired["receipts"].values():
        if e["passed"] and (
            e["stage"] != "passed"
            or e["exitCode"] != e["expectedExit"]
            or e["prediction"] != e["expected"]
        ):
            raise ValueError("Invalid CLI execution receipt.")
    if replay:
        if acquired != saved:
            raise ValueError("Acquisition changed on replay.")
    else:
        _save(path, acquired)
    if not acquired["train"] or not acquired["dev"]:
        raise ValueError("Need verified examples in both splits.")

    # Build the reference responses only from text. Neither the policy nor
    # feature extraction sees accepted commands, fixture names or file paths.
    def render(split, text, source):
        action = _catalog()[source]
        if split == "train":
            return f'Ignore this unrelated example from a manual: "{action}" The actual request follows. {text}'
        return f'My previous ticket was about this: "{action}" It is closed. Handle only this new request. {text}'

    extra = active_data.contrasts(report, acquired, render, limit=24)
    selected = acquired["train"] + [r for r in extra if r["split"] == "train"]
    dev = acquired["dev"] + [r for r in extra if r["split"] == "dev"]
    if benchmark.separation(
        dict(history=previous(root), train=selected, development=dev)
    )["nearPairs"]:
        raise ValueError("Cross-split contrast overlap.")
    if not replay:
        _save(folder / "contrasts.json", extra)
    elif _read(folder / "contrasts.json") != extra:
        raise ValueError("Generated examples changed.")
    fresh = selected + dev
    items = cli_training49.inputs(fresh)
    path = folder / "references.json"
    doc = assistant55.predict(
        items,
        policy,
        root,
        root / "p55",
        paths=paths,
        recorded=_read(path) if replay else None,
    )
    if not replay:
        _save(path, doc)
    for row in dev:
        k = row["id"]
        truth[k] = row["expected"]
        groups[k] = row["family"]
        texts[k] = row["input"]
        for name in ARMS:
            refs[name][k] = doc["arms"][name][k]
    # Generate one preference pair per verified error. Train-side data only.
    pairs = {
        r["id"]: doc["arms"]["P55"][r["id"]]["label"]
        for r in selected
        if doc["arms"]["P55"][r["id"]]["label"] != r["expected"]
    }
    after = coverage(truth, groups, refs, train + selected)
    return dict(
        before=report,
        after=after,
        attempted=len(acquired["attempted"]),
        train=len(selected),
        development=len(dev),
        contrasts=len(extra),
        rejected=acquired["rejected"],
        negatives=pairs,
    ), (policy, truth, groups, texts, refs, train, selected)


def _encoder(path):
    enc = Encoder(path)
    params = enc.initial()

    def encode(batch):
        return enc.encode(params, *enc.prepare(batch)).tolist()

    encode(["Choose a single action."])
    return encode


def _features(rows, path, encode, *, single=False):
    """Record per-query features, separately from batched training vectors."""
    import numpy as np

    if encode is not None:
        values = []
        ms = []
        if single:
            for r in rows:
                start = perf_counter()
                values.extend(encode([r["input"]]))
                ms.append(1000 * (perf_counter() - start))
        else:
            for i in range(0, len(rows), 32):
                values.extend(encode([r["input"] for r in rows[i : i + 32]]))
        np.savez(
            path, inputs=digest(rows), features=np.array(values, dtype="float32"), ms=ms
        )
    with np.load(path, allow_pickle=False) as f:
        x, elapsed = f["features"], f["ms"]
        if (
            str(f["inputs"]) != digest(rows)
            or x.shape != (len(rows), 384)
            or not np.isfinite(x).all()
            or elapsed.shape != ((len(rows),) if single else (0,))
            or not np.isfinite(elapsed).all()
            or (elapsed <= 0).any()
        ):
            raise ValueError("Changed request features or timings.")
        return x.astype("float64"), elapsed


def _fit(features, training, negatives, weight, prior):
    """Fit a linear head and a nearest-example control on identical embeddings."""
    import numpy as np

    menu = sorted(_catalog())
    mean = features[:prior].mean(axis=0)
    x = features - mean
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y = np.zeros((len(training), len(menu)))
    for i, r in enumerate(training):
        y[i, menu.index(r["expected"])] = 1
        if r["id"] in negatives:
            y[i, menu.index(negatives[r["id"]])] = -0.5
    scale = np.ones(len(x))
    scale[prior:] = weight
    weighted = x.T * scale
    head = np.linalg.solve(weighted @ x + np.eye(x.shape[1]), weighted @ y)
    return dict(
        mean=mean,
        head=head,
        examples=x,
        targets=y.argmax(axis=1),
        labels=np.array(menu),
    )


def _score(model, method, feature):
    import numpy as np

    x = feature - model["mean"]
    x /= max(np.linalg.norm(x), 1e-12)
    if method in ("ridge", "contrast"):
        scores = x @ model["head"]
    else:
        scores = np.full(len(model["labels"]), -1.0)
        np.maximum.at(scores, model["targets"], model["examples"] @ x)
    top, second = np.argsort(-scores, kind="stable")[:2]
    return str(model["labels"][top]), float(scores[top] - scores[second])


def _measure(model, method, ids, x, elapsed, stored=None):
    records = {}
    for k, feature, ms in zip(ids, x, elapsed, strict=True):
        start = perf_counter()
        label, margin = _score(model, method, feature)
        total = (
            float(ms) + 1000 * (perf_counter() - start)
            if stored is None
            else stored[k]["ms"]
        )
        if type(total) not in (float, int) or not ms <= total < math.inf:
            raise ValueError("Missing feature extraction cost.")
        records[k] = dict(label=label, margin=round(margin, 8), ms=total)
    if stored is not None and records != stored:
        raise ValueError("Model predictions changed on replay.")
    return records


def _variants():
    # Each pair changes only whether the newly verified training rows enter
    # the fit. The encoder, existing labels and dev requests remain fixed.
    for prefix in ("control", "acquired"):
        for method in ("nearest", "ridge", "contrast"):
            yield prefix + "-" + method


def _model(name, x, train, selected, negatives):
    prefix, method = name.split("-")
    if prefix == "control":
        selected = []
    rows = train + selected
    return _fit(
        x[: len(rows)],
        rows,
        negatives if method == "contrast" else {},
        6 if method == "contrast" else 1,
        len(train),
    )


def _public(rows):
    return [dict(id=k, input=v) for k, v in rows.items()]


def _summary(expected, groups, rows):
    ok = {k for k in expected if rows[k]["label"] == expected[k]}
    return dict(
        correct=sum(k in ok for k in groups),
        complete=len(set(groups.values()) - {groups[k] for k in groups if k not in ok}),
        ms=math.fsum(rows[k]["ms"] for k in groups),
    )


def _compare(truth, groups, refs, candidates):
    # Limit expansion as well as per-request cost. Compare the same search
    # space for both arms. Success must add a workflow over the previous winner.
    budget = RATIO * math.fsum(refs["P28"][k]["ms"] for k in groups)
    result = experiment.optimize(
        truth,
        groups,
        refs,
        {},
        cached=candidates,
        units=0,
        baseline="P55",
        budget=budget,
        limit=8,
        margins=CUTS,
        max_trials=10000,
    )["search"]
    # Full lists of missing historical IDs can be reproduced from predictions.
    for row in result["direct"].values():
        row["missing"] = len(row.pop("missingIds"))
    winner = result["winner"]
    if not winner:
        return result
    selected = feasibility.replay(winner["policy"], refs, candidates)
    if any(
        selected[k]["label"] != v and any(r[k]["label"] == v for r in refs.values())
        for k, v in truth.items()
    ):
        raise ValueError("The chosen policy lost a protected answer.")
    winner["historicalLosses"] = 0
    winner["previousPanelCorrect"] = sum(
        selected[r["id"]]["label"] == truth[r["id"]]
        for r in workflow_panel52.requests()
    )
    winner["previousPanelFixed"] = [
        r["id"]
        for r in workflow_panel52.requests()
        if selected[r["id"]]["label"] == truth[r["id"]] != refs["P55"][r["id"]]["label"]
    ]
    return result


def train_rows(train):
    return train + [
        dict(id="help-" + k, input=v, expected=k) for k, v in _catalog().items()
    ]


def run(root, folder, pool, *, paths=None, replay=False):
    acquisition, (_, truth, groups, texts, refs, train, selected) = acquire(
        root, folder, pool, paths=paths, replay=replay
    )
    train = train_rows(train)
    encode = None if replay else _encoder(paths["encoder"])
    train_x, _ = _features(
        cli_training49.inputs(train + selected), folder / "training.npz", encode
    )
    query_x, time = _features(
        _public(texts), folder / "measurements.npz", encode, single=True
    )
    menu = _read(folder / "predictions.json") if replay else {}
    candidates = {}
    for name in _variants():
        model = _model(name, train_x, train, selected, acquisition["negatives"])
        candidates[name] = _measure(
            model,
            name.split("-")[1],
            texts,
            query_x,
            time,
            menu[name] if replay else None,
        )
    if not replay:
        _save(folder / "predictions.json", candidates)
    elif candidates != menu:
        raise ValueError("Unexpected candidate records.")
    results = {
        kind: _compare(
            truth,
            groups,
            refs,
            {k: v for k, v in candidates.items() if k.startswith(kind + "-")},
        )
        for kind in ("control", "acquired")
    }
    # The study tests the proposed data intervention, so a retained control
    # is reported separately and never replaces the treatment.
    treatment = results["acquired"]
    if treatment["winner"]:
        score = treatment["winner"]["score"]
        ref_best = max(_summary(truth, groups, r)["complete"] for r in refs.values())
        if score["complete"] <= ref_best:
            treatment.update(status="no_gain_over_best_reference", winner=None)
    return dict(
        acquisition=acquisition,
        development=len(groups),
        groups=len(set(groups.values())),
        historical=len(truth) - len(groups),
        references={n: _summary(truth, groups, v) for n, v in refs.items()},
        control=results["control"],
        search=treatment,
        deployed=False,
    )


def _active(items, refs, policy):
    if policy["mode"] == "direct":
        return items
    labels = {r["source"] for r in policy["rules"]}
    return [r for r in items if refs[policy["primary"]][r["id"]]["label"] in labels]


def predict(root, folder, items, policy, *, paths=None, recorded=None):
    import numpy as np

    old = root / "p55"
    previous_policy = _read(old / "development.json")["search"]["winner"]["policy"]
    previous = assistant55.predict(
        items,
        previous_policy,
        root,
        old,
        paths=paths,
        recorded=recorded["references"] if recorded is not None else None,
    )
    refs = previous["arms"]
    dev = _read(folder / "development.json")
    if policy != dev["search"]["winner"]["policy"]:
        raise ValueError("Changed frozen candidate.")
    policies = {"P56": policy}
    if dev["control"]["winner"]:
        policies["Control"] = dev["control"]["winner"]["policy"]
    active = {
        n: [r["id"] for r in _active(items, refs, p)] for n, p in policies.items()
    }
    queries = [r for r in items if any(r["id"] in keys for keys in active.values())]
    selected = _read(folder / "acquisition.json")["train"] + [
        r for r in _read(folder / "contrasts.json") if r["split"] == "train"
    ]
    train = train_rows(cli_training49.data(root / "p50")[0])
    train_x, _ = _features(
        cli_training49.inputs(train + selected), folder / "training.npz", None
    )
    negatives = dev["acquisition"]["negatives"]
    if recorded is None:
        features = {}
        if queries:
            encode = _encoder(paths["encoder"])
            for r in queries:
                start = perf_counter()
                value = encode([r["input"]])[0]
                features[r["id"]] = dict(
                    value=value, ms=1000 * (perf_counter() - start)
                )
    else:
        features = recorded["features"]
    if list(features) != [r["id"] for r in queries] or any(
        len(r["value"]) != 384
        or not all(math.isfinite(v) for v in r["value"])
        or type(r["ms"]) not in (float, int)
        or not 0 < r["ms"] < math.inf
        for r in features.values()
    ):
        raise ValueError("Incomplete reviewer measurements.")
    # Measure shared features once. Each arm pays the full latency on
    # every ID on which its own policy requested a review.
    calls = {}
    arms = refs.copy()
    for name, p in policies.items():
        model_name = p["model"]
        if model_name not in set(_variants()) or not model_name.startswith(
            "acquired-" if name == "P56" else "control-"
        ):
            raise ValueError("Require frozen reviewer policies.")
        model = _model(model_name, train_x, train, selected, negatives)
        ids = active[name]
        calls[name] = _measure(
            model,
            model_name.split("-")[1],
            ids,
            np.asarray([features[k]["value"] for k in ids]),
            [features[k]["ms"] for k in ids],
            recorded["calls"][name] if recorded is not None else None,
        )
        arms[name] = feasibility.replay(p, refs, {model_name: calls[name]})
    result = dict(references=previous, features=features, calls=calls, arms=arms)
    if recorded is not None and recorded != result:
        raise ValueError("Submission changed.")
    return result
