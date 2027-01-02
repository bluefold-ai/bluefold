"""Development adapters for the CLI workflow study. Never read new task labels."""

import math
import re
from functools import partial
from time import perf_counter

from yoomi import experiment, feasibility, optimization, research_text

from . import (
    cli_acceptance50,
    cli_check45,
    cli_check50,
    cli_fit44,
    cli_frame45,
    cli_guard43,
    cli_joint50,
    cli_search44,
    cli_student48,
    cli_teacher46,
    cli_training49,
    cli_trial45,
    retention54,
)
from .cli_discovery import _read, _save

# Public command contracts from cli_teacher46.DOCS. A missing or conflicting
# cue abstains. Each direction still needs development support and a veto check.
_INTENT = {
    "split": (
        r"\b(unpartitioned|unsplit|undivided|unseparated)\b|\b(single|one) (raw |source )?(collection|corpus|dataset)\b",
    ),
    "results": (
        r"\babsolute (score|accuracy|quality)|\b(single|one|only|original|individual) (?:[a-z-]+ ){0,3}(report|artifact|csv|table|export|file)\b",
        r"\b(accuracy|measurements|mean|means|attempts|scores|metrics|variants)\b",
    ),
    "comparisons": (
        r"\b(archived|stored|prior|previous|saved|filed)\b",
        r"head.to.head|paired (analysis|evaluation)|comparison (history|identifiers)|saved comparison",
    ),
    "watch": (
        r"\b(job|run|training)\b",
        r"\b(status|progress|step|snapshot)\b",
        r"\b(single|once|one.off|one.time|current|latest)\b",
    ),
    "agents": (
        r"\b(assistants?|planners?|agents?)\b",
        r"\b(tokens?|spend|usage|consumption)\b",
    ),
    "settings": (
        r"\b(default|supported|allowed|available)\b",
        r"\b(parameters?|rank|batch size|hyperparameters?)\b",
    ),
    "import": (
        r"\b(predictions|answers|responses|replies)\b",
        r"\b(attach|import|recorded|load|upload)\b",
        r"\b(file|external|elsewhere)\b",
    ),
    "sample": (
        r"\b(built.in|sample|tutorial)\b",
        r"\b(datasets?|files?|examples?)\b",
        r"\b(write|put|create|generate)\b",
    ),
    "log": (r"\b(trainer state|metrics file)\b", r"\b(loss|losses|metric values)\b"),
}
_PATTERNS = {n: [re.compile(x) for x in group] for n, group in _INTENT.items()}


def intent(text):
    text = " ".join(text.casefold().split())
    if (
        re.search(r"\b(better|worse|relative|gains|losses)\b", text)
        and "accuracy" in text
    ):
        return "abstain"
    found = [n for n, group in _PATTERNS.items() if all(r.search(text) for r in group)]
    return found[0] if len(found) == 1 else "abstain"


def contracts(rows, recorded=None):
    result = {}
    for k, text in rows.items():
        start = perf_counter()
        label = intent(text)
        ms = 1000 * (perf_counter() - start) if recorded is None else recorded[k]["ms"]
        result[k] = dict(label=label, ms=ms, margin=float(label != "abstain"))
    if recorded is not None and result != recorded:
        raise ValueError("Changed contract decisions.")
    return result


def _prices(config, controls, previous, structured, selected):
    conf, _, rules = config
    plan = conf["plan"]
    policy = cli_fit44.seed(plan["seed"])
    signals = controls["primary"]["signals"]
    semantic = controls["semantic"]["records"]
    use = set(cli_search44.eligible(signals, plan["sources"]))
    active = {r["source"] for r in rules}
    charged = {}
    for k, row in signals.items():
        ms = cli_guard43.routing(policy, {k: row})[1]["totalMs"]
        if k in use:
            ms += semantic[k]["ms"]
        if previous[k] in active:
            ms += structured[k]["ms"]
        charged[k] = dict(label=selected[k], ms=ms)
    return charged


def references(rows, config, doc):
    choices, costs = cli_check45._routes(rows, config, doc)
    signals = doc["controls"]["primary"]["signals"]
    primary = {
        k: dict(label=v["primary"], ms=v["primaryMs"]) for k, v in signals.items()
    }
    selected = _prices(
        config,
        doc["controls"],
        choices["previous"],
        doc["predictions"]["records"],
        choices["selected"],
    )
    for name, records in [("baseline", primary), ("selected", selected)]:
        if not math.isclose(
            math.fsum(r["ms"] for r in records.values()), costs[name]["totalMs"]
        ):
            raise ValueError("Reference timings do not add up.")
    return {"P28": primary, "P45": selected}


def configuration(archive):
    prev = _read(archive / "previous.json")
    return prev["conf"], prev["head"], prev["rules"]


def development(root):
    archive, prev = root / "p50", root / "p45"
    frozen = archive / "frozen.json"
    if cli_student48.checksum(frozen) != retention54.FROZEN:
        raise ValueError("Use the original P50 development archive.")
    for name, digest in _read(frozen)["artifacts"].items():
        if cli_student48.checksum(archive / name) != digest:
            raise ValueError(f"Changed P50 artifact {name}.")
    config = configuration(archive)
    if (
        cli_student48.checksum(root / "p44/blind.json")
        != cli_training49.ARCHIVES["p44/blind"]
    ):
        raise ValueError("Changed P44 controls.")
    for name in ("p45/blind", "p45/signals"):
        if (
            cli_student48.checksum(root / (name + ".json"))
            != cli_training49.ARCHIVES[name]
        ):
            raise ValueError("Changed P45 controls.")
    history = _read(prev / "history.json")
    if cli_trial45.routes._digest(history) != cli_trial45.routes.HISTORY:
        raise ValueError("Changed P45 history.")
    plan = _read(prev / "plan.json")
    if (
        cli_student48.checksum(prev / "frozen.json") != cli_joint50.PREVIOUS
        or cli_student48.checksum(prev / "plan.json")
        != _read(prev / "frozen.json")["plan.json"]
    ):
        raise ValueError("Changed P45 calibration.")
    if (
        cli_student48.checksum(prev / "predictions.json")
        != plan["files"]["predictions.json"]
    ):
        raise ValueError("Changed P45 recordings.")
    if (
        cli_student48.checksum(prev / "search.json")
        != _read(prev / "frozen.json")["search.json"]
    ):
        raise ValueError("Changed P45 winner.")
    name = _read(prev / "search.json")["winner"]
    preds = _read(prev / "predictions.json")[name]["records"]
    old = history["routes"]["previous"]
    chosen = cli_trial45.classify(old, preds, config[2])
    first = _read(root / "p44/blind.json")["document"]
    # Only the 88 development requests earn quality credit or incur budget.
    # Earlier rows protect decisions without contributing timing observations.
    p45 = {k: dict(label=v, ms=0) for k, v in chosen.items()}
    p45.update(_prices(config, first, old, preds, chosen))
    p45.update(
        references(
            cli_training49.pairs.requests(),
            config,
            _read(prev / "blind.json")["document"],
        )["P45"]
    )
    truth, groups = cli_training49.panel(archive)
    data = [r for panel in cli_frame45.panels(prev).values() for r in panel]
    truth.update({r["id"]: r["expected"] for r in data})
    texts = {r["id"]: r["input"] for r in data + cli_training49.pairs.requests()}
    refs = dict(P28=_read(archive / "baseline.json"), P45=p45)
    aliases = {
        r["source"].removeprefix("prior/"): r["id"]
        for r in cli_training49.demos.demos()
        if r["variant"] == "seed"
    }
    return truth, groups, texts, refs, {k: aliases.get(k, k) for k in truth}


def _project(records, aliases):
    return {k: records[v] for k, v in aliases.items()}


def _text_calls(texts, model, cues, recorded=None):
    records = {}
    for k, text in texts.items():
        if cues[k]["label"] != "abstain":
            records[k] = cues[k]
            continue
        start = perf_counter()
        scores = model.scores(text)
        top, second = sorted(scores, key=scores.get, reverse=True)[:2]
        ms = (
            (perf_counter() - start) * 1000 + cues[k]["ms"]
            if recorded is None
            else recorded[k]["ms"]
        )
        records[k] = dict(label=top, margin=scores[top] - scores[second], ms=ms)
    if recorded is not None and recorded != records:
        raise ValueError("Changed research decisions.")
    return records


def _research(root, folder, name, texts, cues, replay):
    path = folder / f"research-{name}.json"
    if replay:
        data = _read(path)
        return _text_calls(
            texts, research_text.load_model(data["model"]), cues, data["records"]
        )
    train, _ = cli_training49.data(root / "p50")
    model = research_text.train(train, name)
    calls = _text_calls(texts, model, cues)
    _save(path, dict(model=research_text.export_model(model), records=calls))
    return calls


def _retired(root, folder, policy, paths, replay):
    # The previously published P50 set can only veto a frozen development
    # winner. It contributes no new proposals, thresholds or quality credit.
    old = root / "p50"
    if (
        cli_student48.checksum(old / "receipt.json")
        != "f70340d71aded451363137344f5d592cc328807afb16c84ab5f444d72b2bce8d"
        or cli_check50.cli_check43._receipt(old, retention54.FROZEN)
        != _read(old / "receipt.json")
    ):
        raise ValueError("Changed P50 regression records.")
    rows = cli_acceptance50.requests()
    known = _read(old / "blind.json")
    refs = references(rows, configuration(old), known["document"]["controls"])
    active = cli_check50._active(
        rows, {k: r["label"] for k, r in refs[policy["primary"]].items()}, policy
    )
    path = folder / "retired.json"
    name = policy["model"]
    reviewer, record = _decode(
        name,
        active,
        folder,
        root,
        paths=paths,
        recorded=_read(path) if replay else None,
    )
    if not replay:
        _save(path, record)
    selected = feasibility.replay(policy, refs, {name: reviewer})
    truth = {
        k: r["expected"] for k, r in _read(old / "evidence.json")["reference"].items()
    }
    losses = {
        n: sorted(
            k for k, label in truth.items() if arm[k] == label != selected[k]["label"]
        )
        for n, arm in known["routes"].items()
    }
    return dict(
        cases=len(truth),
        correct=sum(selected[k]["label"] == v for k, v in truth.items()),
        lost=losses,
        eligible=not any(losses.values()),
    )


def optimize(root, folder, *, replay=False, paths=None):
    archive = root / "p50"
    truth, groups, texts, refs, aliases = development(root)
    budget = 1.10 * math.fsum(refs["P28"][k]["ms"] for k in groups)
    starts = feasibility.diagnose(truth, groups, refs, budget=budget)
    cached = {
        n: _project(d["records"], aliases)
        for n, d in _read(archive / "students.json").items()
    }
    path = folder / "contracts.json"
    contract = contracts(texts, _read(path) if replay else None)
    if not replay:
        _save(path, contract)

    def dev(records):
        return {k: records[k] for k in groups}

    def align():
        path = folder / "alignment"
        if replay:
            retention54.verify(archive, path)
        else:
            retention54.run(
                archive,
                path,
                every=1,
                methods=tuple(retention54.RATES),
                protect_training=True,
            )
        return _project(_read(path / "predictions.json")["records"], aliases)

    def teacher(name, probe, size, context):
        path = folder / (name + ".json")
        other = [dict(id=k, input=v) for k, v in texts.items() if k not in groups]
        if not replay:
            model = paths["model" if size == "large" else "small"]
            _save(
                path,
                cli_teacher46.collect(
                    other, paths["server"], model, docs=context == "docs"
                ),
            )
        doc = _read(path)
        if doc["modelSHA256"] != cli_training49.TEACHERS[size] or doc["docs"] != (
            context == "docs"
        ):
            raise ValueError("Changed history teacher.")
        return probe | {
            k: dict(v, margin=1.0) for k, v in cli_teacher46.verify(doc, other).items()
        }

    def cascade(items):
        student = cached["plain-verified"]
        return {
            k: dict(student[k], ms=student[k]["ms"] + v["ms"])
            if v["label"] == "abstain"
            else v
            for k, v in items.items()
        }

    proposals = {
        "contracts": optimization.Proposal(
            "workflow", dev(contract), lambda: contract, selective_only=True, fixed=True
        ),
        "guarded": optimization.Proposal(
            "training", dev(cached["plain-verified"]), align, units=4
        ),
        "fallback": optimization.Proposal(
            "inference", cascade(dev(contract)), lambda: cascade(contract), fixed=True
        ),
    }
    for size in cli_training49.TEACHERS:
        for context in cli_training49.CONTEXTS:
            name = f"teacher-{size}-{context}"
            rows = cli_training49.old.requests() + cli_training49.pairs.requests()
            doc = _read(archive / f"{name}.json")
            probe = {
                k: dict(v, margin=1.0)
                for k, v in cli_teacher46.verify(doc, rows).items()
            }
            proposals[name] = optimization.Proposal(
                "model" if context == "plain" else "representation",
                probe,
                partial(teacher, name, probe, size, context),
                units=2,
                fixed=True,
            )
    methods = {
        name: optimization.Proposal(
            layer,
            dev(contract),
            partial(_research, root, folder, name, texts, contract, replay),
            selective_only=True,
        )
        for name, layer in (("tfidf", "representation"), ("ridge", "training"))
    }
    result = experiment.optimize(
        truth,
        groups,
        refs,
        proposals,
        budget=budget,
        units=7,
        methods=methods,
        cached=cached,
        baseline="P28",
    )
    search = result["search"]
    if search["winner"]:
        result["retired"] = _retired(
            root, folder, search["winner"]["policy"], paths, replay
        )
        if not result["retired"]["eligible"]:
            search.update(status="retired_regression", winner=None)
    result["history"] = len(truth) - len(groups)
    result["development"] = len(groups)
    result["starts"] = starts
    return result


def _decode(name, rows, folder, root, *, paths=None, recorded=None):
    """Meter only the active requests. Replay never loads a model."""
    if not name or not rows:
        if recorded:
            raise ValueError("Unexpected reviewer measurements.")
        return {}, {}
    if name in ("tfidf", "ridge"):
        model = research_text.load_model(
            _read(folder / f"research-{name}.json")["model"]
        )
        texts = {r["id"]: r["input"] for r in rows}
        cues = contracts(texts, recorded["cues"] if recorded is not None else None)
        calls = _text_calls(
            texts, model, cues, recorded["calls"] if recorded is not None else None
        )
        return calls, dict(cues=cues, calls=calls)
    if name in ("contracts", "fallback"):
        cues = contracts(
            {r["id"]: r["input"] for r in rows},
            recorded["cues"] if recorded is not None else None,
        )
        result = dict(cues=cues.copy())
        if name == "contracts":
            return cues, result
        active = [r for r in rows if cues[r["id"]]["label"] == "abstain"]
        others, result["student"] = _decode(
            "plain-verified",
            active,
            folder,
            root,
            paths=paths,
            recorded=recorded["student"] if recorded is not None else None,
        )
        for k, v in others.items():
            cues[k] = dict(v, ms=v["ms"] + cues[k]["ms"])
        return cues, result
    if name.startswith("teacher-"):
        _, size, context = name.split("-")
        if recorded is None:
            model = paths["model" if size == "large" else "small"]
            recorded = cli_teacher46.collect(
                rows, paths["server"], model, docs=context == "docs"
            )
        if recorded["modelSHA256"] != cli_training49.TEACHERS[size] or recorded[
            "docs"
        ] != (context == "docs"):
            raise ValueError("Changed reviewer model.")
        return {
            k: dict(v, margin=1.0)
            for k, v in cli_teacher46.verify(recorded, rows).items()
        }, recorded
    context = "plain" if name == "guarded" else name.split("-")[0]
    if recorded is None:
        import mlx.core as mx

        net = cli_student48.Student(paths["student"], docs=context == "docs")
        weights = (
            folder / "alignment/selected.safetensors"
            if name == "guarded"
            else root / "p50" / (name + ".safetensors")
        )
        adapter = None if name.endswith("-base") else mx.load(str(weights))
        if adapter is not None:
            mx.eval(adapter)
        recorded = net.record(rows, adapter=adapter)[0]
    scores = cli_training49.check_record(recorded, rows, context)
    return {k: cli_training49.top(**r) for k, r in scores.items()}, recorded


def predict(rows, policy, root, folder, *, paths=None, recorded=None):
    config = configuration(root / "p50")
    if recorded is None:
        controls = cli_check50._controls(
            rows,
            config,
            dict(
                root=root,
                **{k: paths[k] for k in ("encoder", "reranker", "server", "model")},
            ),
        )
    else:
        controls = recorded["controls"]
    refs = references(rows, config, controls)
    primary = refs[policy["primary"]]
    active = cli_check50._active(
        rows, {k: r["label"] for k, r in primary.items()}, policy
    )
    model = policy["model"]
    calls, document = _decode(
        model,
        active,
        folder,
        root,
        paths=paths,
        recorded=recorded["review"] if recorded is not None else None,
    )
    selected = feasibility.replay(policy, refs, {model: calls})
    result = dict(
        controls=controls,
        review=document,
        arms={**refs, "P55": selected},
        calls=len(calls),
    )
    if recorded is not None and recorded != result:
        raise ValueError("Changed CLI predictions or costs.")
    return result
