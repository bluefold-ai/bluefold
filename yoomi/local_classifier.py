"""Portable local classifiers for label-only runs. No project code is loaded."""

import re
from collections import Counter, defaultdict
from functools import partial
from math import ceil
from statistics import fmean
from time import perf_counter_ns

from bluefold import home_stream, traces
from bluefold.auto_improve import diagnose, guard, key
from bluefold.engine import Problem

from . import classifier_architecture as arch
from . import classifier_diagnosis, contrast_pairs
from . import classifier_memory as memory
from . import research_program as programs
from .generalization import contrasts, cross_validate
from .research_planner import plan


def _expert_strategies(gaps, intent, routing, scope):
    if scope:
        return {
            arch.TEXT: arch.DESKTOP[arch.TEXT],
            "Scope experts": (*arch.DESKTOP[arch.TEXT], "scope"),
            "Cautious scope experts": (*arch.DESKTOP[arch.TEXT], "scope_strict"),
        }
    if routing:
        return {
            arch.TEXT: arch.DESKTOP[arch.TEXT],
            "Routed experts": (*arch.DESKTOP[arch.TEXT], "route"),
            "Cautious routed experts": (*arch.DESKTOP[arch.TEXT], "route_strict"),
        }
    if intent:
        return {
            arch.TEXT: arch.DESKTOP[arch.TEXT],
            "Intent experts": (*arch.DESKTOP[arch.TEXT], "intent"),
            "Cautious experts": (*arch.DESKTOP[arch.TEXT], "intent_strict"),
        }
    prefix = "gap" if gaps else "expert"
    return {
        arch.TEXT: arch.DESKTOP[arch.TEXT],
        "Word experts": (*arch.DESKTOP[arch.TEXT], f"{prefix}_words"),
        "Fragment experts": (*arch.DESKTOP[arch.TEXT], f"{prefix}_fragments"),
    }


def _features(q, kind):
    words = re.findall(r"\w+", q.casefold())
    keys = {"w:" + w for w in words}
    if kind in ("phrases", "mixed"):
        keys.update("p:" + a + " " + b for a, b in zip(words, words[1:], strict=False))
    if kind in ("characters", "mixed"):
        s = " " + " ".join(words) + " "
        keys.update("c:" + s[i : i + 3] for i in range(len(s) - 2))
    return sorted(keys)


def _vote(weights, keys, default):
    scores = {}
    for token in keys:
        for label, value in weights.get(token, {}).items():
            scores[label] = scores.get(label, 0) + value
    return max(scores, key=lambda y: (scores[y], y), default=default)


def predict(model, prompt):
    """Return a label from the model in an exported Auto improve report."""
    if model.get("schema") == "research-1":
        return programs.compile_model(model)(prompt)
    return _vote(model["weights"], _features(prompt, model["kind"]), model["default"])


def _train(pairs, kind, augment):
    extra = contrasts(pairs) if augment else []
    data = [(_features(q, kind), y) for q, y in (*pairs, *extra)]
    default = Counter(y for _, y in data).most_common(1)[0][0]
    weights = defaultdict(Counter)
    for epoch in range(12):
        mistakes = 0
        for keys, y in reversed(data) if epoch % 2 else data:
            guess = _vote(weights, keys, default)
            if guess != y:
                mistakes += 1
                for token in keys:
                    weights[token][guess] -= 1
                    weights[token][y] += 1
        if not mistakes:
            break
    return dict(
        schema=1, kind=kind, default=default, extra=len(extra), weights=dict(weights)
    )


def _measure(model, rows):
    classify = _classifier(model)
    times = []
    fixed, regressed, failed = [], [], []
    for i in range(4):
        for name, r in rows.items():
            start = perf_counter_ns()
            answer = classify(r["prompt"])
            if i:
                times.append((perf_counter_ns() - start) / 1e6)
                continue
            ok = answer == r["expected"]
            if not ok:
                failed.append(name)
            if ok != (r["actual"] == r["expected"]):
                (fixed if ok else regressed).append(name)
    correct = len(rows) - len(failed)
    return dict(
        before=correct - len(fixed) + len(regressed),
        correct=correct,
        total=len(rows),
        fixed=fixed,
        regressed=regressed,
        failed=failed,
        meanMs=round(fmean(times), 6),
        p95Ms=round(sorted(times)[ceil(0.95 * len(times)) - 1], 6),
    )


def _read(project, baseline, validation):
    with traces.store(project) as db:
        dev = traces.regression(db, baseline)
        fresh = traces.regression(db, validation)
        if guard(db, dev) & guard(db, fresh) or dev.keys() & fresh.keys():
            raise Problem("Keep validation IDs and inputs separate from development.")
        return dev, fresh


def _classifier(model):
    if model.get("schema") == "research-1":
        return programs.compile_model(model)
    return lambda q: predict(model, q)


def _research(previous, max_ms):
    if not isinstance(previous, dict) or previous.get("decision") not in (
        "blocked",
        "keep_baseline",
    ):
        raise Problem("Use a previous blocked classifier report.")
    home_stream.progress("Finding research methods for the earlier result")
    proposal = plan(
        [previous],
        programs.SOURCES,
        library=True,
        max_ms=max_ms,
        max_methods=4,
    )
    methods = [
        dict(
            id=p["method"],
            title=p["evidence"][0]["title"],
            url=p["evidence"][0]["url"],
            hypothesis=p["hypothesis"],
        )
        for p in proposal["proposals"]
    ]
    return programs.synthesize(proposal, 15), dict(
        question=proposal["question"],
        methods=methods,
        stop=proposal["reason"] if not methods else "",
        plan=proposal,
        exploratory=True,
    )


def _reviewer(model, events, reasons):
    if reasons is None:
        return programs.track_reviews(model, events)

    def count(record):
        # Only the decision is counted. The current clause stays in memory.
        reasons[record["reason"]] += 1

    return programs.track_reviews(model, events, audit=count)


def _changes(review, reasons):
    if reasons is None:
        return {}
    decisions = {
        kind: reasons[kind]
        for kind in (
            "override",
            "agree",
            "unclear_request",
            "weak_vote",
            "insufficient_cues",
        )
    }
    changed = len(review["changed"])
    if (
        sum(decisions.values()) != len(review["routed"])
        or changed != decisions["override"]
    ):
        raise Problem("Intent review counts disagree with predictions.")
    unchanged = len(review["routed"]) - changed
    return dict(
        changed=changed,
        unchanged=unchanged,
        abstained=unchanged - decisions["agree"],
        reviewReasons=decisions,
    )


def _gap_summary(pair, routing, scope):
    # Never export generated prompts, source records or individual replay events.
    entry = dict(
        labels=pair["labels"],
        mistakes=pair["mistakes"],
        support=pair["support"],
        directions=pair["directions"],
        generated=len(pair["examples"]),
    )
    if routing:
        entry.update(
            gapPct=pair["gapPct"],
            remembered=pair["remembered"],
            evidence={k: pair["evidence"][k] for k in ("fixes", "losses", "reviews")},
        )
    if scope:
        entry["scopePairs"] = len(pair["scopeExamples"]) // 2
    return entry


def _expert_summary(
    names, correct, routes, rows, pairs, chosen, gaps, decisions, routing, scope
):
    comparisons = []
    for name in names:
        events = routes.get(name, {})
        review = arch.review_summary(events, rows)
        comparisons.append(
            dict(
                name=name,
                correct=correct[name],
                routed=len(events) if name in routes else None,
                fixed=len(review["fixed"]),
                lost=len(review["regressed"]),
                experts=len(pairs) if name in routes else 0,
                **_changes(review, decisions.get(name)),
            )
        )
    summary = dict(
        control=arch.TEXT,
        comparisons=comparisons,
        pairs=pairs,
        selected=chosen if chosen in routes else None,
    )
    if gaps:
        summary["pairs"] = [_gap_summary(p, routing, scope) for p in pairs]
        summary["generated"] = sum(p["generated"] for p in summary["pairs"])
        if decisions:
            summary["matchedPairs"] = summary["generated"] // 2
        if routing:
            summary["rememberedPairs"] = sum(p["remembered"] for p in pairs)
        if scope:
            summary["scopePairs"] = sum(p["scopePairs"] for p in summary["pairs"])
    return summary


def _expert_validation(model, fresh, check, intent):
    """Collect review counts outside the timed passes."""
    events = {}
    votes = Counter() if intent else None
    predict = _reviewer(model, events, votes)
    failed = {n for n, r in fresh.items() if predict(r["prompt"]) != r["expected"]}
    if failed != set(check["failed"]):
        raise Problem("Expert predictions changed when checking review counts.")
    rows = [
        dict(id=n, prompt=r["prompt"], expected=r["expected"]) for n, r in fresh.items()
    ]
    review = arch.review_summary(events, rows)
    return dict(
        routed=len(events), fixed=len(review["fixed"]), **_changes(review, votes)
    )


def train(
    project,
    baseline,
    validation,
    goal,
    trials,
    max_ms,
    stamp,
    *,
    research=False,
    previous=None,
    share_memory=False,
    paired=False,
    architectures=False,
    experts=False,
    gaps=False,
    intent=False,
    routing=False,
    scope=False,
):
    if (
        type(research) is not bool
        or type(goal) not in (int, float)
        or not 0 < goal <= 100
        or type(max_ms) not in (int, float)
        or not 0 < max_ms <= 60000
        or type(trials) is not int
        or not 1 <= trials <= 8
    ):
        raise Problem(
            "Choose 1–8 strategies, a positive accuracy up to 100% and a latency limit up to 60,000 ms."
        )
    if type(scope) is not bool or (scope and routing is not True):
        raise Problem("Enable routing limits for experts to distinguish what to keep.")
    if type(routing) is not bool or (routing and intent is not True):
        raise Problem("Enable current-request experts to learn routing limits.")
    if type(intent) is not bool or (intent and gaps is not True):
        raise Problem(
            "Enable gap training with pair experts to focus on the current request."
        )
    if type(gaps) is not bool or (gaps and experts is not True):
        raise Problem("Enable pair experts to fill expert gaps.")
    methods = (
        _expert_strategies(gaps, intent, routing, scope)
        if experts is True
        else arch.DESKTOP
    )
    if type(experts) is not bool or (
        experts
        and (
            paired or architectures or research or share_memory or trials < len(methods)
        )
    ):
        raise Problem(
            "Train pair experts separately with a budget of at least three strategies."
        )
    if type(architectures) is not bool or (
        architectures and (paired or research or trials < len(arch.DESKTOP))
    ):
        raise Problem(
            "Compare architectures separately with a budget of at least three strategies."
        )
    if type(paired) is not bool or (paired and (research or trials % 2)):
        raise Problem("Choose 2, 4, 6 or 8 strategies for paired training.")
    home_stream.progress("Checking labels and separating validation cases")
    dev, fresh = _read(project, baseline, validation)
    stamps = [traces.suite_stamp(t) for t in (dev, fresh)]
    if stamp is not None and stamp != stamps[0]:
        raise Problem("Baseline changed. Reopen failure analysis.")
    if len(dev) < 4 or len({r["expected"] for r in dev.values()}) < 2:
        raise Problem(
            "Training needs at least four distinct inputs and two labels. Try rule replay for smaller sets."
        )
    if sum(len(r["prompt"]) for r in dev.values()) > 250000:
        raise Problem("Use up to 250,000 development characters for local training.")
    rows = [
        dict(
            id=n,
            prompt=dev[n]["prompt"],
            expected=dev[n]["expected"],
            response=dev[n]["actual"],
        )
        for n in sorted(dev)
    ]
    if routing:
        # Group chronology uses insertion order. Preserve the existing primary fit order.
        arrivals = {name: i for i, name in enumerate(dev)}
        for row in rows:
            row["sourceOrder"] = arrivals[row["id"]]
    pairs = tuple((r["prompt"], r["expected"]) for r in rows)
    groups = {n: n.rsplit("-", 1)[0] for n in dev}
    grouped = len(set(groups.values())) >= 4 and len(set(groups.values())) < len(dev)
    group = groups.get if grouped else str
    specs = {
        kind + (" + contrasts" if aug else ""): (kind, aug)
        for aug in (False, True)
        for kind in ("words", "characters", "phrases", "mixed")
    }
    details = {}
    controls = {}
    routes = {}
    if architectures or experts:
        controls = {name: arch.TEXT for name in methods if name != arch.TEXT}
        routes = {name: {} for name in controls if experts or name == arch.CASCADE}
    decisions = {name: Counter() for name in routes} if intent else {}
    if experts:
        home_stream.progress("Finding label pairs from training folds")
        by_prompt = {r["prompt"]: r for r in rows}
        plans = {}
        discover = programs.discover_gaps if gaps else programs.discover_experts
        if intent:
            discover = programs.discover_intents
            home_stream.progress("Matching requests that share the same background")
        if routing:
            discover = partial(
                programs.discover_scopes if scope else programs.discover_routes,
                project=project,
            )
            home_stream.progress("Learning routing limits from earlier training groups")
        if scope:
            home_stream.progress("Pairing requests that swap what to change and keep")
        if gaps:
            reserved = {key(q) for q in by_prompt} | {
                key(r["prompt"]) for r in fresh.values()
            }

        def expert_plan(data):
            split = tuple(data)
            if split not in plans:
                training = [by_prompt[q] for q, _ in split]
                plan = discover(training, group, arch.DESKTOP[arch.TEXT])
                if gaps and any(
                    key(item["prompt"]) in reserved
                    for p in plan
                    for item in (*p["examples"], *p.get("scopeExamples", ()))
                ):
                    raise Problem("Generated expert examples overlap recorded inputs.")
                if intent:
                    # Both clauses also become standalone training inputs.
                    held = reserved.difference(key(q) for q, _ in split)
                    if any(
                        key(item[field]) in held
                        for p in plan
                        for item in p["examples"]
                        for field in ("request", "background")
                    ):
                        raise Problem(
                            "Generated intent clauses overlap held-out inputs."
                        )
                    if scope and any(
                        key(item[field]) in held
                        for p in plan
                        for item in p["scopeExamples"]
                        for field in ("target", "protected")
                    ):
                        raise Problem(
                            "Generated scope clauses overlap held-out inputs."
                        )
                plans[split] = plan
            return plans[split]

    if paired:
        home_stream.progress("Finding confused labels and checking contrast pairs")
        by_prompt = {r["prompt"]: r for r in rows}
        batches = {}

        def batch_for(data):
            if data not in batches:
                batch = contrast_pairs.generate([by_prompt[q] for q, _ in data])
                held = by_prompt.keys() - {q for q, _ in data}
                contrast_pairs.check_separation(batch, held)
                contrast_pairs.check_separation(
                    batch, (t["prompt"] for t in fresh.values())
                )
                batches[data] = batch
            return batches[data]

        batch = batch_for(pairs)
        kinds = list(specs)[: trials // 2]
        controls = {k + " + pairs": k for k in kinds} if batch["accepted"] else {}
        specs.update({n: specs[k] for n, k in controls.items()})
    if research:
        specs, evidence = _research(previous, max_ms)
        ctx = memory.context(
            rows,
            "desktop-group-v1" if grouped else "desktop-case-v1",
            goal,
            max_ms,
            validation=stamps[1],
        )
        schedule = memory.recall(project, ctx, specs, trials, shared=share_memory)
        details["memory"] = schedule
        specs = {name: specs[name] for name in schedule["recommended"]}
        if not specs and not evidence["stop"]:
            evidence["stop"] = schedule["reason"]
        details["research"] = evidence
        if not specs:
            return dict(
                kind="local-classifier",
                baseline=baseline,
                independent=validation,
                goal=goal,
                maxMs=max_ms,
                decision="keep_baseline",
                chosen=None,
                model=None,
                history=[],
                development=None,
                validation=None,
                cv=dict(rounds=[], sizes=[]),
                reasons=[],
                grouped=grouped,
                **details,
            )
    if architectures or experts:
        names = list(methods)
    else:
        names = [*kinds, *controls] if paired else list(specs)[:trials]

    def fit(data, name):
        if (architectures or experts) and name in methods:
            if experts and name in controls:
                return programs.fit(data, methods[name], expert_plan=expert_plan(data))
            return programs.fit(data, methods[name])
        if research:
            return programs.fit(data, specs[name])
        if name in controls:
            extra = contrast_pairs.examples(batch_for(data))
            model = _train((*data, *extra), *specs[name])
            model["extra"] = len(extra)
            return model
        return _train(data, *specs[name])

    def trainer(name):
        def build(data):
            model = fit(data, name)
            if name in routes:
                return _reviewer(model, routes[name], decisions.get(name))
            return _classifier(model)

        return build

    def progress(i, name):
        home_stream.progress(f"Cross-validation {i} of {len(names)} · {name}")

    cv = cross_validate(
        rows,
        group,
        {name: trainer(name) for name in names},
        progress=progress,
    )
    home_stream.progress("Comparing accuracy, regressions and local latency")
    correct = {r["name"]: r["correct"] for r in cv["rounds"]}
    history = []
    chosen = None
    matched = None
    model = None
    development = None
    for name in cv["ranking"]:
        candidate = fit(pairs, name)
        # A qualifying challenger ranks strictly above its matching control.
        if controls.get(chosen) == name:
            matched = candidate
        score = _measure(candidate, dev)
        history.append(
            dict(
                name=name,
                correct=score["correct"],
                lost=len(score["regressed"]),
                fixed=len(score["fixed"]),
                p95Ms=score["p95Ms"],
                meanMs=score["meanMs"],
                extra=candidate["extra"],
            )
        )
        if (
            chosen is None
            and (name not in controls or correct[name] > correct[controls[name]])
            and (name not in routes or bool(routes[name]))
            and (not experts or name not in controls or bool(candidate["experts"]))
            and (not intent or name not in controls or candidate["extra"] > 0)
            and (not scope or name not in controls or candidate["scopeExtra"] > 0)
            and not score["regressed"]
            and score["fixed"]
            and max(score["meanMs"], score["p95Ms"]) <= max_ms
        ):
            chosen, model, development = name, candidate, score
    if experts:
        details["expertStudy"] = _expert_summary(
            names,
            correct,
            routes,
            rows,
            expert_plan(pairs),
            chosen,
            gaps,
            decisions,
            routing,
            scope,
        )
    if architectures:
        details["architectureStudy"] = dict(
            control=arch.TEXT,
            comparisons=[
                dict(
                    name=name,
                    correct=correct[name],
                    routed=len(routes[name]) if name in routes else None,
                )
                for name in names
            ],
            review=arch.review_summary(routes[arch.CASCADE], rows),
        )
    if paired:
        control = controls.get(chosen, chosen)
        details["pairStudy"] = dict(
            **batch,
            selectedPairs=batch["accepted"] if chosen in controls else 0,
            control=control,
            controlCorrect=correct.get(control),
            comparisons=[
                dict(name=k, plain=correct[k], paired=correct[n])
                for n, k in controls.items()
            ],
        )
    check = None
    reasons = []
    if model is None:
        reasons.append(
            "No strategy met all development, comparison and latency checks."
            if paired or architectures or experts
            else "No strategy improved development accuracy without regressions inside the time limit."
        )
    else:
        home_stream.progress("Testing the selected model on independent inputs")
        check = _measure(model, fresh)
        if chosen in controls:
            plain = _measure(matched, fresh)
            lost = sorted(set(check["failed"]) - set(plain["failed"]))
            scores = dict(plain=plain["correct"], total=check["total"], regressed=lost)
            scores["paired" if paired else "candidate"] = check["correct"]
            if experts:
                study, subject = details["expertStudy"], "Pair experts"
                scores.update(_expert_validation(model, fresh, check, intent))
            elif architectures:
                study, subject = details["architectureStudy"], "The new architecture"
            else:
                study, subject = details["pairStudy"], "Generated pairs"
            if chosen == arch.CASCADE:
                # Separate this audit from the measured inference path.
                misses = [
                    dict(id=n, prompt=r["prompt"], expected=r["expected"])
                    for n, r in fresh.items()
                ]
                scores["review"] = programs.review_capacity(model, misses)
            study["validation"] = scores
            if check["correct"] <= plain["correct"]:
                reasons.append(
                    f"{subject} did not beat the matching refit on validation."
                )
            if lost:
                reasons.append(
                    f"{subject} lost validation passes from the matching refit."
                )
        if check["regressed"]:
            reasons.append("Previously correct validation answers were lost.")
        if check["correct"] <= check["before"]:
            reasons.append("Validation accuracy did not improve.")
        if any(s["correct"] * 100 < goal * s["total"] for s in (development, check)):
            reasons.append("Accuracy target missed.")
        if max(check["meanMs"], check["p95Ms"]) > max_ms:
            reasons.append("Validation latency exceeded the limit.")
    if not research and (model is None or reasons):
        home_stream.progress(
            "Comparing data coverage and features on development folds"
        )
        details["bottleneck"] = classifier_diagnosis.diagnose(
            rows,
            group,
            trainer("words"),
            trainer("mixed"),
        )
    if research and model is not None:
        evidence["source"] = programs.emit(specs[chosen])
    if research:
        schedule["saved"] = memory.remember(
            project,
            ctx,
            specs,
            cv,
            history,
            chosen,
            check,
            shared=share_memory,
            expected={baseline: stamps[0], validation: stamps[1]},
        )
    elif [
        traces.suite_stamp(t) for t in _read(project, baseline, validation)
    ] != stamps:
        raise Problem("Inputs changed while training. Run again.")
    return dict(
        **details,
        kind="local-classifier",
        baseline=baseline,
        independent=validation,
        goal=goal,
        maxMs=max_ms,
        diagnosis=diagnose(dev),
        grouped=grouped,
        cv=cv,
        history=history,
        chosen=chosen,
        model=model,
        development=development,
        validation=check,
        reasons=reasons,
        decision="keep_baseline" if not model else "blocked" if reasons else "review",
    )
