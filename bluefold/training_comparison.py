"""Read a local, practice-only comparison. No model, trainer, agent or network is needed."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict

from . import plan, training_trial
from .engine import Problem, answers, data, job, judge, thinking, tools
from .engine.api import call
from .engine.files import digest, lines, read_json
from .engine.project import Project

_LABELS = dict(model="Base model", revision="Model revision", method="Method", tool="Trainer", toolVersion="Trainer version",
               device="Device", dtype="Precision", template="Chat template", system="System prompt", thinking="Thinking",
               train="Training data", practice="Practice data", dependencies="Dependencies", engine="Answer engine",
               epochs="Epochs", maxSteps="Steps", batch="Batch size", learningRate="Learning rate", loraR="LoRA rank",
               loraAlpha="LoRA alpha", maxLength="Training token limit", evalEvery="Evaluation interval", seed="Seed",
               maxNewTokens="Answer token limit", answersAtOnce="Answer batch size", timeLimitMinutes="Time limit (min)")
# A different training split is a legitimate intervention. A different practice split changes the measurement.
_FIXED = {"model", "revision", "method", "tool", "toolVersion", "device", "dtype", "template", "system",
          "thinking", "practice", "dependencies", "engine"}
_INVALID = (OSError, RecursionError, ValueError, TypeError, KeyError, AttributeError, OverflowError, Problem)
_OUTCOMES = ("fixed", "regressed", "failing", "retained", "capped", "unverified")


def _rows(path, fingerprint=None):
    # A truncated final line must invalidate the snapshot, even after the last expected ID.
    with path.open("rb") as source:
        for line in source:
            if fingerprint is not None:
                fingerprint.update(line)
            if line.strip():
                yield json.loads(line)


def _plain(root, *paths):
    resolved = root.resolve()
    for path in paths:
        if not path or path.is_symlink() or path.resolve() != resolved / path.relative_to(root):
            raise ValueError("Unexpected link")


def _inputs(p, made):
    folder = p.folder(made["run"])
    name = made["set"]
    if not re.fullmatch("[a-f0-9]{12}", name):
        raise ValueError
    source = p.root / "data" / name
    _plain(p.root, folder, folder / "job.json", folder / "out", folder / "out/check.json",
           *(folder / k for k in job.GIVEN), source / "train.jsonl", source / "practice.jsonl")
    spec = job.verify(folder, made["jobSha"])
    settings = job.checked({**spec["limits"], "epochs": spec["epochs"], "seed": spec["seed"]})
    identity = dict(jobId=spec["jobId"], method=spec["method"], tool=spec["tool"]["id"],
                    toolVersion=spec["tool"]["version"], device=spec["device"], thinking=spec.get("thinking"),
                    model=spec["base"]["model"], revision=spec["base"]["revision"], settings=settings)
    if any(made.get(k) != v for k, v in identity.items()):
        raise ValueError
    # Reproduce the engine's canonical data-set digest and rendered job hashes
    # one row at a time. Only practice rows need to survive for answer matching.
    hashes = {}
    combined = hashlib.sha256()
    combined.update(b'{')
    rows = []
    ids = set()
    files = spec["files"]
    render = tools.ADAPTERS[identity["tool"]]["rows"]
    system = [{"role": "system", "content": spec["systemPrompt"]}] if spec["systemPrompt"] else []
    questions = hashlib.sha256()
    for part, target in (("practice", "validation"), ("train", "train")):
        combined.update(b'"practice": ' if part == "practice" else b', "train": ')
        content, rendered = hashlib.sha256(), hashlib.sha256()
        expected = spec["rows"][part]
        count = 0
        for count, raw in enumerate(_rows(source / f"{part}.jsonl"), 1):
            if count > min(data.LIMIT, expected):
                raise ValueError
            block = (b"[" if count == 1 else b", ") + json.dumps(raw, sort_keys=True, ensure_ascii=False).encode()
            content.update(block)
            combined.update(block)
            row = data.Row(**raw)
            rendered.update(lines(render([row], system, spec["method"])).encode())
            if part == "practice":
                if not row.id or row.id in ids or not row.right:
                    raise ValueError
                if spec["method"] == "dpo" and (row.chosen.strip() == row.rejected.strip()
                                                or row.right.strip() != row.chosen.strip()):
                    raise ValueError
                ids.add(row.id)
                rows.append(row)
                questions.update(lines(data.questions([row])).encode())
        if not count or count != expected or rendered.hexdigest() != files[f"data/{target}.jsonl"]:
            raise ValueError
        combined.update(b"]")
        content.update(b"]")
        hashes[part] = content.hexdigest()
    combined.update(b"}")
    if combined.hexdigest()[:12] != name or questions.hexdigest() != files["questions/practice.jsonl"]:
        raise ValueError
    fields = dict(**identity, **settings, **hashes,
                  dtype=job.trained_in(folder, spec)[0], system=digest(spec["systemPrompt"] or ""),
                  template=files["chat_template.jinja"], dependencies=files["requirements.lock"],
                  engine=digest([files["engine.py"], files["answer.py"]]))
    return fields, rows


def _snapshot(p, run, history, reasons):
    p.folder(run)
    events = [e for e in history if e.get("run") == run]
    made = next((e for e in events if e.get("event") == "created"), None)
    if not made:
        raise Problem(f"No run called {run}", "not_found")
    ended = next((e for e in reversed(events) if e.get("event") in ("ended", "state")), {})
    result = dict(run=run, fields={}, rows=[], ended=ended, events=events)
    if made.get("origin") != "made here" or not made.get("jobSha"):
        reasons.append(f"{run} has no verifiable Yoomi job. Choose a run created in this project.")
        return result
    try:
        result["fields"], result["rows"] = _inputs(p, made)
        for e in events:
            if e["event"] == "time limit":
                result["fields"]["timeLimitMinutes"] = e["minutes"]
    except _INVALID:
        reasons.append(f"Restore the original job and data for {run}. Some inputs are missing or changed.")
        return result
    if ended.get("event") != "ended" or ended.get("state") != "finished":
        reasons.append(f"Choose a finished run. {run} has no completed training result.")
        return result
    path = p.folder(run) / "status.json"
    try:
        _plain(p.root, path)
        status = read_json(path, {})
        if any(k in status and status[k] != ended.get(k)
               for k in ("state", "adapter", "step", "endedBy", "practiceLossBefore", "practiceLossAfter")):
            raise ValueError
    except _INVALID:
        reasons.append(f"Restore the original status for {run}. It differs from the recorded result.")
    return result


def _loss(p, side, key):
    ended = side["ended"]
    value = ended.get(key)
    if type(value) not in (float, int) or not 0 <= value < 1e100:
        return None
    path = p.folder(side["run"]) / "metrics.jsonl"
    if path.exists():
        try:
            if "checks" not in side:
                _plain(p.root, path)
                checks, last = [], 0
                for row in _rows(path):
                    last = max(last, row["step"])
                    if "evalLoss" in row or row.get("notANumber"):
                        checks.append(row)
                if not last or last != ended["step"] or judge.bad_step(checks) is not None:
                    return None
                side["checks"] = judge.practice([*checks, {"step": last}])
            if side["checks"][key] != value:
                return None
        except _INVALID:
            return None
    return value


def _records(p, side, base, evidence):
    run, fields, rows = side["run"], side["fields"], side["rows"]
    label = f"{run} {'base model' if base else 'trained model'}"
    path = answers.file_of(p, run, "practice", base)
    event = next((e for e in reversed(side["events"]) if e.get("event") == "answered" and e.get("part") == path.stem), None)
    if not event or not path.is_file():
        raise Problem(f"Collect practice answers for the {label}.")
    try:
        _plain(p.root, path)
        fingerprint = hashlib.sha256()
        found = {}
        for a in _rows(path, fingerprint):
            if a["id"] in found or len(found) >= len(rows):
                raise ValueError
            a.pop("thinking", None)
            found[a["id"]] = a
        evidence.append(fingerprint.hexdigest())
        if len(found) != len(rows) or "practiceSha" in event and event["practiceSha"] != evidence[-1]:
            raise ValueError
        aligned = [found[r.id] for r in rows]
        counts = answers.count(rows, aligned)
        if event["rows"] != counts["rows"] or event["matches"] != counts["matches"]:
            raise ValueError
        model = f"{fields['model']}@{fields['revision'][:12]}"
        if not base:
            folder = p.folder(run)
            _plain(p.root, job.adapter_file(folder))
            adapter = job.adapter_sha(folder)
            if not adapter or adapter != side["ended"]["adapter"]:
                raise ValueError
            model += "+" + adapter[:12]
        config = dict(model=model, endpoint="local", temperature=0, maxTokens=fields["maxNewTokens"],
                      limitParameter="max_tokens", promptHash=fields["system"])
        groups = defaultdict(list)
        for row, a in zip(rows, aligned, strict=True):
            meta = a["meta"]
            if type(a.get("inputTokens")) is not int or a["inputTokens"] <= 0:
                raise ValueError
            if meta["inputHash"] != digest(row.question) or any(meta[k] != v for k, v in config.items()):
                raise ValueError
            if type(a["capped"]) is not bool or a["finishReason"] != ("length" if a["capped"] else "stop"):
                raise ValueError
            group = meta.get("group")
            if fields["answersAtOnce"] > 1:
                if type(group["size"]) is not int or not 1 <= group["size"] <= fields["answersAtOnce"]:
                    raise ValueError
                groups[group["key"], group["size"]].append(a)
            elif group is not None:
                raise ValueError
        # The native answer script groups longest prompts first, breaking ties
        # in practice order. Splitting after an OOM preserves that order.
        for (key, size), members in groups.items():
            ordered = sorted(members, key=lambda a: -a["inputTokens"])
            if size != len(ordered) or key != digest([a["id"] for a in ordered])[:12]:
                raise ValueError
        return aligned
    except _INVALID:
        raise Problem(f"Check the {label} adapter and practice answers. They are incomplete, changed or missing provenance.") from None


def _outcome(row, before, after):
    if before["meta"].get("group") != after["meta"].get("group") or before.get("inputTokens") != after.get("inputTokens"):
        return "unverified"
    if before["capped"] or after["capped"]:
        return "capped"
    if answers.same(row, before):
        return "retained" if answers.same(row, after) else "regressed"
    return "fixed" if answers.same(row, after) else "failing"


def _pairs(rows, sides, requested, notes):
    cases, detail = [], None
    if sides:
        for row, old, new in zip(rows, *sides, strict=True):
            case = dict(id=row.id, outcome=_outcome(row, old, new))
            cases.append(case)
            if requested == row.id:
                text = row.question
                question = text if isinstance(text, str) else "\n\n".join(f"{m['role']}\n{m['content']}" for m in text)
                detail = dict(**case, question=question, right=row.right, before=old["response"], after=new["response"])
    total = len(rows)
    counts = Counter(case["outcome"] for case in cases)
    if not cases:
        counts["unverified"] = total
    paired = total - counts["unverified"] - counts["capped"]
    practice = dict(total=total, paired=paired, before=counts["retained"] + counts["regressed"] if paired else None,
                    after=counts["retained"] + counts["fixed"] if paired else None, **{k: counts[k] for k in _OUTCOMES})
    if cases and paired < total:
        notes.append("Counts exclude capped answers and pairs with different input lengths or answer groups.")
    if cases and paired < judge.ENOUGH:
        notes.append(f"Fewer than {judge.ENOUGH} paired answers. Treat these counts as exploratory.")
    return practice, cases, detail


def _response_counts(rows, sides, cases):
    """Compare repetition on exactly the scored pairs. No response strings leave this function."""
    reference, baseline, candidate = Counter(), Counter(), Counter()
    for row, old, new, case in zip(rows, *sides, cases, strict=True):
        if case["outcome"] in ("unverified", "capped"):
            continue
        reference[thinking.after(row.right).strip()] += 1
        baseline[old["response"].strip()] += 1
        candidate[new["response"].strip()] += 1

    def summary(counts):
        blank = counts.pop("", 0)
        return dict(distinct=len(counts), mostFrequent=max(counts.values(), default=0), blank=blank)

    return dict(reference=summary(reference), baseline=summary(baseline), candidate=summary(candidate))


def _next(practice, reasons):
    if reasons:
        return "Refresh the comparison after resolving these checks."
    if practice["unverified"]:
        return "Repeat with identical tokenization and one question at a time."
    if practice["capped"]:
        return "Raise the answer token limit equally on both sides and repeat."
    if practice["regressed"]:
        return "Inspect regressions before keeping this change."
    if practice["total"] < judge.ENOUGH:
        return f"Repeat on at least {judge.ENOUGH} practice cases."
    if practice["fixed"]:
        return "Review the fixes and verify the candidate on independent cases before adoption."
    return "Try one change and repeat on the same practice cases."


def _recommend(report, completed):
    """Interpolate only within a measured, single-variable trade-off. Loss never decides."""
    scores = report["practice"]
    if not report["comparable"] and not report.get("example"):
        detail = report["nextStep"]
        if not report["reasons"] and scores["total"] == scores["paired"] < judge.ENOUGH:
            detail = f"Collect at least {judge.ENOUGH} distinct practice pairs before drawing conclusions."
        return dict(action="incomplete", detail=detail)
    if not scores["fixed"]:
        detail = ("Check the newly broken cases before revising the recipe." if scores["regressed"] else
                  "The candidate corrected no additional answers. Inspect the remaining errors before training again.")
        return dict(action="keep", detail=detail)
    if not scores["regressed"]:
        return dict(action="verify", detail=report["nextStep"])

    result = dict(action="revise", detail="Review the regressions before trying another change.")
    if len(report["changes"]) != 1 or not completed:
        return result
    change, = report["changes"]
    key, before, after = change["key"], change["before"], change["after"]
    if key == "maxSteps" and before - after >= 2:
        value = (before + after) // 2
        detail = f"Try {value} steps between {after} and {before}."
    elif key == "learningRate" and before > 0 and after > 0:
        value = plan.tidy(math.sqrt(before * after))
        if not min(before, after) < value < max(before, after):
            return result
        detail = f"Try an initial learning rate of {value:g} between {after:g} and {before:g}."
    else:
        return result
    result.update(change={key: value}, detail=detail + " Repeat the same practice cases to check whether the fixes survive without regressions.")
    return result


def _compare(project, candidate, baseline, requested=None):
    if not isinstance(candidate, str) or baseline is not None and not isinstance(baseline, str) or baseline == candidate:
        raise Problem("Choose two different runs or compare with the base model.")
    p = Project(project)
    history = p.events()
    reasons, notes, evidence = [], [], []
    right = _snapshot(p, candidate, history, reasons)
    left = right if baseline is None else _snapshot(p, baseline, history, reasons)
    a, b = left["fields"], right["fields"]
    changes = [dict(key=k, label=label, before=a[k], after=b[k]) for k, label in _LABELS.items() if a and b and a[k] != b[k]]
    changed = {change["key"] for change in changes}
    if changed & _FIXED:
        names = ", ".join(label for k, label in _LABELS.items() if k in changed & _FIXED)
        reasons.append(f"Use matching evaluation conditions. Different fields include {names}.")
    elif len(changed) > 1:
        notes.append("Several settings changed. Repeat with one change to isolate its effect.")
    loss = None
    if not reasons:
        first = _loss(p, left, "practiceLossBefore" if baseline is None else "practiceLossAfter")
        last = _loss(p, right, "practiceLossAfter")
        if first is not None and last is not None:
            loss = dict(before=first, after=last, delta=last - first)
        else:
            notes.append("Compatible practice loss measurements are missing or inconsistent.")
    if changed & {"maxNewTokens", "answersAtOnce"}:
        reasons.append("Use the same answer token limit and batch size for both runs.")
    sides = []
    if not reasons:
        for side, base in ((left, baseline is None), (right, False)):
            try:
                sides.append(_records(p, side, base, evidence))
            except Problem as e:
                reasons.append(str(e))
    practice, cases, detail = _pairs(right["rows"], None if reasons else sides, requested, notes)
    total, paired = practice["total"], practice["paired"]
    if cases and len({row.key for row in right["rows"]}) < total:
        reasons.append("Practice questions repeat under different IDs. Use distinct questions before advancing.")
    # A draft can inherit the same test set as a previously checked run.
    # Use only split identifiers and release events. Never read test questions.
    splits, used = {}, set()
    for event in history:
        if event.get("event") in ("created", "test given"):
            splits[event["run"]] = event.get("testSet")
        elif event.get("event") == "test used":
            used.add(event["run"])
    held_out = splits.get(candidate)
    if candidate in used:
        reasons.append("The candidate already used its held-out set. Use fresh independent cases for verification.")
    elif held_out and any(splits.get(run) == held_out for run in used):
        reasons.append("Another run used this held-out set. Attach a fresh test file before advancing.")
    report = dict(candidate=candidate, baseline=baseline, changes=changes, loss=loss, practice=practice, cases=cases,
                  comparable=not reasons and paired == total and total >= judge.ENOUGH, reasons=reasons, notes=notes, nextStep=_next(practice, reasons))
    report["stamp"] = digest([str(p.root.resolve()), held_out, a, b, left["ended"], right["ended"], evidence, report])
    # The answer files are already bound into the stamp. Keep older saved reviews valid.
    if paired and requested is None:
        report["responseCounts"] = _response_counts(right["rows"], sides, cases)
    completed = all(side["ended"].get("endedBy") == "done" and
                    side["ended"].get("step") == side["fields"].get("maxSteps") for side in (left, right))
    recommendation = report["recommendation"] = _recommend(report, completed)
    if recommendation.get("change"):
        # A new draft inherits the baseline's test set. Only offer it with the
        # same unused split and local jobs. Keep this read scoped to the pair.
        remote = any(e.get("event") == "sent" and e.get("to") for side in (left, right) for e in side["events"])
        if not remote and baseline not in used and splits.get(baseline) == held_out:
            created = next(e for e in left["events"] if e.get("event") == "created")
            settings = dict(a["settings"], timeLimitMinutes=a["timeLimitMinutes"])
            row = dict(created | left["ended"], testSet=held_out, settings=settings)
            proposal = dict(change=recommendation["change"], evidence=report["stamp"])
            report["followUp"] = training_trial.offer(project, row, [proposal])
    return report, detail


@call
def training_comparison(project, candidate, baseline=None):
    """Compare the trained candidate with its base or another finished run on saved practice answers."""
    return _compare(project, candidate, baseline)[0]


@call
def training_comparison_case(project, candidate, stamp, id, baseline=None):
    """Return one requested example only while the reviewed evidence still matches."""
    report, detail = _compare(project, candidate, baseline, id)
    if report["stamp"] != stamp:
        raise Problem("The comparison changed. Refresh it before opening this case.", "not_ready")
    if detail is None:
        raise Problem("Choose a practice case from this comparison.", "not_found")
    return detail


@call
def training_comparison_example(id=None, steps=60):
    """A read-only continuation of the simulated SFT log. No project or on-disk jobs."""
    if type(steps) is not int or steps not in (60, 90):
        raise Problem("Choose a simulated schedule of 60 or 90 steps.")
    rows, before, after = [], [], []
    labels = (("the payment cleared", "settled"), ("the bank is still processing the payment", "pending"),
              ("the receipt service is unavailable", "unknown"), ("the refund was requested but not paid", "pending"))
    for i in range(40):
        key = f"RF-{i + 1:03}"
        evidence, reference = labels[i % len(labels)]
        rows.append(data.parse(dict(id=key, prompt=f"Receipt {key} shows {evidence}. Reply settled, pending or unknown.",
                                    response=reference)))
        for side, hit in ((before, i < 30), (after, i < 35 and i != 29 if steps == 60 else i < 33)):
            wrong = "settled" if reference != "settled" else "pending"
            side.append(dict(response=reference if hit else wrong, capped=False, meta={}))
    practice, cases, detail = _pairs(rows, (before, after), id, [])
    if id is not None:
        if not detail:
            raise Problem("Select an example receipt.", "not_found")
        return detail
    report = dict(example=True, candidate=f"{steps} steps", baseline="120 steps", stamp=f"example-{steps}", comparable=False,
                  responseCounts=_response_counts(rows, (before, after), cases),
                  practice=practice, cases=cases, changes=[dict(key="maxSteps", label="Steps", before=120, after=steps)],
                  loss=None, reasons=[], notes=[], nextStep=_next(practice, []))
    report["recommendation"] = _recommend(report, completed=True)
    return report
