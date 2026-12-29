"""Compare two results question by question. No training, no model.

It never says more than the questions allow, and what is missing counts against the claim.
"""

import math
import uuid
from collections import Counter

from . import Problem, results
from .evidence import ENOUGH, LUCK, needed, paired
from .files import digest, lines, now, read_json, sha, write, write_json

CANNOT_KNOW = "Loopomi did not hold these questions back. It can't tell whether they were used to train or choose this model."


def differs(a, b):
    """1, -1, or 0 for the same. Averages of repeats are not exact, so a tiny difference is none."""
    return 0 if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) else 1 if a > b else -1


def some(names):
    names = [str(n)[:80] for n in names]
    return ", ".join(names[:3]) + (" and more" if len(names) > 3 else "")


def plural(n, word="question"):
    return f"{n} {word}{'s' * (n != 1)}"


def pair(old, new):
    """([(old question, new question)], only in old, only in new, how they were recognised)"""
    if not all(q.content for q in old + new):
        for side in (old, new):
            if missing := [q for q in side if q.id is None]:
                raise Problem(f"One file has no questions and the other has no IDs, so {plural(len(missing))} cannot be paired")
        a, b = ({q.id: q for q in side} for side in (old, new))
        return [(q, b[i]) for i, q in a.items() if i in b], [q for i, q in a.items() if i not in b], [q for i, q in b.items() if i not in a], "id"
    pairs = []
    # First by the whole question, then by the text the model was shown, for a data set with another right answer in it.
    for look in ("content", "asked"):
        a, b = {}, {}
        for side, found in ((old, a), (new, b)):
            for q in side:
                if getattr(q, look):
                    found.setdefault(getattr(q, look), []).append(q)
        for k in [k for k in a if k in b]:
            left, right = a[k], b[k]
            if len(left) == len(right) == 1:
                pairs.append((left[0], right[0]))
                continue
            # The same text more than once: only the ID can tell them apart.
            i, j = ({q.id: q for q in side} for side in (left, right))
            if None in i or None in j or not (i.keys() <= j.keys() or j.keys() <= i.keys()):
                if look == "asked":
                    continue
                raise Problem(f"The question {(left[0].text or left[0].name)[:80]!r} is there more than once, and nothing tells them apart")
            pairs += [(i[n], j[n]) for n in i if n in j]
        done = {id(q) for p in pairs for q in p}
        old, new = [q for q in old if id(q) not in done], [q for q in new if id(q) not in done]
    return pairs, old, new, "question"


def same_answers(pairs):
    clean = lambda text: " ".join(str(text).split())  # noqa: E731
    bad = [a.name for a, b in pairs if a.right is not None and b.right is not None and clean(a.right) != clean(b.right)]
    if bad:
        raise Problem(
            f"The two files have different right answers for {plural(len(bad))}: {some(bad)}. They were scored against different answers, so they cannot be compared",
            "bad_input", detail="\n".join(bad),
        )


def votes(pairs, old_metric, new_metric):
    """One vote per question, or per group: [(old score, new score)], with None where a score is missing."""
    groups = {}
    for a, b in pairs:
        if a.group is not None and b.group is not None and a.group != b.group:
            raise Problem(f"The question {a.name!r} is in group {a.group} in one file and {b.group} in the other")
        name = a.group if a.group is not None else b.group
        groups.setdefault(("group", name) if name is not None else ("question", id(a)), []).append((a.score(old_metric), b.score(new_metric)))
    mean = lambda values: None if None in values else math.fsum(values) / len(values)  # noqa: E731
    return [tuple(mean(side) for side in zip(*both, strict=True)) for both in groups.values()], any(kind == "group" for kind, _ in groups)


def judge(units, sign, whole, word="question"):
    """The verdict from [(old, new)]. `sign` is -1 when a lower score is better; `whole` when every score is 0 or 1."""
    scored = [(a, b) for a, b in units if a is not None and b is not None]
    missing, n = len(units) - len(scored), len(scored)
    if not n:
        raise Problem("No question has a score in both files")
    marks = Counter(differs(b, a) * sign for a, b in scored)
    better, worse = marks[1], marks[-1]
    before, after = (math.fsum(side) / n for side in zip(*scored, strict=True))
    low, high = (0.0, 1.0) if whole else (min(min(p) for p in scored), max(max(p) for p in scored))
    if sign < 0:
        low, high = high, low

    def holds(lost, won):
        """Would the claim stand if the missing questions had gone this way? 1 better, -1 worse, 0 neither. And do the averages agree?"""
        all_ = n + lost + won
        found = paired(all_, better + won, worse + lost)
        a = (before * n + lost * high + won * low) / all_
        b = (after * n + lost * low + won * high) / all_
        side = 1 if found["p"] <= LUCK else -1 if found["reverse"] <= LUCK else 0
        lead = (better + won > worse + lost) - (better + won < worse + lost)
        return side, differs(b, a) * sign != -lead or not lead, found

    side, agree, seen = holds(0, 0)
    ahead = better >= worse
    worst_side, worst_agree, worst = holds(missing, 0) if ahead else holds(0, missing)
    chance = worst["p"] if ahead else worst["reverse"]
    count, gap = f"The new one is better on {better} and worse on {worse} of {plural(n, word)}", f"{plural(missing, word)} without a score on one side"
    luck = f"With two equally good models, luck alone does this in {chance:.1%} of cases" if chance >= 0.001 else "With two equally good models, luck alone does this in fewer than 1 of 1,000 cases"
    result, why, plan = "uncertain", "luck", None
    if n < ENOUGH:
        why, sentence = "too_few", f"Only {plural(n, word)} {'has' if n == 1 else 'have'} a score on both sides, and at least {ENOUGH} are needed"
    elif not agree:
        why, sentence = "average", f"{count}, but the average score says the opposite"
    elif side and side != worst_side:
        why, sentence = "missing", f"{count}, but {gap} could change that"
    elif side and not worst_agree:
        why, sentence = "missing", f"{count}, but {gap} could turn the average"
    elif side:
        result, why, sentence = "better" if side > 0 else "worse", None, f"{count}. {luck}"
    elif not better + worse:
        why, sentence = "same", f"No difference on any of {plural(n, word)}"
    else:
        sentence = f"{count}. That can be luck: two equally good models do this in {chance:.1%} of cases" + (f", with {gap} counted against it" if missing else "")
    if why in ("too_few", "luck"):
        plan = needed(n, better, worse)
        if plan:
            sentence += f". About {plan:,} new {word}s would settle it, if the true difference is half of what was seen here"
    exact = whole and all(x in (0, 1) for p in scored for x in p)
    gain = dict(seen=seen["net"], atLeast=worst["lower"] if ahead else holds(missing, 0)[2]["lower"], atMost=worst["upper"] if not ahead else holds(0, missing)[2]["upper"]) if exact else None
    return dict(verdict=result, why=why, sentence=sentence + ".", questions=n, before=before, after=after, better=better, worse=worse, same=marks[0], missing=missing, chance=chance, gain=gain, needed=plan)


def earlier(project, asked, both):
    """(comparisons that share most of these questions, how many of them were these same two results)"""
    asked, found, same = set(asked), 0, 0
    for e in project.events():
        if e["event"] == "compared":
            before = set((read_json(project.root / "comparisons" / e["id"] / "questions.json") or {}).get("questions", []))
            if before and len(asked & before) * 2 >= min(len(asked), len(before)):
                found += 1
                same += e["both"] == both
    return found, same


def compare(project, old, new=None, metric=None, task=None, model=None, new_metric=None, new_task=None, new_model=None, lower_is_better=None):
    first = results.read(old)
    second = results.read(new) if new is not None else first
    models = list(dict.fromkeys(str(s.model) for s in first.series))
    if new is None and len(models) < 2:
        raise Problem("Give two files. This one holds the results of one model")
    if new is None and not (model and new_model):
        raise Problem(f"This file holds more than one model. Say which is the old and which the new one: {', '.join(models)}", "choose", detail="\n".join(models))
    a, a_metric = results.choose(first, metric, task, model)
    # The new model often has another name. A file with one model needs no choice.
    if new_model is None and model is not None and any(str(s.model) == str(model) for s in second.series):
        new_model = model
    b, b_metric = results.choose(second, new_metric or metric, new_task or task, new_model)
    if a_metric != b_metric and not new_metric:
        raise Problem(f"The files hold different metrics: {a_metric} and {b_metric}. Say which to compare", "choose", detail=f"{a_metric}\n{b_metric}")
    ways = {w for w in (a.metrics[a_metric], b.metrics[b_metric]) if w is not None}
    notes = list(dict.fromkeys(first.notes + second.notes))
    if lower_is_better is None:
        if len(ways) > 1:
            raise Problem("In one file a higher score is better, in the other a lower one")
        higher = ways.pop() if ways else True
    else:
        higher = not lower_is_better
        if ways and ways != {higher}:
            notes.append(f"The file says that a {'lower' if higher else 'higher'} score is better. You said the opposite, and that was used")
    whole = results.kind(a, a_metric) == results.kind(b, b_metric) == "right_wrong"
    if not ways and lower_is_better is None and a.metrics[a_metric] is None:
        notes.append("The files do not say whether a higher score is better. Loopomi took it as better")

    pairs, only_old, only_new, by = pair(list(a.questions.values()), list(b.questions.values()))
    if not pairs:
        raise Problem(f"The two files have no question in common, compared by {'their text' if by == 'question' else 'ID'}")
    same_answers(pairs)
    units, grouped = votes(pairs, a_metric, b_metric)
    word = "group" if grouped else "question"
    found = judge(units, 1 if higher else -1, whole, word)
    if by == "id":
        notes.append("Not both files hold the questions, so they were paired by ID. Loopomi could not check that the questions are the same")
    if not all(p.right is not None and q.right is not None for p, q in pairs):
        notes.append("Not both files hold the right answers, so Loopomi could not check that both were scored against the same ones")
    if only_old or only_new:
        notes.append(f"Left out: {plural(len(only_old))} only in the old file and {len(only_new)} only in the new one")
    if found["missing"]:
        notes.append(f"{plural(found['missing'], word)} without a score on one side. {'It counts' if found['missing'] == 1 else 'They count'} against the claim")

    id = f"compare-{uuid.uuid4().hex[:10]}"
    folder = project.root / "comparisons" / id
    names = sorted(p.content if by == "question" else digest(["id", p.id]) for p, _ in pairs)
    sides = [dict(file=str(f.path), sha=sha(f.path), tool=f.tool, toolVersion=f.version, model=s.model, task=s.task, metric=m) for f, s, m in ((first, a, a_metric), (second, b, b_metric))]
    both = digest(sorted(digest([s[k] for k in ("sha", "model", "task", "metric")]) for s in sides))
    changed, missing = [], []
    for p, q in pairs:
        x, y = p.score(a_metric), q.score(b_metric)
        row = dict(id=p.id, question=p.text or q.text, right=p.right if p.right is not None else q.right, group=p.group if p.group is not None else q.group,
                   old=dict(score=x, answer=p.answers(a_metric)), new=dict(score=y, answer=q.answers(b_metric)))
        if None in (x, y):
            missing.append(row)
        elif way := differs(y, x) * (1 if higher else -1):
            changed.append(dict(change="better" if way > 0 else "worse", **row))
    with project.lock():
        before, same = earlier(project, names, both)
        if before:
            what = "Questions with these IDs" if by == "id" else "These questions"
            notes.append(f"{what} were compared {before} time{'s' * (before != 1)} before" + (", always these same two results" if same == before else ". Every extra comparison makes a lucky win more likely"))
        result = dict(
            id=id, verdict=found["verdict"], sentence=found["sentence"], why=found["why"], cannotKnow=CANNOT_KNOW, counted=word + "s",
            **{k: found[k] for k in ("questions", "before", "after", "better", "worse", "same")},
            leftOut=dict(onlyOld=len(only_old), onlyNew=len(only_new), noScore=found["missing"]), chance=found["chance"], gain=found["gain"], needed=found["needed"],
            kind="right_wrong" if whole else "score", higherIsBetter=higher, pairedBy=by, comparedBefore=before, notes=notes, old=sides[0], new=sides[1],
            changedFile=str(folder / "changed.jsonl"), noScoreFile=str(folder / "no-score.jsonl") if missing else None, createdAt=now(),
        )
        folder.mkdir(parents=True)
        write(folder / "changed.jsonl", lines(changed))
        if missing:
            write(folder / "no-score.jsonl", lines(missing))
        write_json(folder / "questions.json", dict(questions=names))
        write_json(folder / "result.json", result)
        project.add("compared", id=id, both=both, **{k: result[k] for k in ("verdict", "questions", "better", "worse", "same", "chance")})
    return result


def listing(project):
    """Every comparison ever made in this project, oldest first."""
    return [read_json(project.root / "comparisons" / e["id"] / "result.json") or {k: v for k, v in e.items() if k not in ("event", "run", "both")} for e in project.events() if e["event"] == "compared"]
