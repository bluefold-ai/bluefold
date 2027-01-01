"""Fit a frozen-encoder token tagger and a contrastive CLI intent classifier."""

from collections import Counter
from time import perf_counter

from yoomi import benchmark
from yoomi import structured_intent as frames

from . import cli_acceptance44, cli_contrasts45, cli_fit44, cli_signals43
from . import cli_guard43 as study
from .assistant import training_cases
from .cli_semantic import Encoder, _time
from .cli_signals43 import _digest

LABELS = study.CONTRACT.labels


def panels(folder):
    data = cli_fit44.cases(folder)
    old = cli_acceptance44._cases()
    data["retired"] = [
        dict(r, expected=old[r["id"]].action.split()[0])
        for r in cli_acceptance44.requests()
    ]
    return data


def split(extra=()):
    """Reserve one entire template family per axis, keeping both sides together."""
    pairs = frames.contrasts(cli_contrasts45.templates(), LABELS)
    last = {a: max(p["family"] for p in pairs if p["axis"] == a) for a in frames.ROLES}
    if extra:
        pairs.extend(
            dict(p, family=-i - 1)
            for i, p in enumerate(frames.contrasts(extra, LABELS))
        )
    data = {"practice": [], "probe": []}
    for i, p in enumerate(pairs):
        probe = p["family"] == last[p["axis"]]
        for j, r in enumerate(p["rows"]):
            data["probe" if probe else "practice"].append(
                dict(
                    r,
                    id=f"pair-{i}-{j}",
                    pair=f"pair-{i}",
                    family=p["family"],
                    axis=p["axis"],
                )
            )
    for rows in data.values():
        if set(r["axis"] for r in rows) != set(frames.ROLES):
            raise ValueError("Cover all four roles in both partitions.")
    return data


def clean(rows):
    return [dict(id=r["id"], input=r["input"]) for r in rows]


def validate(data, parts, examples, blind=None):
    extra = [
        dict(id=f"synthetic-{i}", input=r["input"]) for i, r in enumerate(examples)
    ]
    known = (
        study.requests(data)
        + training_cases(include_validation=False)["training"]
        + extra
    )
    splits = dict(
        known=known,
        practice=clean(parts["practice"] + contextualize(parts["practice"])),
        probe=clean(parts["probe"]),
    )
    if blind is not None:
        splits["new"] = blind
    if benchmark.separation(splits)["nearPairs"]:
        raise ValueError("A request overlaps the training or development split.")


class Features:
    def __init__(self, path):
        self.enc = Encoder(path)
        self.params = self.enc.initial()

    def __call__(self, texts):
        import numpy as np

        hidden, mask = self.enc.prepare(texts)
        sentences = np.array(self.enc.encode(self.params, hidden, mask))
        states = np.array(hidden)
        rows = []
        for text, seq, tokens, cls in zip(
            texts,
            self.enc.tokenizer.encode_batch(texts),
            states,
            sentences,
            strict=True,
        ):
            valid = [i for i, (a, b) in enumerate(seq.offsets) if b > a]
            if not valid or text[seq.offsets[valid[-1]][1] :].strip():
                raise ValueError("Refuse empty or truncated token sequences.")
            rows.append(
                dict(
                    sentence=cls,
                    tokens=tokens[valid],
                    offsets=[seq.offsets[i] for i in valid],
                )
            )
        return rows


# Unrelated clauses train the tagger to discard completed, deferred and
# explicitly excluded operations. Each member of a pair gets the same clause.
_BACKGROUND = (
    "We already exported a copy for TensorBoard. ",
    "Skip yesterday's unrelated chart. ",
    "I'll check the saved comparisons later. ",
    "The reports have already been graded. ",
    "I know how to start another run. ",
    "We'll deal with the training logs tomorrow. ",
    "I inspected the original scores earlier. ",
    "The other download can wait. ",
    "Don't change the other project's training set. ",
    "I already checked the job's progress. ",
    "I've finished looking at our previous experiments. ",
    "Forget the other benchmark for now. ",
)


def contextualize(practice):
    rows = []
    for i, row in enumerate(practice):
        prefix = _BACKGROUND[(i // 2) % len(_BACKGROUND)]
        start = len(prefix)
        rows.append(
            dict(
                row,
                id="background-" + row["id"],
                input=prefix + row["input"],
                spans={k: [a + start, b + start] for k, (a, b) in row["spans"].items()},
            )
        )
    return rows


def _train(featurize, practice, legacy):
    data = training_cases(include_validation=False)["training"] + legacy
    offset = len(data)
    data = data + practice + contextualize(practice)
    rows = []
    for i in range(0, len(data), 32):
        chunk = data[i : i + 32]
        features = featurize([r["input"] for r in chunk])
        for r, x in zip(chunk, features, strict=True):
            if "spans" in r:
                x["tags"] = frames.tags(x["offsets"], r["spans"])
            rows.append(dict(x, expected=r["expected"]))
    return frames.fit(LABELS, rows, [(i, i + 1) for i in range(offset, len(rows), 2)])


def fit(path, parts, data):
    fn = Features(path)
    start = perf_counter()
    model = _train(fn, parts["practice"], data["legacy"])
    return dict(model=model, seconds=perf_counter() - start)


def predict(path, model, rows):
    """Both readouts are charged to the structured model, including abstentions."""
    records = {}
    if rows:
        cli_signals43._inputs(rows)
        score = frames.predictor(model, LABELS)
        fn = Features(path)

        def examine(text):
            (x,) = fn([text])
            return dict(score(x), offsets=[list(t) for t in x["offsets"]])

        examine("Choose a single operation.")
        for r in rows:
            pred, ms = _time(examine, r["input"])
            records[r["id"]] = dict(pred, ms=ms)
    return dict(records=records, requests=_digest(rows), model=_digest(model))


def checked(model, rows, doc):
    records = doc["records"]
    if (
        doc["requests"] != _digest(rows)
        or doc["model"] != _digest(model)
        or records.keys() != {r["id"] for r in rows}
    ):
        raise ValueError("Changed role model, request list or scores.")
    for r in rows:
        v = records[r["id"]]
        if (
            not cli_signals43._time(v["ms"])
            or not v["ms"]
            or not v["tags"]
            or len(v["tags"]) != len(v["offsets"])
            or not set(v["tags"]) <= set(frames.ROLES) | {"other"}
            or any(
                type(i) is not int
                or type(j) is not int
                or not 0 <= i < j <= len(r["input"])
                for i, j in v["offsets"]
            )
        ):
            raise ValueError("Missing role evidence or cost.")
        for k in ("structured", "flat"):
            s = v[k]
            if (
                s["label"] not in LABELS
                or s["runnerUp"] not in LABELS
                or s["label"] == s["runnerUp"]
                or not cli_signals43._time(s["margin"])
            ):
                raise ValueError("Invalid classifier output.")
    return records


def diagnostics(probe, records):
    """Measure tag recovery and exact pair completion on unseen templates."""
    totals = Counter()
    correct = Counter()
    result = {}
    for r in probe:
        pred = records[r["id"]]
        tags = frames.tags(pred["offsets"], r["spans"])
        for truth, guess in zip(tags, pred["tags"], strict=True):
            totals[truth] += 1
            correct[truth] += int(truth == guess)
    for arm in ("flat", "structured"):
        result[arm] = {}
        for axis in frames.ROLES:
            rows = [r for r in probe if r["axis"] == axis]
            passed = [records[r["id"]][arm]["label"] == r["expected"] for r in rows]
            result[arm][axis] = dict(
                pairs=len(rows) // 2,
                correct=sum(passed),
                complete=sum(
                    a and b for a, b in zip(passed[::2], passed[1::2], strict=True)
                ),
            )
    result["roles"] = {k: dict(total=v, correct=correct[k]) for k, v in totals.items()}
    return result
