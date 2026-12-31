"""Local CPU trainer for short text labels and development-driven proposals."""

import hashlib
import re
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from heapq import nsmallest

from bluefold.engine import Problem

from .classifier_architecture import class_vectors

_DEFAULT = dict(unit="word", ngram=1, maxFeatures=512)
_SCHEMA = "yoomi-text-centroids-v1"
_MAX_FEATURES = 2048


def settings(config):
    """Validate and fill in omitted settings for a single trial."""
    if not isinstance(config, dict) or config.keys() - _DEFAULT.keys():
        raise Problem(
            "Use only unit, ngram and maxFeatures in a text model configuration."
        )
    config = _DEFAULT | config
    if (
        config["unit"] not in ("word", "char")
        or type(config["ngram"]) is not int
        or not 1 <= config["ngram"] <= 5
        or type(config["maxFeatures"]) is not int
        or not 1 <= config["maxFeatures"] <= _MAX_FEATURES
    ):
        raise Problem(
            "Choose word or char, an ngram size from 1 to 5 and 1 to 2,048 features."
        )
    return config


def _label(value):
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 128
        and value.isprintable()
        and value == value.strip()
    )


def _input(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 4096 or not text.strip():
        raise Problem("Use nonempty text inputs of up to 4,096 characters.")


def validate_cases(rows):
    for row in rows:
        if not isinstance(row, dict) or not _label(row.get("expected")):
            raise Problem(
                "Give each example a text label of 1 to 128 printable characters."
            )
        _input(row.get("input"))


def validate(training, configs):
    """Check the dataset and candidate settings without fitting a model."""
    if not isinstance(training, (tuple, list)) or not 2 <= len(training) <= 5000:
        raise Problem("Provide 2 to 5,000 training examples.")
    validate_cases(training)
    if sum(len(r["input"]) for r in training) > 512000:
        raise Problem("Use up to 512,000 training characters.")
    if not 2 <= len({r["expected"] for r in training}) <= 64:
        raise Problem("Use 2 to 64 different training labels.")
    for config in configs:
        settings(config)


def _grams(text, config):
    words = re.findall(r"\w+", text.casefold())
    n = config["ngram"]
    if config["unit"] == "word":
        return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
    line = " ".join(words)
    return {line[i : i + n] for i in range(len(line) - n + 1)}


def _key(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


class _Predictor:
    def __init__(self, model):
        self.model = model

    def __call__(self, text):
        _input(text)
        model = self.model
        scores = [0] * len(model["labels"])
        for token in _grams(text, model["config"]):
            for index, weight in model["weights"].get(_key(token), {}).items():
                scores[int(index)] += weight
        return dict(
            response=model["labels"][scores.index(max(scores))],
            features=len(model["weights"]),
        )


def train(training, config):
    """Fit class centroids on a bounded vocabulary ranked by document frequency."""
    validate(training, [config])
    config = settings(config)
    counts = Counter(row["expected"] for row in training)
    # Ties, including inputs without any known features, favor the most common label.
    labels = sorted(counts, key=lambda label: (-counts[label], label))
    frequencies = Counter(
        token for row in training for token in _grams(row["input"], config)
    )
    # A feature in every example cannot distinguish labels. Keep those
    # terms from consuming the feature allowance of a compact candidate.
    informative = (
        (-frequency, token)
        for token, frequency in frequencies.items()
        if frequency < len(training)
    )
    vocabulary = {token for _, token in nsmallest(config["maxFeatures"], informative)}
    del frequencies
    data = [
        (
            sorted(_grams(row["input"], config) & vocabulary),
            labels.index(row["expected"]),
        )
        for row in training
    ]
    vectors = class_vectors(data, labels)
    weights = {_key(t): row for t, row in vectors.items() if row}
    return _Predictor(
        dict(schema=_SCHEMA, config=config, labels=labels, weights=weights)
    )


def export_model(predictor):
    """The artifact contains class names and hashed feature weights. Keep it private."""
    if not isinstance(predictor, _Predictor):
        raise Problem("Export a fitted text model.")
    return deepcopy(predictor.model)


def load_model(model):
    """Load a JSON artifact without evaluating Python or re-reading training cases."""
    if (
        not isinstance(model, dict)
        or set(model) != {"schema", "config", "labels", "weights"}
        or model["schema"] != _SCHEMA
        or not isinstance(labels := model["labels"], list)
        or not 2 <= len(labels) <= 64
        or not all(map(_label, labels))
        or len(set(labels)) != len(labels)
        or settings(model["config"]) != model["config"]
        or not isinstance(table := model["weights"], dict)
        or len(table) > model["config"]["maxFeatures"]
    ):
        raise Problem("Provide an exported Yoomi text model.")
    indices = {str(i) for i in range(len(labels))}
    for token, weights in table.items():
        if (
            not isinstance(token, str)
            or not re.fullmatch("[0-9a-f]{32}", token)
            or not isinstance(weights, dict)
            or not weights
            or not weights.keys() <= indices
            or any(type(v) is not int or not 1 <= v <= 2**20 for v in weights.values())
        ):
            raise Problem("The text model contains an invalid feature weight.")
    return _Predictor(deepcopy(model))


def propose(feedback):
    """Adapt the representation or vocabulary limit after development feedback."""
    if feedback["remaining"] < 1:
        return None
    configs = {name: settings(c) for name, c in feedback["configs"].items()}
    current = configs[feedback["selected"] or "baseline"]
    last = feedback["history"][-1] if feedback["history"] else None
    goal, measured = feedback["goal"], feedback["current"]
    failures = len(feedback["failed"])
    limit = min(_MAX_FEATURES, goal["maximums"].get("features", _MAX_FEATURES))
    if "features" in goal["maxIncreasePct"]:
        allowance = Fraction(str(goal["maxIncreasePct"]["features"]))
        limit = min(limit, feedback["baseline"]["features"] * (1 + allowance / 100))
    reduce_size = goal["metric"] == "features" and goal["direction"] == "minimize"
    size = measured.get("features")
    if reduce_size:
        limit = min(limit, goal["target"] if goal["target"] is not None else size // 2)
    cap = int(limit)
    if cap < 1:
        return None

    options = []
    oversized = last and last["metrics"].get("features", 0) > cap
    unresolved = (
        "1 development case was unresolved"
        if failures == 1
        else f"{failures} development cases were unresolved"
    )
    if (size is not None and size > cap) or oversized:
        subject = configs[last["name"]] if oversized else current
        options.append(
            (
                subject | {"maxFeatures": cap},
                f"Limit the vocabulary to {cap} features to meet the size goal.",
            )
        )
    elif not failures and not reduce_size and goal["metric"] == "accuracy":
        return None
    elif failures and size == current["maxFeatures"] < cap:
        options.append(
            (
                current | {"maxFeatures": min(size * 2, cap)},
                f"{unresolved}. The vocabulary is full. Test more features.",
            )
        )

    cap = min(cap, current["maxFeatures"])
    if last and last["lost"]:
        lost = len(last["lost"])
        reason = (
            "The last trial lost 1 passing case."
            if lost == 1
            else f"The last trial lost {lost} passing cases."
        )
        alternate = "word" if configs[last["name"]]["unit"] == "char" else "char"
    elif reduce_size:
        reason = "The model needs a smaller vocabulary."
        alternate = current["unit"]
    else:
        reason = f"{unresolved}." if failures else "The metric still needs improvement."
        alternate = "char" if current["unit"] == "word" else "word"
    # Shorter fragments increase overlap for broad coverage gaps. A smaller
    # number of misses favors more specific matches to avoid losing passes.
    characters = (
        (2, 3, 1, 4, 5) if failures * 2 >= measured["total"] else (3, 4, 2, 5, 1)
    )
    for unit in (alternate, "word" if alternate == "char" else "char"):
        for n in characters if unit == "char" else (1, 2):
            why = (
                "Match word fragments across spelling variants."
                if unit == "char"
                else "Match whole words or phrases."
            )
            options.append(
                (dict(unit=unit, ngram=n, maxFeatures=cap), f"{reason} {why}")
            )

    for config, reason in options:
        name = "{unit}-{ngram}-{maxFeatures}".format(**config)
        if name not in configs and config not in configs.values():
            return dict(name=name, config=config, reason=reason)
    return None


def example():
    """A billing and shipping classifier facing unseen word forms."""

    def rows(prefix, *pairs):
        return [
            dict(id=f"{prefix}{i}", input=text, expected=label)
            for i, (text, label) in enumerate(pairs, 1)
        ]

    return dict(
        example=True,
        protocol="support-routing-v1",
        context={"task": "routing", "language": "en"},
        metrics={"features": "max"},
        baseline=dict(_DEFAULT),
        candidates=[dict(name="word-2-512", config=_DEFAULT | {"ngram": 2})],
        training=rows(
            "t",
            ("check invoice total", "billing"),
            ("find card payment", "billing"),
            ("locate delivery address", "shipping"),
            ("check parcel status", "shipping"),
        ),
        development=rows(
            "d",
            ("list my invoices", "billing"),
            ("recent card payment", "billing"),
            ("get parcel status", "shipping"),
            ("track three deliveries", "shipping"),
        ),
        validation=rows(
            "v", ("show payments", "billing"), ("missing parcels", "shipping")
        ),
    )
