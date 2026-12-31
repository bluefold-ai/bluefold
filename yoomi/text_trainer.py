"""Local CPU trainer for short text labels and development-driven proposals."""

import hashlib
import math
import re
import struct
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from heapq import nsmallest

from bluefold.engine import Problem

from .classifier_architecture import class_vectors

_DEFAULT = dict(unit="word", ngram=1, maxFeatures=512)
_SCHEMA = "yoomi-text-centroids-v1"
_REVIEW = "yoomi-text-review-v1"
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


def trial_settings(config):
    """Generated reviews have exactly two ordinary, reproducible parents."""
    if not isinstance(config, dict) or "review" not in config:
        return settings(config)
    if (
        set(config) != {"review", "baseline", "challenger"}
        or config["review"] != "tf-idf"
    ):
        raise Problem("Choose two text models for a TF-IDF review.")
    baseline = settings(config["baseline"])
    challenger = settings(config["challenger"])
    if baseline == challenger:
        raise Problem("Review two different text models.")
    return dict(review="tf-idf", baseline=baseline, challenger=challenger)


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


def _scores(weights, n):
    # At most 2,048 distinct features contribute at most 2**20 each.
    # Sum the nonnegative class scores in parallel without carrying between them.
    codec = struct.Struct(f"<{n}I")
    packed = {
        key: sum(v << (32 * int(k)) for k, v in row.items())
        for key, row in weights.items()
    }

    def classify(keys):
        total = sum(packed.get(key, 0) for key in keys)
        scores = codec.unpack(total.to_bytes(codec.size, "little"))
        return scores.index(max(scores))

    return classify


class _Predictor:
    def __init__(self, model):
        self.model = model
        self.classify = _scores(model["weights"], len(model["labels"]))

    def __call__(self, text):
        _input(text)
        model = self.model
        winner = self.classify(_key(t) for t in _grams(text, model["config"]))
        return dict(
            response=model["labels"][winner],
            features=len(model["weights"]),
        )


class _Reviewed:
    """Only allow a changed prediction with corroborating training evidence."""

    def __init__(self, model):
        self.model = model
        base, new = model["baseline"], model["challenger"]
        self.labels = base["labels"]
        self.before = _scores(base["weights"], len(self.labels))
        self.after = _scores(new["weights"], len(self.labels))
        self.shared = all(
            base["config"][k] == new["config"][k] for k in ("unit", "ngram")
        )
        self.features = (
            len(base["weights"]) + len(new["weights"]) + len(model["evidence"])
        )

    def __call__(self, text):
        _input(text)
        keys = [_key(t) for t in _grams(text, self.model["challenger"]["config"])]
        original = self.before(
            keys
            if self.shared
            else map(_key, _grams(text, self.model["baseline"]["config"]))
        )
        candidate = self.after(keys)
        if original != candidate:
            a, b = str(original), str(candidate)
            evidence = self.model["evidence"]
            margin = sum(
                row.get(b, 0) - row.get(a, 0)
                for key in keys
                if (row := evidence.get(key))
            )
            if margin > 0:
                original = candidate
        return dict(response=self.labels[original], features=self.features)


def _review(training, config):
    # Both centroid fits are deterministic. No development inputs, case IDs or
    # outcomes enter the model, including the disagreement decision.
    baseline = train(training, config["baseline"]).model
    challenger = train(training, config["challenger"]).model
    counts = defaultdict(Counter)
    sizes = Counter()
    labels = {label: str(i) for i, label in enumerate(baseline["labels"])}
    for row in training:
        label = labels[row["expected"]]
        sizes[label] += 1
        for token in _grams(row["input"], challenger["config"]):
            key = _key(token)
            if key in challenger["weights"]:
                counts[key][label] += 1
    # Compare per-class document rates, downweighting common terms. A common
    # scale keeps the independent evidence within the centroid integer bounds.
    evidence = {}
    n = len(training)
    for key, histogram in counts.items():
        idf = math.log(n / histogram.total()) / math.log(n)
        evidence[key] = {
            k: max(1, round(2**20 * idf * freq / sizes[k]))
            for k, freq in histogram.items()
        }
    return _Reviewed(
        dict(
            schema=_REVIEW, baseline=baseline, challenger=challenger, evidence=evidence
        )
    )


def train(training, config):
    """Fit class centroids on a bounded vocabulary ranked by document frequency."""
    if isinstance(config, dict) and "review" in config:
        return _review(training, trial_settings(config))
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
    if not isinstance(predictor, (_Predictor, _Reviewed)):
        from . import research_text

        return research_text.export_model(predictor)
    return deepcopy(predictor.model)


def _check_model(model):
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
    _check_weights(table, labels)


def _check_weights(table, labels):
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


def load_model(model):
    """Load a JSON artifact without evaluating Python or re-reading training cases."""
    if isinstance(model, dict) and "format" in model:
        from . import research_text

        return research_text.load_model(model)
    if isinstance(model, dict) and model.get("schema") == _REVIEW:
        if set(model) != {"schema", "baseline", "challenger", "evidence"}:
            raise Problem("Provide an exported Yoomi review model.")
        base, new, evidence = model["baseline"], model["challenger"], model["evidence"]
        _check_model(base)
        _check_model(new)
        if (
            base["labels"] != new["labels"]
            or base["config"] == new["config"]
            or not isinstance(evidence, dict)
            or evidence.keys() != new["weights"].keys()
        ):
            raise Problem("The review labels, configurations or evidence do not match.")
        _check_weights(evidence, base["labels"])
        return _Reviewed(deepcopy(model))
    _check_model(model)
    return _Predictor(deepcopy(model))


def _repair_proposal(feedback, configs, limit):
    """Give the strongest eligible improvement one disagreement review."""
    goal = feedback["goal"]
    if (
        goal["metric"] not in ("accuracy", "correct")
        or goal["direction"] != "maximize"
        or goal.get("maxRegressions", 0)
    ):
        return None
    base = feedback["baseline"]
    for row in sorted(feedback["history"], key=lambda r: -r["metrics"]["correct"]):
        if (
            row["accepted"]
            or "repair" in row
            or not row["regressed"]
            or not row["fixed"]
            or row["metrics"]["correct"] <= feedback["current"]["correct"]
        ):
            continue
        source = row["name"]
        config = dict(
            review="tf-idf", baseline=configs["baseline"], challenger=configs[source]
        )
        if config in configs.values() or "review" in configs[source]:
            continue
        # Account for both predictors and one evidence row per challenger
        # feature. Skip a trial we already know cannot meet a resource limit.
        if (
            "features" in base
            and base["features"] + 2 * row["metrics"]["features"] > limit
        ):
            continue
        name = f"review-{source}"[:128].rstrip()
        i = 1
        while name in configs:
            i += 1
            name = f"review-{i}-{source}"[:128].rstrip()
        return dict(
            name=name,
            config=config,
            repairOf=source,
            reason="When predictions differ, keep the baseline unless training terms support the new answer more strongly.",
        )
    return None


def propose(feedback):
    """Adapt the representation or vocabulary limit after development feedback."""
    if feedback["remaining"] < 1:
        return None
    configs = {name: trial_settings(c) for name, c in feedback["configs"].items()}
    plain = {name: config.get("challenger", config) for name, config in configs.items()}
    current = plain[feedback["selected"] or "baseline"]
    last = feedback["history"][-1] if feedback["history"] else None
    goal, measured = feedback["goal"], feedback["current"]
    failures = len(feedback["failed"])
    limit = goal["maximums"].get("features", 3 * _MAX_FEATURES)
    if "features" in goal["maxIncreasePct"]:
        allowance = Fraction(str(goal["maxIncreasePct"]["features"]))
        limit = min(limit, feedback["baseline"]["features"] * (1 + allowance / 100))
    repair = _repair_proposal(feedback, configs, limit)
    if repair:
        return repair
    limit = min(limit, _MAX_FEATURES)
    reduce_size = goal["metric"] == "features" and goal["direction"] == "minimize"
    # Continue the ordinary search from the underlying representation, not
    # the sum of all three tables in a selected review.
    size = measured.get("features")
    if "review" in configs[feedback["selected"] or "baseline"]:
        size = next(
            row["metrics"].get("features")
            for row in feedback["history"]
            if configs[row["name"]] == current
        )
    if reduce_size:
        limit = min(limit, goal["target"] if goal["target"] is not None else size // 2)
    cap = int(limit)
    if cap < 1:
        return None

    options = []
    oversized = (
        last and "repair" not in last and last["metrics"].get("features", 0) > cap
    )
    unresolved = (
        "1 development case was unresolved"
        if failures == 1
        else f"{failures} development cases were unresolved"
    )
    if (size is not None and size > cap) or oversized:
        subject = plain[last["name"]] if oversized else current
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
        alternate = "word" if plain[last["name"]]["unit"] == "char" else "char"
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
