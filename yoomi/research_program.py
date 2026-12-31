"""Generate small, reviewable classifier programs from evidence. No source text is code."""

import math
import re
import struct
from collections import Counter, defaultdict
from itertools import combinations

from bluefold.engine import Problem

from . import classifier_architecture as architecture
from . import intent_experts, pair_experts

EXPERT_METHODS = frozenset((*pair_experts.METHODS, *intent_experts.ALL_METHODS))

# Short method notes written for this project. These aren't author abstracts.
SOURCES = (
    dict(
        title="Baselines and Bigrams: Simple, Good Sentiment and Topic Classification",
        url="https://aclanthology.org/P12-2018/",
        abstract="NB-SVM uses smoothed class log-count ratios to transform text features before training a linear classifier. The paper compares word bigrams on sentiment and topic tasks.",
    ),
    dict(
        title="Bag of Tricks for Efficient Text Classification",
        url="https://aclanthology.org/E17-2068/",
        abstract="For efficient text classification, fastText adds word n-grams to a bag of words to capture local order with low inference cost.",
    ),
    dict(
        title="Discriminative Training Methods for Hidden Markov Models: Theory and Experiments with Perceptron Algorithms",
        url="https://aclanthology.org/W02-1001/",
        abstract="The averaged perceptron combines weights across online updates. The experiments study taggers. Weight averaging keeps one prediction model at inference time.",
    ),
    dict(
        title="Enriching Word Vectors with Subword Information",
        url="https://aclanthology.org/Q17-1010/",
        abstract="Boundary markers and character n-grams provide subword features for rare and unseen words. The paper learns word representations, not a CLI classifier.",
    ),
)

METHODS = ("word_ngrams", "char_ngrams", "nbsvm", "averaged_perceptron")


def synthesize(plan, budget):
    """Each program is a set of operators. Coverage first, then evidence-backed compositions."""
    if type(budget) is not int or not 1 <= budget <= 16:
        raise Problem("Choose a research budget of 1–16 trials.")
    methods = []
    for proposal in plan["proposals"]:
        op = proposal["method"]
        if op not in METHODS or not proposal.get("evidence"):
            raise Problem("Expected a supported method backed by a source.")
        if op not in methods:
            methods.append(op)
    programs = {}
    for size in range(1, len(methods) + 1):
        for ops in combinations(methods, size):
            programs[" + ".join(ops)] = ops
            if len(programs) >= budget:
                return programs
    return programs


def _parts(w, ops):
    text = "<" + w + ">"
    n = 4 if "char_ngrams" in ops else 3
    terms = [w, *(":" + text[i : i + n] for i in range(len(text) - n + 1))]
    if "multiscale" in ops:
        terms.extend(":" + text[i : i + 3] for i in range(len(w)))
    return terms


def _keys(prompt, ops):
    if "ridge" in ops:
        words = re.findall("[a-z0-9]+", prompt.lower())
    else:
        words = re.findall(r"\w+", prompt.casefold())
    if "ridge" in ops:
        # Count fragments once per distinct word, enabling pre-summed word vectors.
        terms = [t for w in set(words) for t in _parts(w, ops)]
        if "word_ngrams" in ops:
            terms.extend({a + " " + b for a, b in zip(words, words[1:], strict=False)})
        return terms
    terms = set(words)
    if "word_ngrams" in ops:
        terms.update(a + " " + b for a, b in zip(words, words[1:], strict=False))
    if "char_ngrams" in ops:
        # Within-word trigrams with boundaries. Keep complete words too.
        for word in words:
            text = "<" + word + ">"
            terms.update(":" + text[i : i + 3] for i in range(len(word)))
    return terms


def _check(ops):
    if (
        not ops
        or len(set(ops)) != len(ops)
        or any(
            type(op) is not str
            or op
            not in (
                *METHODS,
                "ridge",
                "multiscale",
                "class_vectors",
                "lsa",
                *architecture.REVIEWS,
                *EXPERT_METHODS,
            )
            for op in ops
        )
        or (
            set(ops).intersection(EXPERT_METHODS)
            and (
                len(ops) < 2
                or len(set(ops).intersection(EXPERT_METHODS)) != 1
                or set(ops).intersection(
                    (*architecture.REVIEWS, "lsa", "class_vectors")
                )
            )
        )
        or ("ridge" in ops and "averaged_perceptron" in ops)
        or ("class_vectors" in ops and set(ops) != set(architecture.VECTORS))
        or (("lsa" in ops or "review_lsa" in ops) and "ridge" not in ops)
        or (
            set(ops).intersection(architecture.REVIEWS)
            and (
                len(set(ops).intersection(architecture.REVIEWS)) != 1
                or len(ops) < 2
                or "lsa" in ops
            )
        )
        or ("multiscale" in ops and not {"ridge", "char_ngrams"}.issubset(ops))
    ):
        raise Problem("Unknown research program.")


def _probe(primary_ops, seed):

    def build(training):
        model = fit([*seed, *training], primary_ops)
        return model["labels"], _packed(model, True)

    return build


def discover_experts(rows, group, primary_ops, *, seed=()):
    """Group-disjoint predictions from training data only. Omit derived examples here."""
    return pair_experts.discover(rows, group, _probe(primary_ops, seed))


def discover_gaps(rows, group, primary_ops, *, seed=(), actions=None, exclude=()):
    """Reserve prior supplements for deduplication without training the probes on them."""
    return pair_experts.discover_gaps(
        rows, group, _probe(primary_ops, seed), actions=actions, seed=[*seed, *exclude]
    )


def discover_intents(rows, group, primary_ops, *, seed=(), actions=None, exclude=()):
    plan = discover_gaps(
        rows, group, primary_ops, seed=seed, actions=actions, exclude=exclude
    )
    return intent_experts.contrasts(
        plan, [*seed, *exclude, *((r["prompt"], r["expected"]) for r in rows)]
    )


def discover_routes(
    rows,
    group,
    primary_ops,
    *,
    seed=(),
    actions=None,
    exclude=(),
    project=None,
    supplements=(),
):
    """Fit separate review limits using only evidence from this training split."""
    from . import expert_memory

    return expert_memory.discover(
        rows, group, primary_ops, seed, actions, exclude, project, supplements
    )


def discover_scopes(
    rows,
    group,
    primary_ops,
    *,
    seed=(),
    actions=None,
    exclude=(),
    project=None,
    supplements=(),
):
    """Teach specialists which part of a request must remain untouched."""
    from . import scope_experts

    plan = discover_routes(
        rows,
        group,
        primary_ops,
        seed=seed,
        actions=actions,
        exclude=exclude,
        project=project,
        supplements=supplements,
    )
    reserved = [
        *seed,
        *supplements,
        *exclude,
        *((r["prompt"], r["expected"]) for r in rows),
    ]
    return scope_experts.contrasts(plan, reserved)


def fit(pairs, ops, *, expert_plan=None):
    """Adapt the paper ideas to a multiclass linear update, not a paper reproduction."""
    _check(ops)
    labels = sorted({y for _, y in pairs})
    if not 1 <= len(labels) <= 128:
        raise Problem("Use 1–128 distinct classifier labels.")
    expert = set(ops).intersection(EXPERT_METHODS)
    if expert:
        method = expert.pop()
        primary = fit(pairs, tuple(t for t in ops if t != method))
        if method in intent_experts.ALL_METHODS:
            return dict(
                schema="research-1",
                ops=list(ops),
                labels=labels,
                primary=primary,
                **intent_experts.train(pairs, labels, expert_plan, method),
            )
        experts = pair_experts.train(pairs, labels, expert_plan, method)
        return dict(
            schema="research-1",
            ops=list(ops),
            labels=labels,
            extra=sum(len(e.get("examples", [])) for e in expert_plan)
            if method in pair_experts.GAP_CONTROLS
            else 0,
            primary=primary,
            experts=experts,
        )
    if expert_plan is not None:
        raise Problem("An expert plan requires an expert classifier.")
    if set(ops).intersection(architecture.REVIEWS):
        first, second = architecture.stages(ops)
        return dict(
            schema="research-1",
            ops=list(ops),
            labels=labels,
            extra=0,
            primary=fit(pairs, first),
            reviewer=fit(pairs, second),
        )
    ids = {y: i for i, y in enumerate(labels)}
    data = [(sorted(_keys(q, ops)), ids[y]) for q, y in pairs]
    if "class_vectors" in ops:
        return dict(
            schema="research-1",
            ops=list(ops),
            labels=labels,
            weights=architecture.class_vectors(data, labels),
            extra=0,
        )
    size = len(labels)
    freq = Counter(t for terms, _ in data for t in terms)
    if "ridge" in ops:
        return _ridge(data, labels, freq, ops)
    counts = Counter((t, y) for terms, y in data for t in terms)
    totals = Counter()
    for terms, y in data:
        totals[y] += len(terms)
    total = sum(totals.values())
    # Diagonal feature transform per one-vs-rest class. Fold it into the
    # exported coefficients, so neither ratios nor updates run at inference.
    ratios = {}

    def scale(t, y):
        if "nbsvm" not in ops:
            return 1.0
        if (t, y) not in ratios:
            positive = counts[t, y]
            a = (positive + 1) / (totals[y] + len(freq))
            b = (freq[t] - positive + 1) / (total - totals[y] + len(freq))
            ratios[t, y] = math.log(a / b)
        return ratios[t, y]

    weights = defaultdict(dict)
    stamp = {}
    cumulative = defaultdict(float)
    average = "averaged_perceptron" in ops
    step = 0
    for epoch in range(10):
        mistakes = 0
        for terms, y in reversed(data) if epoch % 2 else data:
            scores = [0.0] * size
            for token in terms:
                for label, w in weights[token].items():
                    scores[label] += w
            other = max(
                (i for i in range(size) if i != y), key=scores.__getitem__, default=y
            )
            if other != y and scores[y] - scores[other] < 1:
                mistakes += 1
                for token in terms:
                    for label, sign in ((y, 1), (other, -1)):
                        w = weights[token].get(label, 0.0)
                        if average:
                            previous = stamp.get((token, label), 0)
                            cumulative[token, label] += (step - previous) * w
                            stamp[token, label] = step
                        # For transformed feature r*x, the update and its
                        # inference-time projection each contribute a factor r.
                        weights[token][label] = w + sign * scale(token, label) ** 2
            step += 1
        if not mistakes:
            break
    if average:
        for t, row in weights.items():
            for y, w in row.items():
                row[y] = (cumulative[t, y] + (step - stamp[t, y]) * w) / step
    # Exact integer addition at inference after one fixed-point quantization.
    table = {
        t: {str(y): round(v * 4096) for y, v in row.items() if round(v * 4096)}
        for t, row in weights.items()
        if row
    }
    return dict(
        schema="research-1", ops=list(ops), labels=labels, weights=table, extra=0
    )


def _multiscale_vector(packed):
    """Combine each known four-character fragment with its three-character prefix."""
    triples = {t[1:]: w for t, w in packed.items() if t.startswith(":") and len(t) == 4}
    combined = {
        t[1:]: w + triples.get(t[1:4], 0)
        for t, w in packed.items()
        if t.startswith(":") and len(t) == 5
    }

    def vector(word):
        text = "<" + word + ">"
        # The final triple lacks a four-character extension.
        value = packed.get(word, 0) + triples.get(text[-3:], 0)
        for i in range(len(word) - 1):
            weight = combined.get(text[i : i + 4])
            value += triples.get(text[i : i + 3], 0) if weight is None else weight
        return value

    return vector


def review_capacity(model, rows):
    """Audit a frozen cascade after evaluation. Never use this to select a threshold."""
    ops = tuple(model["ops"])
    _check(ops)
    if not set(ops).intersection(architecture.REVIEWS):
        raise Problem("Expected a two-stage classifier.")
    first, second = architecture.checked_stages(model, ops)
    primary, reviewer = _packed(first, True), _packed(second, True)
    labels = model["labels"]
    missed, runner_up, supported, reachable = [], [], [], []
    for row in rows:
        scores, _ = primary(row["prompt"])
        order = sorted(range(len(labels)), key=scores.__getitem__, reverse=True)
        expected, name = row["expected"], row["id"]
        if labels[order[0]] == expected:
            continue
        missed.append(name)
        eligible = len(order) > 1 and labels[order[1]] == expected
        if eligible:
            runner_up.append(name)
        review, offset = reviewer(row["prompt"])
        top = max(review)
        if (
            top > offset
            and review.count(top) == 1
            and labels[review.index(top)] == expected
        ):
            supported.append(name)
            if eligible:
                reachable.append(name)
    return dict(
        primaryMisses=missed,
        runnerUp=runner_up,
        reviewerCorrect=supported,
        correctable=reachable,
    )


def track_reviews(model, events, *, audit=None):
    """Record held-out routes separately from timed prediction."""
    labels = []
    classify = compile_model(
        model, on_review=lambda a, b: labels.append((a, b)), audit=audit
    )

    def classify_and_record(prompt):
        answer = classify(prompt)
        if labels:
            events[prompt] = labels.pop()
        return answer

    return classify_and_record


def compile_model(model, *, on_review=None, audit=None):
    """Compile a prompt-only classifier. The optional observer sees only labels."""
    if model.get("schema") != "research-1":
        raise Problem("Unknown classifier schema.")
    ops = tuple(model["ops"])
    _check(ops)
    expert = set(ops).intersection(EXPERT_METHODS)
    if expert:
        method = expert.pop()
        primary = model.get("primary", {})
        if primary.get("labels") != model["labels"] or tuple(
            primary.get("ops", ())
        ) != tuple(t for t in ops if t != method):
            raise Problem("Pair expert primary classifier changed.")
        if method in intent_experts.ALL_METHODS:
            return intent_experts.compile_intents(
                model, _packed(primary, True), method, on_review, audit=audit
            )
        return pair_experts.compile_experts(
            model["labels"],
            _packed(primary, True),
            model.get("experts"),
            method,
            on_review,
            vocabulary=primary["weights"],
        )
    if set(ops).intersection(architecture.REVIEWS):
        primary, reviewer = architecture.checked_stages(model, ops)
        return architecture.cascade(
            model["labels"], _packed(primary, True), _packed(reviewer, True), on_review
        )
    return _packed(model, False)


def _packed(model, scores_only):
    """Pack integer class scores into non-overlapping lanes for a fast sum."""
    if model["schema"] != "research-1":
        raise Problem("Unknown classifier schema.")
    ops = tuple(model["ops"])
    _check(ops)
    labels = model["labels"]
    if not 1 <= len(labels) <= 128:
        raise Problem("Invalid number of labels.")
    table = model["weights"]
    # The general scorer uses distinct terms. The ridge scorer checks its
    # maximum token count separately, since two words can share a fragment.
    bound = sum(max(map(abs, row.values()), default=0) for row in table.values())
    if "ridge" in ops:
        bound = 32768 * max(
            (abs(v) for row in table.values() for v in row.values()), default=0
        )
    width = 4 if bound < 2**31 else 8
    if bound >= 2**63:
        raise Problem("Classifier coefficients too large.")
    offset = 1 << (8 * width - 1)
    codec = struct.Struct("<" + ("I" if width == 4 else "Q") * len(labels))
    bias = int.from_bytes(codec.pack(*([offset] * len(labels))), "little")
    packed = {}
    for token, row in table.items():
        value = 0
        for y, w in row.items():
            index = int(y)
            if not 0 <= index < len(labels) or type(w) is not int:
                raise Problem("Invalid classifier coefficient.")
            value += w << (8 * width * index)
        packed[token] = value

    if "ridge" in ops:

        def simple(word):
            return sum(packed.get(t, 0) for t in _parts(word, ops))

        vector = _multiscale_vector(packed) if "multiscale" in ops else simple
        lookup = {
            w: vector(w) for w in packed if not w.startswith(":") and " " not in w
        }
        tokenize = re.compile("[a-z0-9]+").findall
        # Index only training bigrams. Unseen prompt text never enters a cache.
        bigrams = (
            {tuple(t.split(" ", 1)): v for t, v in packed.items() if " " in t}
            if "word_ngrams" in ops
            else {}
        )

    def predict(prompt):
        if "ridge" in ops:
            text = prompt.lower()
            if len(text) > 16000:
                raise Problem("Use a prompt up to 16,000 characters.")
            words = tokenize(text)
            combined = bias
            for word in set(words):
                value = lookup.get(word)
                combined += vector(word) if value is None else value
            if bigrams:
                for pair in set(zip(words, words[1:], strict=False)):
                    combined += bigrams.get(pair, 0)
        else:
            combined = sum((packed.get(k, 0) for k in _keys(prompt, ops)), bias)
        scores = codec.unpack(combined.to_bytes(codec.size, "little"))
        if scores_only:
            return scores, offset
        return labels[scores.index(max(scores))]

    return predict


def emit(ops):
    """Materialize a Python training module using only names from the finite grammar."""
    _check(ops)
    parameters = ", *, expert_plan" if set(ops).intersection(EXPERT_METHODS) else ""
    keyword = ", expert_plan=expert_plan" if parameters else ""
    return (
        '"""Generated Yoomi classifier. Supply training pairs, never reserved examples."""\n'
        "from yoomi.research_program import compile_model, fit\n\n"
        f"OPERATORS = {tuple(ops)!r}\n\n"
        f"def train(pairs{parameters}):\n    return fit(pairs, OPERATORS{keyword})\n\n"
        "def classifier(model):\n    return compile_model(model)\n"
    )


def _ridge(data, labels, freq, ops):
    """Optional second round. Transfer feature operators into the P3 solver."""
    import numpy as np

    vocab = sorted(t for t, v in freq.items() if v >= 2)
    ids = {t: i for i, t in enumerate(vocab)}
    x = np.zeros((len(data), len(vocab)))
    for i, (terms, _) in enumerate(data):
        for t, n in Counter(terms).items():
            if t in ids:
                x[i, ids[t]] = n
    targets = np.eye(len(labels))[[y for _, y in data]]
    scale = np.log((len(data) + 1) / (1 + (x > 0).sum(axis=0)))
    if "nbsvm" in ops:
        # Share a feature scale across classes so ridge needs one solve.
        positive = targets.T @ x
        negative = x.sum(axis=0) - positive

        def smooth(counts):
            return (1 + counts) / (len(vocab) + counts.sum(axis=1, keepdims=True))

        ratio = np.log(smooth(positive) / smooth(negative))
        scale *= 1 + np.max(np.abs(ratio), axis=0)
    x *= scale
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    if "lsa" in ops:
        w = architecture.latent_weights(x, targets)
    else:
        w = x.T @ np.linalg.solve(x @ x.T + 0.5 * np.eye(len(data)), targets)
    coefficients = np.rint(w * scale[:, None] * 2**20).astype(np.int64)
    table = {
        t: {str(j): int(v) for j, v in enumerate(row) if v}
        for t, row in zip(vocab, coefficients, strict=True)
    }
    return dict(
        schema="research-1", ops=list(ops), labels=labels, weights=table, extra=0
    )


def transfer(programs, cv, control):
    """If the incumbent leads, move supported features to its ridge objective."""
    if cv["ranking"][0] != control:
        return {}
    return {
        "ridge + " + name: ("ridge", *ops)
        for name, ops in programs.items()
        if "averaged_perceptron" not in ops
    }
