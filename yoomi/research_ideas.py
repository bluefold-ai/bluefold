"""Cross-layer experiments for a stalled search. Only fixed queries may leave Yoomi."""

import re
from dataclasses import dataclass
from itertools import zip_longest
from urllib.parse import urldefrag

from bluefold import papers
from bluefold.engine import Problem
from bluefold.engine.files import digest

from .research_planner import _card, _library


@dataclass(frozen=True)
class _Idea:
    layer: str
    query: str
    technique: str
    context: str
    title: str
    url: str
    note: str
    hypothesis: str
    test: str
    risk: str


# Each note describes the linked work. The adaptation and its test are local
# hypotheses. Search results can add references, never change an experiment.
_IDEAS = {
    "tfidf": _Idea(
        layer="representation",
        query="TF-IDF text classification",
        technique=r"tf[ -]?idf|term frequency[ -]inverse document frequency",
        context=r"text|documents?|n[ -]?grams?|centroids?|classification",
        title="Classification of text documents using sparse features",
        url="https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html",
        note="The scikit-learn example compares nearest centroids and other classifiers on sparse TF-IDF document vectors.",
        hypothesis="Combining word and character TF-IDF may preserve distinctive terms and spelling variants.",
        test="Fit IDF and label centroids on training text only. Compare top-one accuracy, regressions and p95 with the current policy.",
        risk="Rare fragments may dominate short inputs or produce an empty vector.",
    ),
    "ridge": _Idea(
        layer="training",
        query="ridge classification text",
        technique=r"ridge[ -]?(?:regression|classifi(?:er|cation))s?",
        context=r"text|documents?|tf[ -]?idf|language|intent|sentences?",
        title="RidgeClassifier",
        url="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeClassifier.html",
        note="Ridge classification fits a regularized regression to encoded class targets.",
        hypothesis="A linear decision boundary may separate overlapping labels better than their centroids.",
        test="Hold the word and character TF-IDF features fixed. Compare a ridge head against the centroid head on the same split.",
        risk="Choosing regularization on the final check would overstate generalization.",
    ),
    "selective": _Idea(
        layer="inference",
        query="LLM routing",
        technique=r"routellm|(?:model|llm|query|dynamic)[ -]rout(?:ing|ers?)|rout(?:e|ing) (?:between|queries)",
        context=r"llms?|language models?|inference|classifiers?",
        title="RouteLLM: Learning to Route LLMs with Preference Data",
        url="https://arxiv.org/abs/2406.18665",
        note="RouteLLM learns to choose between two language models per request to balance quality and cost.",
        hypothesis="Two policies may disagree on the inputs where choosing a different answer helps.",
        test="Keep agreed answers. Compare the disagreement rule with each policy alone, counting new errors and timing both calls.",
        risk="Both policies can agree on an error. Evaluating both may exceed the latency budget.",
    ),
    "rerank": _Idea(
        layer="workflow",
        query="cross-encoder reranking",
        technique=r"cross[ -]?encoders?",
        context=r"re[ -]?rank\w*|retriev\w*|ranking",
        title="Retrieve & Re-Rank",
        url="https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html",
        note="Sentence Transformers uses a cross-encoder to score query and candidate pairs after retrieval.",
        hypothesis="Jointly scoring the request and each shortlisted description may resolve near ties.",
        test="Keep the shortlist fixed. Compare cross-encoder ranking with the existing order and measure end-to-end p95.",
        risk="A reranker adds work per candidate and cannot recover a missing answer.",
    ),
    "catalog": _Idea(
        layer="workflow",
        query="hybrid retrieval",
        technique=r"reciprocal rank fusion|hybrid (?:search|retriev\w*)|rank fusion",
        context=r"retriev\w*|documents?|search|rankings?",
        title="Reciprocal Rank Fusion outperforms Condorcet and Individual Rank Learning Methods",
        url="https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf",
        note="Reciprocal rank fusion combines document rankings produced by multiple retrieval systems.",
        hypothesis="Searching a separate catalog alongside the current candidates may recover options the first search missed.",
        test="Add at most one extra candidate from the catalog. Compare top-one accuracy, the number of scored pairs and latency with the original shortlist.",
        risk="An incomplete catalog or stale descriptions can displace good candidates.",
    ),
    "encoder": _Idea(
        layer="model",
        query="sentence encoders intent",
        technique=r"(?:sentence|frozen|pretrained|dual)[ -]encoders?|sentence embeddings?",
        context=r"intent|classification|retriev\w*|semantic similarity",
        title="Efficient Intent Detection with Dual Sentence Encoders",
        url="https://arxiv.org/abs/2003.04807",
        note="The authors evaluate pretrained sentence encoders for intent detection with limited training data.",
        hypothesis="A frozen sentence encoder may match paraphrases that share few words.",
        test="Swap the text representation while keeping the classifier and split fixed. Include encoding time and peak memory.",
        risk="A larger encoder may miss domain terms and exceed the memory or latency budget.",
    ),
    "profile": _Idea(
        layer="systems",
        query="GPU kernel profiling",
        technique=r"nsight compute|profil(?:e|es|ing|ers?)|roofline",
        context=r"gpus?|kernels?|cuda|inference|accelerators?",
        title="NVIDIA Nsight Compute Profiling Guide",
        url="https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html",
        note="Nsight Compute collects per-kernel GPU metrics. More detailed profiling can add overhead.",
        hypothesis="Measuring time by stage may reveal whether hardware changes can affect the slow path.",
        test="Time preprocessing, transfers and compute separately. Profile hot kernels only if device work dominates. Recheck p95 without profiling.",
        risk="Profiler overhead can distort timing. A host-bound workload may not benefit from kernel tuning.",
    ),
}


def _match(idea, card, origin, query):
    title, url, body = card
    technique = rf"\b(?:{idea.technique})\b"
    context = rf"\b(?:{idea.context})\b"
    match = re.search(technique, body, re.I)
    if not match or (origin != "bundled" and not re.search(context, body, re.I)):
        return None
    score = 2 * bool(re.search(technique, title, re.I)) + bool(
        re.search(context, title, re.I)
    )
    return dict(
        title=title,
        url=url,
        origin=origin,
        matched=match.group(),
        sourceDigest=digest(card),
        query=query,
        score=score,
    )


def _key(url):
    # A saved excerpt and a public abstract can point at the same paper.
    url = urldefrag(url).url.rstrip("/")
    if url.startswith("https://arxiv.org/abs/"):
        return re.sub(r"v\d+$", "", url)
    return url


def _proposal(method, records):
    idea = _IDEAS[method]
    card = idea.title, idea.url, idea.note
    bundled = _match(idea, card, "bundled", None)
    evidence = [dict(bundled, note=idea.note)]
    matches = []
    for source, origin, query in records:
        if match := _match(idea, source, origin, query):
            matches.append(match)
    matches.sort(key=lambda e: (-e["score"], e["url"], e["origin"], e["sourceDigest"]))
    seen = {_key(idea.url)}
    for match in matches:
        key = _key(match["url"])
        if key not in seen:
            evidence.append(match)
            seen.add(key)
            if len(evidence) == 3:
                break
    return dict(
        method=method,
        layer=idea.layer,
        hypothesis=idea.hypothesis,
        test=idea.test,
        risk=idea.risk,
        evidence=evidence,
    )


def discover(layers, *, library=False, public=False, tried=(), limit=8):
    """Propose one untried method per requested layer before filling extra slots.

    Queries are a plan. Only the two search logs indicate actual lookups.
    Evidence matches describe related work, never measured gains on this task.
    """
    if (
        type(library) is not bool
        or type(public) is not bool
        or type(limit) is not int
        or limit < 1
    ):
        raise Problem("Choose a positive proposal limit and explicit search options.")
    if not isinstance(layers, (list, tuple)) or not all(
        isinstance(layer, str) and layer in {i.layer for i in _IDEAS.values()}
        for layer in layers
    ):
        raise Problem("Choose an ordered list of supported research layers.")
    if not isinstance(tried, (list, tuple, set, frozenset)) or not all(
        isinstance(m, str) for m in tried
    ):
        raise Problem("Provide previously tried method IDs.")
    groups = [
        [m for m, idea in _IDEAS.items() if idea.layer == layer and m not in tried]
        for layer in dict.fromkeys(layers)
    ]
    methods = [m for band in zip_longest(*groups) for m in band if m][:limit]
    queries = [_IDEAS[m].query for m in methods]
    result = dict(queries=queries, librarySearch=[], publicSearch=[], warnings=[])
    records = []
    for enabled, origin, lookup in (
        (library, "library", _library),
        (public, "public", papers.search),
    ):
        if not enabled:
            continue
        log = result[origin + "Search"]
        for query in queries:
            try:
                hits = list(lookup(query))
            except (Problem, OSError, ValueError, KeyError, TypeError, AttributeError):
                log.append(dict(query=query, status="error", count=0))
                result["warnings"].append(
                    f"{origin.capitalize()} search unavailable. Remaining {origin} queries skipped."
                )
                break
            log.append(dict(query=query, status="ok", count=len(hits)))
            for hit in hits:
                if card := _card(hit):
                    records.append((card, origin, query))
    return dict(result, proposals=[_proposal(m, records) for m in methods])
