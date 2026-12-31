"""Research options for blocked short-label experiments.

Only built-in search phrases leave this process, and only when public=True.
Source text is evidence for a local hypothesis, never executable instructions.
"""

import re
from urllib.parse import urlsplit

from bluefold import papers, research_search
from bluefold.engine import Problem
from bluefold.engine.files import digest

# A title can rank a match, but the body must name the technique.
_METHODS = {
    "word_ngrams": (
        "word n-grams text classification",
        r"\b(?:word[- ](?:n[- ]?grams?|bigrams?|trigrams?)|(?:bigrams?|trigrams?) of words)\b",
        "Adjacent words may separate requests sharing a noun but asking for different actions.",
        {"regression", "generalization_gap", "representation", "ambiguity"},
    ),
    "nbsvm": (
        "NB-SVM text classification",
        r"\b(?:nb[- ]?svm|log[- ]count[- ]ratios?)\b",
        "Log-count ratios may give discriminative terms more influence in a linear classifier.",
        {"latency", "no_gain"},
    ),
    "averaged_perceptron": (
        "averaged perceptron classification",
        r"\b(?:averaged perceptrons?|averag(?:e|ing) (?:the )?perceptron (?:weights|parameters)|perceptron weight averaging)\b",
        "Averaging training updates may reduce sensitivity to example order without extra prediction passes.",
        {"latency", "regression"},
    ),
    "char_ngrams": (
        "character n-grams classification",
        r"\b(?:char(?:acter)?[- ](?:n[- ]?grams?|bigrams?|trigrams?)|n[- ]?grams? of characters)\b",
        "Character fragments may transfer across inflections and unfamiliar word forms.",
        {"generalization_gap", "no_gain", "coverage", "representation"},
    ),
}
_CONTEXT = {
    "latency": r"\b(?:linear|fast|efficient|latency|speed|sparse)\b",
    "regression": r"\b(?:robust|stability|averag\w+|order)\b",
    "no_gain": r"\b(?:accuracy|generalization|unseen|small|short)\b",
    "generalization_gap": r"\b(?:generalization|unseen|out[- ]of[- ]vocabulary|sparse)\b",
}


def _score(split, field):
    value = split.get(field)
    total = split.get("total")
    if (
        type(total) is not int
        or total <= 0
        or type(value) is not int
        or not 0 <= value <= total
    ):
        raise Problem("Use a completed classifier score with valid counts.")
    return value


def _signals(reports, max_ms):
    signals = set()
    for report in reports:
        if not isinstance(report, dict):
            raise Problem("Provide previous classifier reports.")
        if report.get("decision") not in ("blocked", "keep_baseline"):
            continue
        live = report.get("live", {})
        fresh = live.get("fresh") or report.get("validation")
        dev = live.get("dev") or report.get("development")
        exhausted = report["decision"] == "keep_baseline" and report.get("history")
        if not fresh and not exhausted:
            continue
        # Only a fixed category changes the order. No diagnostic case text is a query.
        focus = report.get("bottleneck", {}).get("focus")
        if focus in ("coverage", "representation", "ambiguity"):
            signals.add(focus)
        if not fresh:
            # A completed search can exhaust the budget before any validation run.
            signals.update(("stagnation", "exhausted"))
            for trial in report["history"]:
                if any(trial.get(k, 0) > max_ms for k in ("meanMs", "p95Ms")):
                    signals.add("latency")
                if trial.get("lost"):
                    signals.add("regression")
            continue
        signals.add("stagnation")
        after = _score(fresh, "after" if "after" in fresh else "correct")
        if after <= _score(fresh, "before"):
            signals.add("no_gain")
        if fresh.get("regressed"):
            signals.add("regression")
        if dev:
            correct = _score(dev, "after" if "after" in dev else "correct")
            if correct * fresh["total"] > after * dev["total"]:
                signals.add("generalization_gap")
        timing = fresh.get("timing", {}).get("after", fresh)
        if report.get("speedMet") is False or any(
            timing.get(k, 0) > max_ms for k in ("meanMs", "p95Ms")
        ):
            signals.add("latency")
    return signals


def _library(query):
    for hit in research_search.search_research(query, limit=12)["hits"]:
        if hit.get("ref") and not hit.get("questionId"):
            item = hit["excerpt"]
            yield dict(title=item["title"], url=item["url"], abstract=item["quote"])


def _card(source):
    if not isinstance(source, dict):
        return None
    title, url, body = (source.get(k) for k in ("title", "url", "abstract"))
    if not all(isinstance(s, str) and s.strip() for s in (title, url, body)):
        return None
    if (
        len(title) > 1000
        or len(url) > 2048
        or len(body) > 50000
        or any(c.isspace() for c in url)
    ):
        return None
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
        ):
            return None
    except ValueError:
        return None
    return title, url, body


def plan(
    reports,
    sources=(),
    *,
    tried=(),
    max_methods=4,
    max_ms=0.025,
    library=False,
    public=False,
):
    """Rank supported methods from saved run decisions and public source summaries.

    Each source has title, url and abstract. Pass previously executed method IDs in
    tried. Local and public discovery are opt-in. No case texts, labels, model
    parameters or report identifiers are needed by the search providers.
    """
    if (
        type(max_methods) is not int
        or not 1 <= max_methods <= len(_METHODS)
        or type(max_ms) not in (int, float)
        or not 0 < max_ms <= 60000
        or type(library) is not bool
        or type(public) is not bool
    ):
        raise Problem(
            "Choose 1–4 methods, a positive latency limit and explicit search options."
        )
    try:
        signals = _signals(reports, max_ms)
    except (AttributeError, TypeError) as exc:
        raise Problem("Provide completed classifier reports.") from exc
    result = dict(
        status="stopped",
        reason="",
        question=f"Which lightweight text classifier improves unseen labels without losing passes at mean and p95 ≤ {max_ms:g} ms?",
        signals=sorted(signals),
        queries=[],
        proposals=[],
        publicSearch=[],
        librarySearch=[],
        warnings=[],
        maxMs=max_ms,
    )
    if not signals:
        return dict(
            result,
            reason="Collect a blocked independent evaluation before researching changes.",
        )
    attempted = set(tried)
    pending = [m for m in _METHODS if m not in attempted]
    if not pending:
        return dict(result, reason="All supported methods have been tried.")
    hits = {m: {} for m in pending}
    result["queries"] = [_METHODS[m][0] for m in pending]

    def search(records, origin):
        for source in records:
            card = _card(source)
            if not card:
                continue
            title, url, body = card
            for method in pending:
                _, pattern, _, _ = _METHODS[method]
                match = re.search(pattern, body, re.I)
                if not match:
                    continue
                score = sum(
                    bool(re.search(pattern, body, re.I))
                    for signal, pattern in _CONTEXT.items()
                    if signal in signals
                )
                score += 2 * bool(re.search(pattern, title, re.I))
                score += 2 * bool(
                    re.search(
                        r"\b(?:classifi\w*|categorization|text|sentiment|language)\b",
                        body,
                        re.I,
                    )
                )
                if url not in hits[method] or hits[method][url]["score"] < score:
                    hits[method][url] = dict(
                        title=title,
                        url=url,
                        origin=origin,
                        matched=match.group(),
                        score=score,
                        sourceDigest=digest(card),
                    )

    search(sources, "supplied")
    for enabled, origin, lookup in (
        (library, "library", _library),
        (public, "public", papers.search),
    ):
        if not enabled:
            continue
        log = result[origin + "Search"]
        for query in result["queries"]:
            try:
                records = list(lookup(query))
            except Problem:
                log.append(dict(query=query, status="error", count=0))
                result["warnings"].append(
                    f"{origin.capitalize()} search unavailable. Remaining queries skipped."
                )
                break
            log.append(dict(query=query, status="ok", count=len(records)))
            search(records, origin)
    proposals = []
    for method, matches in hits.items():
        if not matches:
            continue
        evidence = sorted(matches.values(), key=lambda e: (-e["score"], e["url"]))[:2]
        _, _, hypothesis, targets = _METHODS[method]
        addresses = sorted(signals & targets)
        score = evidence[0]["score"] + len(evidence) + len(addresses) * 2
        proposals.append(
            dict(
                method=method,
                hypothesis=hypothesis,
                addresses=addresses,
                evidence=evidence,
                score=score,
            )
        )
    if not proposals:
        return dict(
            result,
            reason="No new supported method was found in the retrieved evidence.",
        )
    proposals.sort(key=lambda p: (-p["score"], p["method"]))
    return dict(
        result,
        status="ready",
        reason="An earlier search exhausted its candidates or failed independent validation.",
        proposals=proposals[:max_methods],
    )
