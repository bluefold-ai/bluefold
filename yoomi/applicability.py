"""Assess dated, contextual development outcomes before ordering local trials."""

from collections.abc import Mapping
from datetime import UTC, date, datetime
from fractions import Fraction

from bluefold.engine import Problem
from bluefold.engine.files import digest

SCHEMA = "yoomi-transfer-v3"
MIN_SIMILARITY = 0.6
MIN_AGREEMENT = 0.75
MAX_AGE_DAYS = 90
_WEIGHTS = {"selected": 1, "accepted": 1, "neutral": 0, "rejected": -1}


def today():
    return datetime.now(UTC).date()


def attributes(context):
    """Keep attribute names and values local. Count absent keys as mismatches."""
    if (
        not isinstance(context, Mapping)
        or not 1 <= len(context) <= 32
        or any(
            not isinstance(s, str) or not s or s != s.strip()
            for pair in context.items()
            for s in pair
        )
    ):
        raise Problem("Provide 1–32 named context attributes with stable text values.")
    return {digest([SCHEMA, k]): digest([SCHEMA, k, v]) for k, v in context.items()}


def valid_record(row, pattern):
    context = row["context"]
    try:
        day = date.fromisoformat(row["recordedOn"])
    except (TypeError, ValueError):
        return False
    return (
        day.isoformat() == row["recordedOn"]
        and isinstance(context, dict)
        and 1 <= len(context) <= 32
        and all(
            isinstance(s, str) and pattern.fullmatch(s)
            for pair in context.items()
            for s in pair
        )
    )


def assess(
    keys,
    sources,
    *,
    profile,
    target,
    context,
    min_projects,
    min_similarity,
    min_agreement,
    max_age_days,
):
    """All scores are descriptive. No check result from validation is an input."""
    if (
        type(min_similarity) not in (int, float)
        or not 0 < min_similarity <= 1
        or type(min_agreement) not in (int, float)
        or not 0.5 < min_agreement <= 1
        or type(max_age_days) is not int
        or max_age_days < 0
    ):
        raise Problem(
            "Use similarity in (0, 1], agreement in (0.5, 1] and a nonnegative whole age in days."
        )
    inspected, eligible, local = _compare_projects(
        keys,
        sources,
        profile,
        target,
        context,
        Fraction(str(min_similarity)),
        max_age_days,
    )
    evidence, priority = _rank_methods(
        keys, eligible, local, min_projects, Fraction(str(min_agreement))
    )
    recommended = sorted(priority, key=priority.get, reverse=True)
    if recommended:
        reason = "similar_projects"
    elif not inspected:
        reason = "no_history"
    elif not eligible:
        reasons = {row["reason"] for row in inspected}
        reason = next(iter(reasons)) if len(reasons) == 1 else "no_similar_projects"
    else:
        reasons = {e["reason"] for e in evidence.values()}
        reason = next(
            r
            for r in (
                "local_failure",
                "conflicting_results",
                "insufficient_support",
                "poor_track_record",
                "no_shared_methods",
            )
            if r in reasons
        )
    return dict(
        cold=list(keys.values()),
        transfer=recommended + [n for n in keys.values() if n not in priority],
        evidence=evidence,
        minProjects=min_projects,
        applicability=dict(
            decision="reuse" if recommended else "explore",
            reason=reason,
            recommended=recommended,
            sources=inspected,
            minSimilarity=min_similarity,
            minAgreement=min_agreement,
            maxAgeDays=max_age_days,
        ),
    )


def _compare_projects(
    keys, sources, profile, target, context, min_similarity, max_age_days
):
    """Count a matching source project once, even if also passed in memory."""
    wanted = attributes(context)
    labels = {digest([SCHEMA, k]): k for k in context}
    now = today()
    inspected, seen, eligible, local = [], {}, [], {}
    for source in sources:
        origin = source["project"]
        summary = dict(similarity=None, matched=[], ageDays=None)
        if source["profile"] != profile:
            reason = "different_protocol_or_goal"
        elif source["schema"] != SCHEMA:
            reason = "missing_context"
        elif origin in seen:
            if seen[origin] != source:
                raise Problem("Use a single summary per source project and protocol.")
            continue
        else:
            seen[origin] = source
            old = source["context"]
            days = (now - date.fromisoformat(source["recordedOn"])).days
            matched = sorted(labels[k] for k, v in wanted.items() if old.get(k) == v)
            similarity = Fraction(len(matched), len(wanted.keys() | old.keys()))
            summary.update(similarity=float(similarity), matched=matched, ageDays=days)
            if days < 0:
                reason = "future_date"
            elif days > max_age_days:
                reason = "too_old"
            elif origin == target:
                # Never give our own runs a vote. A recent local failure is
                # stronger evidence than an endorsement from elsewhere.
                reason = "same_project"
                if similarity == 1:
                    local = source["votes"]
            elif similarity < min_similarity:
                reason = "dissimilar"
            elif keys.keys().isdisjoint(source["votes"]):
                reason = "no_shared_methods"
            else:
                reason = "eligible"
                eligible.append((similarity, source["votes"]))
        inspected.append(dict(summary, reason=reason))
    return inspected, eligible, local


def _rank_methods(keys, eligible, local, min_projects, min_agreement):
    """Only trusted positive evidence can move a local method forward."""
    evidence, priority = {}, {}
    for key, name in keys.items():
        votes = [(s, v[key]) for s, v in eligible if key in v]
        states = [vote for _, vote in votes]
        selected = states.count("selected")
        accepted = selected + states.count("accepted")
        rejected = states.count("rejected")
        projects = accepted + rejected
        # Partial gains do not count toward support or boost agreement.
        agreement = Fraction(accepted, len(votes)) if votes else None
        weight = sum(s * _WEIGHTS[vote] for s, vote in votes)
        if local.get(key) in ("neutral", "rejected"):
            reason = "local_failure"
        elif not votes:
            reason = "no_shared_methods"
        elif projects < min_projects:
            reason = "insufficient_support"
        elif not accepted:
            reason = "poor_track_record"
        elif agreement < min_agreement or weight <= 0:
            reason = "conflicting_results"
        else:
            reason = "similar_projects"
        trusted = reason == "similar_projects"
        item = dict(
            projects=projects,
            accepted=accepted,
            selected=selected,
            rejected=rejected,
            agreement=float(agreement) if votes else None,
            trusted=trusted,
            reason=reason,
        )
        if len(votes) > projects:
            item["neutral"] = len(votes) - projects
        evidence[name] = item
        if trusted:
            # Prefer closer evidence and larger samples. Break ties by
            # selection frequency, then by the original local order.
            priority[name] = (
                weight / (len(votes) + 2),
                Fraction(selected, len(votes) + 2),
            )
    return evidence, priority


class Schedule:
    """Stop following prior recommendations at the first local contradiction."""

    def __init__(self, plan, goal):
        self._goal = goal
        self._cold = plan["cold"]
        self._pending = iter(plan["transfer"])
        self._deferred = iter(())
        self._recommended = set(plan.get("applicability", {}).get("recommended", ()))
        self.fallback = None

    def next(self, *, allow_deferred=True):
        name = next(self._pending, None)
        if name is None and allow_deferred:
            return next(self._deferred, None)
        return name

    def observe(self, trial):
        name = trial["name"]
        if self.fallback or name not in self._recommended:
            return
        reasons = list(trial["reasons"])
        if (
            not reasons
            and self._goal.target is not None
            and not self._goal._met(trial["metrics"])
        ):
            reasons.append("Development target missed")
        if reasons:
            untried = set(self._pending)
            fresh, deferred = [], []
            for n in self._cold:
                if n in untried:
                    (deferred if n in self._recommended else fresh).append(n)
            self._pending = iter(fresh)
            self._deferred = iter(deferred)
            self.fallback = dict(
                method=name, reasons=reasons, remaining=fresh + deferred
            )
