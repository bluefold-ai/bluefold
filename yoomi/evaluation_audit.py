"""Development coverage checks that return counts without examples or labels."""

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy

from bluefold.engine import Problem


def _profile(rows, classification):
    texts, labels, mentions = set(), Counter(), 0
    for row in rows:
        if not isinstance(row, dict) or "input" not in row or "expected" not in row:
            raise Problem("Supply input and expected in each audit row.")
        text, label = row["input"], row["expected"]
        if isinstance(text, str):
            folded = unicodedata.normalize("NFKC", text).casefold().strip()
            if folded:
                # Do not collapse different symbol-only inputs into the empty string.
                texts.add(re.sub(r"\W+", " ", folded).strip() or folded)
        if classification:
            if (
                not isinstance(label, str)
                or not label.strip()
                or not isinstance(text, str)
            ):
                raise Problem(
                    "Use text inputs and labels or disable classification checks."
                )
            pattern = rf"(?<!\w){re.escape(label)}(?!\w)"
            mentions += re.search(pattern, text, re.IGNORECASE) is not None
            labels[label] += 1
    return texts, labels, mentions


def audit(training, development, *, classification=True):
    """Check text overlap and optional label coverage before fitting a model.

    Class names match exactly. Label mentions count rows containing the whole
    label, ignoring case. A mention alone does not establish leakage. For
    custom JSON tasks only top-level text inputs participate in overlap.
    """
    if type(classification) is not bool:
        raise Problem("Choose whether to check classification labels.")
    inputs, train, train_mentions = _profile(training, classification)
    cases, dev, dev_mentions = _profile(development, classification)
    overlap = len(inputs & cases)
    missing = len(train.keys() - dev.keys())
    unseen = len(dev.keys() - train.keys())
    warnings = []
    if overlap:
        warnings.append(
            "Training and development share normalized text. Check for duplicates."
        )
    if missing:
        warnings.append(
            "Development omits some training labels. Add representative cases."
        )
    if unseen:
        warnings.append("Some development labels have no training examples.")
    return dict(
        trainingClasses=len(train) if classification else None,
        developmentClasses=len(dev) if classification else None,
        missingClasses=missing if classification else None,
        unseenClasses=unseen if classification else None,
        minSupport=min((dev[k] for k in train.keys() | dev.keys()), default=0)
        if classification
        else None,
        trainingLabelMentions=train_mentions if classification else None,
        developmentLabelMentions=dev_mentions if classification else None,
        overlap=overlap,
        warnings=warnings,
    )


def check_grader(check, controls):
    """Try known pass and fail controls without retaining their contents.

    Each independent control is (prediction, expected, should_pass). A pass
    here verifies just these controls, not the correctness of every label.
    """
    if not callable(check) or isinstance(controls, (str, bytes, Mapping)):
        raise Problem("Provide a callable grader and an iterable of controls.")
    try:
        rows = list(controls)
    except TypeError:
        raise Problem("Provide an iterable of grader controls.") from None
    if any(
        not isinstance(row, (tuple, list)) or len(row) != 3 or type(row[2]) is not bool
        for row in rows
    ):
        raise Problem(
            "Each control needs a prediction, a reference and a boolean verdict."
        )
    mismatches = 0
    for prediction, expected, should_pass in rows:
        try:
            actual = check(deepcopy(prediction), deepcopy(expected))
        except Exception:
            raise Problem("The grader could not evaluate a control.") from None
        if type(actual) is not bool:
            raise Problem("The grader must return a boolean for each control.")
        mismatches += actual != should_pass
    if mismatches:
        status, reason = (
            "failed",
            "The grader disagreed with one or more known verdicts.",
        )
    elif len({row[2] for row in rows}) < 2:
        status, reason = (
            "unverified",
            "Supply both known passing and known failing controls.",
        )
    else:
        status, reason = (
            "passed",
            "The grader matched all supplied passing and failing controls.",
        )
    return dict(status=status, total=len(rows), mismatches=mismatches, reason=reason)
