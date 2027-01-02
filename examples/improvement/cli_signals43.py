"""Measure frozen CLI decisions independently of the policy being evaluated.

In full collection the primary and specialist run once per request and Qwen
answers disagreements. Restricted collection runs only the permitted branches.
Review times reflect a warm shared menu prefix. Token charges include the full
input and one output, independent of prefix caching. Recorded signals permit
offline policy replay, not remeasurement of the primary or specialist.
"""

import hashlib
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from yoomi import semantic_training

from . import cli_benchmark as benchmark
from . import cli_reflector as lm
from . import cli_review_trial as review
from . import cli_semantic

_RECORDED = object()
_WARMUP = "Choose one letter."
_FIELDS = {
    "primary",
    "specialist",
    "reviewer",
    "pairs",
    "primaryMs",
    "specialistMs",
    "reviewerMs",
    "tokens",
}


def _digest(data):
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _inputs(requests):
    if not isinstance(requests, list) or not requests:
        raise ValueError("Supply a nonempty list of CLI requests.")
    seen = set()
    for row in requests:
        if (
            not isinstance(row, dict)
            or row.keys() != {"id", "input"}
            or not all(isinstance(x, str) and x.strip() for x in row.values())
            or row["id"] in seen
            or "<|" in row["input"]
        ):
            raise ValueError("Use unique request IDs and plain inputs without labels.")
        seen.add(row["id"])


def _identity(requests):
    return dict(
        requestsSHA256=_digest(requests),
        protocolSHA256=hashlib.sha256(
            (benchmark._DATA / "protocol.json").read_bytes()
        ).hexdigest(),
        modelSHA256=review.MODEL,
        instructionSHA256=lm._hash(lm.INITIAL),
        menuSHA256=lm._hash(lm.Local(replay=[]).menu),
        context=lm.CONTEXT,
    )


def _allowed(rules):
    """None collects all opinions. An empty rule list runs only the primary."""
    if rules is None:
        return None
    if not isinstance(rules, list):
        raise ValueError("Supply a list of local routing rules.")
    labels = set(lm.Local(replay=[]).options.values())
    table = {}
    for rule in rules:
        if (
            not isinstance(rule, dict)
            or rule.keys() != {"primary", "specialist", "action"}
            or not all(isinstance(v, str) for v in rule.values())
            or rule["primary"] not in labels
            or rule["specialist"] not in labels
            or rule["primary"] == rule["specialist"]
            or rule["action"] not in ("specialist", "reviewer")
        ):
            raise ValueError("Expected distinct known commands and a permitted action.")
        choices = table.setdefault(rule["primary"], {})
        if rule["specialist"] in choices:
            raise ValueError("Duplicate local routing rule.")
        choices[rule["specialist"]] = rule["action"]
    return table


def _measure(requests, root, encoder, reranker, table):
    data, protocol, history, _ = benchmark._load(root)
    models, _ = benchmark._models(data, root, encoder, reranker, protocol)
    benchmark._verify(history["development"][:12], *models[:2])
    # Calling the P31 cascade for a second opinion can run the primary twice.
    # Only the standalone specialist's nearest-class decision is required here.
    enc = cli_semantic.Encoder(encoder)
    weights, labels = cli_semantic._load(enc, root / "p31")

    def specialist(text):
        scores = semantic_training.scores(enc, weights, [text])[0]
        return cli_semantic._top(scores, labels)["response"]

    specialist(data["training"][0]["input"])
    known = {
        row["input"]: (row["baseline"], row["baselinePairs"], row["specialist"])
        for split in history.values()
        for row in split
    }
    signals = {}
    for i, row in enumerate(requests, 1):
        text = row["input"]
        primary, primary_ms = cli_semantic._time(models[0], text)
        choice, pairs = primary["response"], primary["cost"]
        use_expert = table is None or choice in table
        expert, expert_ms = (
            cli_semantic._time(specialist, text) if use_expert else (choice, 0.0)
        )
        if text in known and (
            known[text][:2] != (choice, pairs)
            or (use_expert and known[text][2] != expert)
        ):
            raise ValueError("A measured decision differs from the frozen P31 archive.")
        signals[row["id"]] = dict(
            primary=choice,
            specialist=expert,
            reviewer=choice,
            pairs=pairs,
            primaryMs=primary_ms,
            specialistMs=expert_ms,
            reviewerMs=0.0,
            tokens=0,
        )
        if i % 200 == 0:
            print(
                f"Measured {i}/{len(requests)} local routes",
                file=sys.stderr,
                flush=True,
            )
    return signals


def _opinion(client, text):
    (answer,) = client.predict(lm.INITIAL, [text])
    call = client.calls[-1]
    return dict(
        reviewer=answer,
        reviewerMs=1000 * call["seconds"],
        tokens=call["inputTokens"] + call["outputTokens"],
    )


def collect(
    requests: list[dict],
    *,
    root: Path,
    encoder: Path,
    reranker: Path,
    server: Path,
    model: Path,
    rules=None,
):
    """Collect blind predictions, excluding warmup and setup from per-request time."""
    _inputs(requests)
    rules = deepcopy(rules)
    table = _allowed(rules)
    start = perf_counter()
    signals = _measure(requests, root, encoder, reranker, table)
    records, warmup = [], []
    disputed = [r for r in requests if _review(signals[r["id"]], table)]
    if disputed:
        with review.local_server(server, model, lm.CONTEXT) as endpoint:
            warm = lm.Local(endpoint)
            warm.predict(lm.INITIAL, [_WARMUP])
            warmup = warm.calls
            client = lm.Local(endpoint)
            for i, row in enumerate(disputed, 1):
                signals[row["id"]].update(_opinion(client, row["input"]))
                if i % 100 == 0:
                    print(
                        f"Reviewed {i}/{len(disputed)} disagreements",
                        file=sys.stderr,
                        flush=True,
                    )
            records = client.calls
    metadata = dict(
        identity=_identity(requests),
        rules=rules,
        warmup=warmup,
        elapsedSeconds=perf_counter() - start,
    )
    document = dict(signals=signals, records=records, metadata=metadata)
    document["digest"] = _digest(document)
    verify(requests, document, rules=rules)
    return document


def _review(signal, table):
    primary, specialist = signal["primary"], signal["specialist"]
    return primary != specialist and (
        table is None or table.get(primary, {}).get(specialist) == "reviewer"
    )


def _time(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def _records(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected local model records.")
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.keys()
            != {
                "answer",
                "inputTokens",
                "computedTokens",
                "outputTokens",
                "seconds",
                "teacher",
                "digest",
            }
            or row["teacher"] is not False
            or any(
                type(row[k]) is not int
                for k in ("inputTokens", "computedTokens", "outputTokens")
            )
            or not _time(row["seconds"])
        ):
            raise ValueError("Unexpected reviewer record.")
    return lm.Local(replay=rows)


def verify(requests, document, *, rules=_RECORDED):
    """Check input order, archived measurements and exact reviewer replay offline."""
    _inputs(requests)
    if (
        not isinstance(document, dict)
        or document.keys() != {"signals", "records", "metadata", "digest"}
        or _digest({k: v for k, v in document.items() if k != "digest"})
        != document["digest"]
    ):
        raise ValueError("Changed CLI signal document.")
    signals, meta = document["signals"], document["metadata"]
    if (
        not isinstance(signals, dict)
        or signals.keys() != {r["id"] for r in requests}
        or not isinstance(meta, dict)
        or meta.keys() != {"identity", "rules", "warmup", "elapsedSeconds"}
        or (rules is not _RECORDED and meta["rules"] != rules)
        or meta["identity"] != _identity(requests)
        or not _time(meta["elapsedSeconds"])
    ):
        raise ValueError("Changed CLI requests, model contract or signal IDs.")
    table = _allowed(meta["rules"])
    client = _records(document["records"])
    warm = _records(meta["warmup"])
    if document["records"]:
        warm.predict(lm.INITIAL, [_WARMUP])
    warm.cost()
    labels = set(client.options.values())
    for row in requests:
        signal = signals[row["id"]]
        if (
            not isinstance(signal, dict)
            or signal.keys() != _FIELDS
            or any(
                not isinstance(signal[k], str) or signal[k] not in labels
                for k in ("primary", "specialist", "reviewer")
            )
            or any(
                not _time(signal[k])
                for k in ("primaryMs", "specialistMs", "reviewerMs")
            )
            or type(signal["pairs"]) is not int
            or not 0 <= signal["pairs"] <= len(labels)
            or type(signal["tokens"]) is not int
        ):
            raise ValueError("Expected measured CLI decisions and valid costs.")
        use_expert = table is None or signal["primary"] in table
        if (signal["specialistMs"] > 0) != use_expert or (
            not use_expert and signal["primary"] != signal["specialist"]
        ):
            raise ValueError("Specialist use does not match the frozen rules.")
        expected = (
            _opinion(client, row["input"])
            if _review(signal, table)
            else dict(reviewer=signal["primary"], reviewerMs=0.0, tokens=0)
        )
        if any(signal[k] != v for k, v in expected.items()):
            raise ValueError("Reviewer decision or cost does not match the recording.")
    client.cost()
    return signals
