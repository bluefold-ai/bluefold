"""Budgeted text optimization with the optional upstream GEPA engine.

The host supplies trusted predictors and a reflector. Generated text is data.
Only training trajectories are sent to the reflector. Validation ranks the
candidates admitted by GEPA, so final assessment needs a separate dataset.
"""

import hashlib
import json
import random
import unicodedata
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

_VERSION = "0.1.4"


def _upstream():
    try:
        installed = version("gepa")
    except PackageNotFoundError:
        installed = None
    if installed != _VERSION:
        raise RuntimeError(f"Install gepa=={_VERSION} in the research environment.")
    import gepa

    return gepa


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _splits(training, validation):
    ids, inputs = set(), set()
    splits = []
    for split, rows in (("training", training), ("validation", validation)):
        if not isinstance(rows, list) or not rows:
            raise ValueError("Supply nonempty training and validation lists.")
        snapshot = []
        for row in rows:
            keys = ("id", "input", "expected")
            if not isinstance(row, dict) or not all(_text(row.get(k)) for k in keys):
                raise ValueError("Each row needs text id, input and expected fields.")
            key, text = _normalize(row["id"]), _normalize(row["input"])
            if key in ids or text in inputs:
                raise ValueError("Use distinct IDs and inputs throughout both splits.")
            ids.add(key)
            inputs.add(text)
            snapshot.append({"split": split, **{k: row[k] for k in keys}})
        splits.append(snapshot)
    return splits


class _Quiet:
    def log(self, message):
        pass


class _Adapter:
    propose_new_texts = None  # Upstream's native reflective mutation proposer.

    def __init__(self, predict, reflect, rounds, limit, seconds):
        self.predict = predict
        self.reflect = reflect
        self.rounds = rounds
        self.limit = limit
        self.seconds = seconds
        self.calls = self.reflections = 0
        self.batches = []
        self.failure = None
        self.start = perf_counter()

    def check(self):
        if self.failure is not None:
            raise self.failure
        elapsed = perf_counter() - self.start
        if elapsed >= self.seconds:
            raise TimeoutError("Exceeded the reflection wall time budget.")
        return elapsed

    def generate(self, prompt):
        self.check()
        if self.reflections >= self.rounds:
            raise RuntimeError("Exceeded the reflection call limit.")
        self.reflections += 1
        try:
            response = self.reflect(prompt)
            self.check()
            if not _text(response):
                raise ValueError("Return a nonempty text proposal.")
            return response
        except Exception as exc:
            # GEPA 0.1.4 catches proposal errors and retries. Never silently
            # charge an extra call or accept a partially completed run.
            self.failure = exc
            raise

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch

        self.check()
        text = candidate["instruction"]
        if not _text(text):
            raise ValueError("Empty candidate after GEPA parsing.")
        if self.calls + len(batch) > self.limit:
            raise RuntimeError("Exceeded the metric call limit.")
        self.calls += len(batch)
        predictions = self.predict(text, [r["input"] for r in batch])
        self.check()
        if (
            not isinstance(predictions, list)
            or len(predictions) != len(batch)
            or not all(_text(p) for p in predictions)
        ):
            raise ValueError("Return one text prediction for each input.")
        scores = [
            float(p == r["expected"]) for p, r in zip(predictions, batch, strict=True)
        ]
        traces = None
        # GEPA asks for traces even on some full validation batches.
        # Trust the split recorded at admission, never the capture flag.
        (split,) = {r["split"] for r in batch}
        if capture_traces and split == "training":
            traces = [
                dict(
                    input=r["input"],
                    expected=r["expected"],
                    prediction=p,
                    passed=bool(s),
                )
                for r, p, s in zip(batch, predictions, scores, strict=True)
            ]
        self.batches.append(
            dict(
                split=split,
                size=len(batch),
                passed=int(sum(scores)),
                idsSHA256=hashlib.sha256(
                    json.dumps([r["id"] for r in batch]).encode()
                ).hexdigest(),
                candidateSHA256=hashlib.sha256(text.encode()).hexdigest(),
            )
        )
        return EvaluationBatch(outputs=predictions, scores=scores, trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {"instruction": eval_batch.trajectories}


def optimize(
    initial: str,
    training: list[dict],
    validation: list[dict],
    *,
    evaluate: Callable[[str, list[str]], list[str]],
    reflect: Callable[[str], str],
    template: str,
    rounds: int,
    batch_size: int,
    seed: int,
    selection: str = "pareto",
    seconds: float = 600,
) -> dict:
    """Run one text mutation per round and rank by full validation exact match.

    The template must contain <curr_param> and <side_info>. The latter includes
    input, expected, prediction and passed for each training minibatch example.
    Reflect returns a new candidate as plain text. Evaluate sees only that text
    and the inputs. Each callback must enforce its own request timeout. Wall
    time is checked at callback boundaries and overruns invalidate the result.
    """
    if not _text(initial) or not callable(evaluate) or not callable(reflect):
        raise ValueError("Provide an initial text and two callable model functions.")
    if not _text(template) or not all(
        k in template for k in ("<curr_param>", "<side_info>")
    ):
        raise ValueError("Include <curr_param> and <side_info> in the template.")
    if selection not in ("pareto", "current_best") or type(seed) is not int:
        raise ValueError("Use pareto or current_best selection and an integer seed.")
    if (
        any(type(x) is not int or x < 1 for x in (rounds, batch_size))
        or type(seconds) not in (float, int)
        or not 0 < seconds < float("inf")
    ):
        raise ValueError("Use positive round, batch and wall time limits.")
    training, validation = _splits(training, validation)
    if batch_size > len(training):
        raise ValueError("The minibatch cannot exceed the training split.")

    gepa = _upstream()
    from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    from gepa.utils.stop_condition import MaxCandidateProposalsStopper

    limit = len(validation) + rounds * (2 * batch_size + len(validation))
    adapter = _Adapter(evaluate, reflect, rounds, limit, seconds)
    result = gepa.optimize(
        seed_candidate={"instruction": initial},
        trainset=training,
        valset=validation,
        adapter=adapter,
        reflection_lm=adapter.generate,
        reflection_prompt_template=template,
        candidate_selection_strategy=selection,
        # Keep the data order independent of the parent selector's RNG use.
        batch_sampler=EpochShuffledBatchSampler(batch_size, rng=random.Random(seed)),
        skip_perfect_score=False,
        acceptance_criterion="strict_improvement",
        val_evaluation_policy="full_eval",
        max_metric_calls=limit,
        stop_callbacks=MaxCandidateProposalsStopper(rounds),
        logger=_Quiet(),
        track_best_outputs=False,
        seed=seed,
        raise_on_exception=True,
    )
    elapsed = adapter.check()
    expected_calls = len(result.candidates) * len(validation) + 2 * rounds * batch_size
    if (
        adapter.calls != expected_calls
        or result.total_metric_calls != adapter.calls
        or adapter.reflections != rounds
    ):
        raise RuntimeError("GEPA returned incomplete or inconsistent trial accounting.")
    candidates = [c["instruction"] for c in result.candidates]
    return dict(
        best=candidates[result.best_idx],
        candidates=candidates,
        selected=result.best_idx,
        scores=result.val_aggregate_scores,
        parents=result.parents,
        calls=adapter.calls,
        maxCalls=limit,
        reflections=adapter.reflections,
        seconds=elapsed,
        batches=adapter.batches,
    )
