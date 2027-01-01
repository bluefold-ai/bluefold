"""Optional GEPA per-instance parent selector for a controlled development trial.

Run with gepa==0.1.4 from https://pypi.org/project/gepa/0.1.4/ in an
isolated research environment. Refer to upstream tag v0.1.4, commit
8b0ce6cd99a234f6b74daf37558a2ac0ce18f975. This adapter calls GEPA's
state updates and ParetoCandidateSelector. The caller owns the common
proposer, admission rule, evaluation budget and final ranking. This is
a selector ablation and makes no claim about full gepa.optimize runs.
"""

import math
import random
from functools import cache
from importlib.metadata import PackageNotFoundError, version

VERSION = "0.1.4"


@cache
def require():
    """Check and load the optional dependency before starting timed trials."""
    try:
        installed = version("gepa")
    except PackageNotFoundError:
        installed = None
    if installed != VERSION:
        raise RuntimeError(f"Install gepa=={VERSION} to run the GEPA selector trial.")

    from gepa.core.state import GEPAState, ValsetEvaluation
    from gepa.strategies.candidate_selector import ParetoCandidateSelector

    return GEPAState, ValsetEvaluation, ParetoCandidateSelector


def choose(history, seed):
    """Return one parent index from ordered (policy, development scores) pairs.

    Pass a fresh integer seed for each draw. All candidates must have scores
    for exactly the same cases in the same order, higher is better. GEPA calls
    this frontier a validation set. It must never include acceptance results.
    """
    if not history:
        raise ValueError("Require at least one evaluated policy.")
    if type(seed) is not int:
        raise ValueError("Require a deterministic integer seed.")

    width = len(history[0][1])
    for _, scores in history:
        if not width or len(scores) != width or not all(map(math.isfinite, scores)):
            raise ValueError("Require equally sized, nonempty, finite score vectors.")

    state_type, evaluation_type, selector_type = require()

    def evaluation(scores):
        return evaluation_type(
            outputs_by_val_id={}, scores_by_val_id=dict(enumerate(scores))
        )

    first, scores = history[0]
    state = state_type(first, evaluation(scores), frontier_type="instance")
    for i, (policy, scores) in enumerate(history[1:], 1):
        # The selector consumes only scores and the frontier. Leave ancestry
        # empty rather than inventing a lineage for the imported candidates.
        state.update_state_with_new_program(
            parent_program_idx=[],
            new_program=policy,
            valset_evaluation=evaluation(scores),
            run_dir=None,
            num_metric_calls_by_discovery_of_new_program=i * width,
        )
    return selector_type(random.Random(seed)).select_candidate_idx(state)
