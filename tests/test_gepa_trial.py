"""The optional comparator isolates upstream parent selection."""

import random
from copy import deepcopy

import pytest

from examples.improvement import gepa_trial


@pytest.mark.parametrize(
    "vectors",
    [[], [[]], [[1], [1, 1]], [[1], [float("nan")]], [[float("inf")]]],
)
def test_frontier_requires_complete_finite_development_vectors(vectors):
    with pytest.raises(ValueError):
        gepa_trial.choose([({"choice": "x"}, v) for v in vectors], 0)


def test_no_silent_substitute_for_the_pinned_selector(monkeypatch):
    monkeypatch.setattr(gepa_trial, "version", lambda name: "0.0.0")
    with pytest.raises(RuntimeError, match="gepa==0.1.4"):
        gepa_trial.require.__wrapped__()


def test_upstream_draws_from_complementary_parents_without_consuming_global_rng():
    pytest.importorskip("gepa")
    history = [
        ({"method": "general"}, [1, 1, 0]),
        ({"method": "specialist"}, [0, 0, 1]),
        ({"method": "dominated"}, [0, 1, 0]),
    ]
    before = deepcopy(history)
    rng = random.getstate()
    assert gepa_trial.choose(history[:1], 0) == 0
    draws = [gepa_trial.choose(history, i) for i in range(20)]
    assert set(draws) == {0, 1}
    assert draws == [gepa_trial.choose(history, i) for i in range(20)]
    assert before == history and rng == random.getstate()


def test_real_selector_receives_upstream_per_instance_fronts(monkeypatch):
    pytest.importorskip("gepa")
    from gepa.strategies.candidate_selector import ParetoCandidateSelector

    calls = []
    original = ParetoCandidateSelector.select_candidate_idx

    def observe(self, state):
        calls.append(state.get_pareto_front_mapping())
        return original(self, state)

    monkeypatch.setattr(ParetoCandidateSelector, "select_candidate_idx", observe)
    history = [
        ({"method": "a"}, [0.3, 0.9, 0.5]),
        ({"method": "b"}, [0.5, 0.9, 0.0]),
    ]
    assert gepa_trial.choose(history, seed=7) in {0, 1}
    assert calls == [{0: {1}, 1: {0, 1}, 2: {0}}]
