"""Sanity checks for repeated paired trials without external datasets."""

import json

import pytest

from examples.improvement.paired_trials import compare

np = pytest.importorskip("numpy")


def test_counts_are_per_seed_and_repeated_cases_do_not_narrow_interval():
    a = [
        [True, False, False, True],
        [True, False, True, True],
        [False, True, False, True],
    ]
    b = [
        [False, True, True, True],
        [True, False, False, True],
        [True, False, False, True],
    ]
    result = compare(a, b)
    assert (result["seeds"], result["total"], result["groups"]) == (3, 4, 4)
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 1)
    assert result["before"] == result["after"] == 7 / 3
    assert result["fixed"] == result["lost"] == 1
    assert result["delta"] == result["deltaPp"] == 0
    assert result["caseCi95Pp"] == [0, 0]  # each case has offsetting changes
    assert result["seedSdPp"] == pytest.approx(25)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_bootstrap_preserves_seed_pairing_and_case_multiplicity():
    a = [[True, True, False], [True, False, False]]
    b = [[False, True, True], [True, True, True]]
    report = compare(a, b, seed=0)
    assert report["delta"] == 1
    assert report["deltaPp"] == pytest.approx(100 / 3)
    assert report["fixed"] == 1.5 and report["lost"] == 0.5
    assert report["caseCi95Pp"] == compare(a * 12, b * 12, seed=0)["caseCi95Pp"]
    assert report["caseCi95Pp"] == pytest.approx([-50, 100])
    inverse = compare(b, a, seed=0)
    assert inverse["caseCi95Pp"] == pytest.approx([-100, 50])


def test_cluster_resampling_matches_explicit_expansion_with_unequal_group_sizes():
    labels = [0, 1, 1, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4]
    a = np.zeros((1, len(labels)), dtype=bool)
    b = np.array([[x in {0, 2} for x in labels]])
    draws = 2000
    result = compare(a, b, groups=labels, seed=19, draws=draws)
    assert result["groups"] == 5
    assert result["seedSdPp"] is None
    assert result["deltaPp"] == pytest.approx(100 * 2 / len(labels))
    expected = []
    for batch in np.random.default_rng(19).integers(5, size=(draws, 5)):
        indices = [i for group in batch for i, x in enumerate(labels) if x == group]
        expected.append(100 * b[0, indices].mean())
    assert result["caseCi95Pp"] == pytest.approx(np.quantile(expected, [0.025, 0.975]))
    all_one = compare(a, b, groups=["scenario"] * len(labels))
    assert all_one["caseCi95Pp"] == pytest.approx([100 * 2 / len(labels)] * 2)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [True],
        [[True, True]],
        [[True], [False]],
        [[1]],
        [[0.5]],
        [[None]],
        [["false"]],
    ],
)
def test_bad_matrix(bad):
    with pytest.raises(ValueError):
        compare([[False]], bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups="g"),
        dict(groups=[]),
        dict(groups=[""]),
        dict(groups=[None]),
        dict(groups=[True]),
        dict(groups=[1, 2]),
        dict(groups={1}),
        dict(groups=[{}]),
        dict(seed=-1),
        dict(seed=True),
        dict(draws=1),
        dict(draws=3.5),
    ],
)
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        compare([[True]], [[False]], **kwargs)


def test_incomplete_data_must_not_count_as_failures():
    with pytest.raises(ValueError):
        compare([[]], [[]])
    masked = np.ma.array([[False]], mask=True)
    with pytest.raises(ValueError):
        compare([[True]], masked)
