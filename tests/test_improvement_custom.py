import pytest

from examples.improvement import custom


@pytest.mark.parametrize(
    "limit,held_out,selected,hits",
    [
        (6, custom.small_check, "two-per-desk", 4),
        (9, custom.large_check, "three-per-desk", 6),
    ],
)
def test_work_limit_changes_choice_on_the_same_queries(
    monkeypatch, limit, held_out, selected, hits
):
    built = []
    fit = custom.fit

    def build(size):
        built.append(size)
        return fit(size)

    monkeypatch.setattr(custom, "fit", build)
    report = custom.experiment(limit, held_out)
    assert built == [1, 2, 3]  # No refit on validation.
    assert report["baseline"]["correct"] == 2
    assert [
        (t["metrics"]["correct"], t["metrics"]["maxComparisons"])
        for t in report["history"]
    ] == [(4, 6), (6, 9)]
    assert report["selected"] == selected and report["decision"] == "review"
    check = report["validation"]
    assert check["name"] == selected and not check["lost"]
    assert check["baseline"]["correct"] == 2
    assert check["metrics"]["correct"] == hits
    assert check["metrics"]["maxComparisons"] == limit


def test_no_feasible_index_leaves_validation_unused():
    def unexpected():
        pytest.fail("No candidate fits the work limit")

    report = custom.experiment(3, unexpected)
    assert report["decision"] == "keep_baseline"
    assert report["validation"] is None
    assert all("maxComparisons" in " ".join(t["reasons"]) for t in report["history"])
