"""Optional shortlists explain residual errors without changing the learned route."""

import pytest

from bluefold.engine import Problem
from yoomi import routing


def case(key, margin, fast="a", reranked="b", advantage=1):
    return dict(
        id=key,
        input="request " + key,
        expected="b",
        fast=fast,
        reranked=reranked,
        signals={"margin": margin},
        advantage=advantage,
        candidates=list(dict.fromkeys([fast, reranked])),
    )


def pair(prefix):
    return [case(prefix + "1", 0), case(prefix + "2", 1, "b", "a")]


def plain(rows):
    return [{k: v for k, v in r.items() if k != "candidates"} for r in rows]


@pytest.mark.parametrize("strategy", ["rules", "gain"])
def test_diagnosis_partitions_only_final_errors_and_never_changes_selection(strategy):
    rows = [
        case("fixed", 0),
        case("bypassed", 1),
        case("missing", 1, reranked="a"),
        case("bad-rank", 0, reranked="c") | {"candidates": ["a", "b", "c"]},
        case("bad-rank-bypass", 1, reranked="a") | {"candidates": ["b", "a"]},
        case("too-close", 0, advantage=0.25),
        case("protected", 0, fast="b", reranked="a", advantage=0.25),
        case("kept", 1, fast="b"),
    ]

    def run(include):
        return routing.run(
            include(pair("d")),
            strategy=strategy,
            verify=True,
            regression=lambda: plain(pair("r")),
            validation=lambda: include(rows),
        )

    report = run(lambda items: items)
    assert report["decision"] == "review"
    assert report["development"].pop("diagnosis") == dict(
        absent=[], skipped=[], rejected=[], ranking=[]
    )
    assert "diagnosis" not in report["regression"]
    assert report["validation"].pop("diagnosis") == dict(
        absent=["missing"],
        skipped=["bypassed"],
        rejected=["too-close"],
        ranking=["bad-rank", "bad-rank-bypass"],
    )
    assert report == run(plain)


def test_diagnosis_reports_a_missed_required_case_even_when_export_is_blocked():
    fresh = pair("v")
    fresh[1].update(fast="a", reranked="b", required=True)
    result = routing.run(plain(pair("d")), validation=lambda: fresh)
    assert result["decision"] == "blocked" and result["policy"] is None
    assert result["validation"]["diagnosis"]["skipped"] == ["v2"]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        "ab",
        ("a", "b"),
        ["a"],
        ["b"],
        ["a", "b", "a"],
        ["a", "b", " "],
        ["a", "b", 1],
        ["a", "b", []],
        ["a", "b", *map(str, range(255))],
    ],
)
def test_candidates_must_be_distinct_bounded_labels_including_both_predictions(bad):
    dev = pair("d")
    dev[0]["candidates"] = bad
    with pytest.raises(Problem):
        routing.run(dev)


@pytest.mark.parametrize("index", [0, 1])
def test_candidates_must_cover_the_whole_split_if_provided(index):
    fresh = pair("v")
    del fresh[index]["candidates"]
    with pytest.raises(Problem):
        routing.run(plain(pair("d")), validation=lambda: fresh)


def test_shortlist_length_limit_is_inclusive():
    dev = pair("d")
    dev[0]["candidates"].extend(map(str, range(254)))
    result = routing.run(dev, validation=lambda: pair("v"))
    assert result["decision"] == "review"
