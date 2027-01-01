"""Preflight audits use only training and development aggregates."""

import json
from operator import eq

import pytest

from bluefold.engine import Problem
from yoomi.evaluation_audit import audit, check_grader


def case(text, label):
    return {"input": text, "expected": label}


def test_blind_spots_are_directional_and_no_raw_data_leaves_audit():
    training = [case("Sensitive text", "class-A"), case("Other", "class-B")]
    development = [
        dict(case(" SENSITIVE, text!", "class-A"), id="hidden", required=True),
        case("Sensitive  text", "class-A"),
        case("New", "class-b"),
    ]
    report = audit(iter(training), iter(development))
    assert report["trainingClasses"] == report["developmentClasses"] == 2
    assert report["missingClasses"] == report["unseenClasses"] == 1
    assert report["minSupport"] == 0
    assert report["overlap"] == 1
    assert len(report["warnings"]) == 3
    serialized = json.dumps(report).casefold()
    assert all(s not in serialized for s in ("sensitive", "class-", "hidden"))


def test_minimum_support_and_whole_label_mentions_count_rows():
    training = [case("replay", "play"), case("C++?", "C++")]
    development = [
        case("PLAY play", "play"),
        case("Turn on", "play"),
        case("C++17", "C++"),
        case("Compile C++", "C++"),
        case("language", "C++"),
    ]
    report = audit(training, development)
    assert report["trainingLabelMentions"] == 1
    assert report["developmentLabelMentions"] == 2
    assert report["minSupport"] == 2
    assert report["warnings"] == []


def test_custom_json_checks_only_plain_text_and_keeps_symbol_inputs_distinct():
    training = [case({"question": "hello"}, [0]), case("ＦＯＯ!", {}), case("+", True)]
    development = [case(["hello"], {}), case("foo", 1), case("?", False)]
    result = audit(training, development, classification=False)
    assert result["overlap"] == 1
    assert len(result["warnings"]) == 1
    assert all(
        value is None for k, value in result.items() if k not in {"overlap", "warnings"}
    )


@pytest.mark.parametrize("bad", [None, {}, case({}, "a"), case("x", [])])
def test_invalid_audit_input_raises_problem(bad):
    with pytest.raises(Problem):
        audit([bad], [])


GOOD = (["private"], ["private"], True)
BAD = (["wrong"], ["private"], False)


@pytest.mark.parametrize(
    ("rows", "status", "mismatches"),
    [
        ([], "unverified", 0),
        ([GOOD], "unverified", 0),
        ([BAD, BAD], "unverified", 0),
        ([GOOD, BAD], "passed", 0),
        ([(*GOOD[:2], False)], "failed", 1),
        ([(*GOOD[:2], False), (*BAD[:2], True)], "failed", 2),
    ],
)
def test_grader_requires_both_control_types_and_never_exposes_answers(
    rows, status, mismatches
):
    report = check_grader(eq, iter(rows))
    assert report["status"] == status
    assert report["mismatches"] == mismatches
    assert report["total"] == len(rows)
    assert report["reason"] and "private" not in json.dumps(report)


@pytest.mark.parametrize("bad", [None, "", {}, [None], [("a", "a")], [("x", "x", 1)]])
def test_malformed_controls_are_checked_before_running_grader(bad):
    with pytest.raises(Problem):
        check_grader(lambda *_: pytest.fail("unexpected call"), bad)


def test_grader_checks_isolate_mutable_inputs_and_refuse_invalid_verdicts():
    def change(prediction, expected):
        prediction.clear()
        expected.clear()
        return True

    controls = [(["secret"], ["private"], True)]
    assert check_grader(change, controls)["mismatches"] == 0
    assert controls == [(["secret"], ["private"], True)]
    with pytest.raises(Problem, match="boolean"):
        check_grader(lambda *_: 1, controls)
    with pytest.raises(Problem, match="callable"):
        check_grader(None, controls)
    with pytest.raises(Problem) as exc:
        check_grader(lambda a, b: int(a[0]), controls)
    assert "secret" not in str(exc.value)
