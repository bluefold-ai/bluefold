"""Check the single submission contract without fetching or executing models."""

from copy import deepcopy

import pytest

from examples.improvement import cli_check50 as study
from examples.improvement import cli_joint50 as joint
from examples.improvement import cli_training49 as train
from examples.improvement.cli_signals43 import _digest

ROWS = [dict(id="first", input="one"), dict(id="second", input="two")]
LABELS = train.student.LABELS


def _record():
    return dict(
        requests=_digest(ROWS),
        docs=False,
        records={r["id"]: dict(scores=list(range(len(LABELS))), ms=1.0) for r in ROWS},
    )


@pytest.mark.parametrize(
    "change", ["label", "missing", "time", "infinite", "context", "order", "width"]
)
def test_student_records_bind_order_context_time_and_scores(change):
    d = _record()
    original = train.check_record(d, ROWS, "plain")
    row = original["first"]
    assert train.top(**row) == dict(label=LABELS[-1], margin=1, ms=1)
    if change == "label":
        d["requests"] = _digest([dict(r, expected="leak") for r in ROWS])
    elif change == "missing":
        original.pop("second")
    elif change == "time":
        row["ms"] = True
    elif change == "infinite":
        row["scores"][0] = float("inf")
    elif change == "context":
        d["docs"] = True
    elif change == "order":
        d["requests"] = _digest(ROWS[::-1])
    else:
        row["scores"].pop()
    with pytest.raises(ValueError):
        train.check_record(d, ROWS, "plain")


def _panel():
    ref = {}
    for r, label in zip(ROWS, ["results", "compare"], strict=True):
        ref[r["id"]] = dict(
            group="reports",
            axis="goal",
            source="fixture",
            passed=True,
            expected=label,
            prediction=label,
            stage="passed",
            exitCode=0,
            expectedExit=0,
        )
    arms = study.cli_grade45.ARMS
    evidence = {n: deepcopy(ref) for n in (*arms, "reference")}
    for name in ("baseline", "previous"):
        evidence[name]["first"].update(
            prediction="compare", passed=False, stage="routing", exitCode=None
        )
    routes = {n: {k: r["prediction"] for k, r in evidence[n].items()} for n in arms}
    costs = {n: dict(totalMs=100) for n in arms}
    shadow = dict(
        base={k: dict(label="compare", ms=1) for k in ref},
        tuned={k: dict(label=v["expected"], ms=2) for k, v in ref.items()},
    )
    return routes, costs, shadow, evidence


def test_diagnostics_never_change_the_live_policy_or_its_cost():
    routes, costs, shadow, evidence = _panel()
    report = study._grade(routes, costs, shadow, evidence)
    assert report["decision"] == "improved"
    assert report["standalone"]["tuned"]["fixed"] == ["first"]
    assert report["standalone"]["tuned"]["complete"] == 1
    assert report["deployed"] is False
    costs["selected"]["totalMs"] = 111
    assert study._grade(routes, costs, shadow, evidence)["decision"] == "over_budget"
    evidence["reference"]["first"]["source"] = "different"
    with pytest.raises(ValueError):
        study._grade(routes, costs, shadow, evidence)


def test_do_not_consult_labels_or_replace_an_interrupted_submission(
    tmp_path, monkeypatch
):
    def sealed(folder):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(study, "_inputs", sealed)
    monkeypatch.setattr(joint, "verify", lambda *_: (dict(mode="baseline"), None))
    with pytest.raises(ValueError, match="sealed"):
        study.check(tmp_path, "abc", None)
    assert not (tmp_path / "acceptance.lock").exists()
    monkeypatch.setattr(joint, "verify", lambda *_: (dict(mode="selective"), None))
    with pytest.raises(RuntimeError, match="interrupted"):
        study.check(tmp_path, "abc", None)
    with pytest.raises(FileExistsError):
        study.check(tmp_path, "abc", None)


def test_new_prompt_and_margins_are_not_passed_to_the_student():
    primary = dict(first="results", second="compare")
    policy = dict(
        mode="selective", rules=[dict(source="results", target="compare", margin=2)]
    )
    assert study._active(ROWS, primary, policy) == [ROWS[0]]
    assert study._active(ROWS, primary, dict(mode="direct")) == ROWS
    assert train.inputs([dict(r, expected="sample", group="g") for r in ROWS]) == ROWS


def test_digest_is_checked_before_search_or_loading_weights(tmp_path):
    (tmp_path / "frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        joint.verify(tmp_path, "0" * 64)
