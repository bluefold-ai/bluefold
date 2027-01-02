"""Repeated and interrupted attempts cannot resample a policy."""

import json

import pytest

from yoomi import workflow_validation as validation


def meta(n):
    return {k: f"{k}-{n}" for k in ("id", "family", "source", "workflow")}


def study(tmp_path):
    return dict(
        verify=lambda: dict(status="improved", winner={"policy": "locked"}),
        history=[meta(0)],
        panel=[meta(1), meta(2)],
        previous_inputs=[dict(id="id-0", input="Yesterday's setup")],
        requests=lambda: [
            dict(id="id-1", input="Open an experiment"),
            dict(id="id-2", input="Show the serving status"),
        ],
        predict=lambda rows, policy: [policy for row in rows],
        freeze="a" * 64,
        folder=tmp_path / "first",
        ledger=tmp_path / "shared.sqlite",
    )


def test_missing_winner_does_not_load_or_spend(tmp_path):
    args = study(tmp_path)
    args.update(
        verify=lambda: dict(status="undetermined", winner=None),
        requests=lambda: pytest.fail("Opened inputs"),
    )
    with pytest.raises(ValueError, match="sealed"):
        validation.submit(**args)
    assert not args["ledger"].exists()


@pytest.mark.parametrize("field", ["family", "source", "workflow", "id"])
def test_workflow_audit_refuses_reuse_before_reservation(tmp_path, field):
    args = study(tmp_path)
    args["panel"][1][field] = meta(0)[field].upper()
    assert validation.audit(args["history"], args["panel"])["overlaps"][field] == 1
    with pytest.raises(ValueError, match="Repeated"):
        validation.submit(**args)
    assert not args["ledger"].exists()


def test_ledger_rejects_permuted_renamed_and_subset_reuse(tmp_path):
    args = study(tmp_path)
    validation.submit(**args)
    args.update(
        folder=tmp_path / "another",
        freeze="b" * 64,
        requests=lambda: pytest.fail("Reopened panel"),
    )
    for panel in ([meta(2), meta(1)], [dict(meta(3), workflow=meta(1)["workflow"])]):
        with pytest.raises(ValueError, match="spent"):
            validation.submit(**dict(args, panel=panel))


def test_only_saved_submission_can_be_resumed(tmp_path):
    args = study(tmp_path)
    orig = validation.submit(**args)
    assert orig["document"] == ["locked", "locked"]

    def resume():
        return validation.resume(args["ledger"], args["folder"], args["freeze"])

    assert resume() == orig
    orig["document"][0] = "another"
    (args["folder"] / "blind.json").write_text(json.dumps(orig))
    with pytest.raises(ValueError, match="changed"):
        resume()


def test_interruption_spends_panel_even_without_predictions(tmp_path):
    def error(*args):
        raise RuntimeError("interrupted")

    args = study(tmp_path)
    with pytest.raises(RuntimeError):
        validation.submit(**dict(args, predict=error))
    with pytest.raises(ValueError, match="spent"):
        validation.submit(**args)


def test_near_duplicate_and_extra_labels_rejected_before_inference(tmp_path):
    args = study(tmp_path)
    args["predict"] = lambda *_: pytest.fail("ran predictor")
    args["previous_inputs"] = [dict(id="old", input="the serving status show now")]
    with pytest.raises(ValueError, match="Near-duplicate"):
        validation.submit(**args)
    args = study(tmp_path / "second")
    rows = args["requests"]()
    rows[0]["expected"] = "private"
    with pytest.raises(ValueError, match="unlabeled"):
        validation.submit(**dict(args, requests=lambda: rows))
