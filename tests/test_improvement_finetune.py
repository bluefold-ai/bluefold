import json
import subprocess
import sys

import pytest

from examples.improvement import finetune as ft


@pytest.mark.parametrize(
    "codes, path, baseline, expected",
    [
        (False, "results.json", 39, [(49, 21, 11, 283), (64, 28, 3, 287)]),
        (True, "control.json", 32, [(25, 7, 14, 160), (34, 23, 21, 160)]),
    ],
)
def test_six_live_fits_rescore_without_opening_reserved_data(
    codes, path, baseline, expected
):
    report = ft.replay(ft.HERE / path, codes)
    assert report["baseline"]["correct"] == baseline
    assert report["decision"] == "keep_baseline" and report["validation"] is None
    assert [
        (
            t["metrics"]["correct"],
            len(t["fixed"]),
            len(t["regressed"]),
            t["metrics"]["tokens"],
        )
        for t in report["history"]
    ] == expected
    for entry in report["history"]:
        assert not entry["accepted"]
        assert any("tokens" in reason for reason in entry["reasons"]) == (not codes)


def test_short_labels_decode_to_original_intents_and_do_not_retain_free_text():
    labels, prompt = ft.encoding(True)
    assert "C for a pending transfer" in prompt
    cases = [dict(id="a", response="TRANSFER"), dict(id="b", response="CARD")]
    answers = [
        dict(id="a", response=" C\n", capped=False, tokens=2),
        dict(id="b", response="Unexpected free text", capped=True, tokens=32),
    ]
    rows = ft.collect(cases, answers, labels)
    assert rows[0]["label"] == rows[0]["expected"] == "TRANSFER"
    assert rows[1]["label"] is None and "Unexpected" not in json.dumps(rows)
    with pytest.raises(ValueError, match="out of order"):
        ft.collect(cases, answers[::-1], labels)


def scores(part, correct):
    return [
        dict(
            id=f"{part}-{i:02}",
            expected=label,
            label=label if i <= correct else None,
            tokens=2,
            capped=False,
        )
        for i, label in enumerate(list(ft.LABELS.values()) * 20, 1)
    ]


def test_only_frozen_winner_reaches_validation_and_capped_answer_cannot_pass():
    calls = []

    def evaluate(part, steps):
        calls.append((part, steps))
        if part == "dev":
            return scores(part, {6: 30, 12: 40, 24: 37}[steps])
        rows = scores(part, 40 if steps == 6 else 48)
        rows[0]["capped"] = steps == 12
        return rows

    report = ft.search(evaluate)
    assert calls == [("dev", 6), ("dev", 12), ("dev", 24), ("test", 6), ("test", 12)]
    assert report["selected"] == "12" and report["decision"] == "blocked"
    assert report["validation"]["regressed"] == ["test-01"]


def test_perfect_development_stops_search_without_imposing_perfection_on_validation():
    def evaluate(part, steps):
        assert steps in {6, 12}
        return scores(part, 20 if steps == 6 else (80 if part == "dev" else 25))

    report = ft.search(evaluate)
    assert len(report["history"]) == 1 and report["decision"] == "review"


@pytest.mark.parametrize(
    "bad", ["duplicate", "capped", "tokens", "reference", "metadata", "report", "extra"]
)
def test_replay_rejects_invalid_pairs_and_stale_evidence(tmp_path, bad):
    data = json.loads((ft.HERE / "results.json").read_text())
    rows = data["evidence"]["dev-12"]
    if bad == "duplicate":
        rows[1]["id"] = rows[0]["id"]
    elif bad == "capped":
        rows[1]["capped"] = None
    elif bad == "tokens":
        rows[1]["tokens"] = True
    elif bad == "reference":
        other = next(r for r in rows if r["expected"] != rows[0]["expected"])
        rows[0]["expected"], other["expected"] = other["expected"], rows[0]["expected"]
    elif bad == "metadata":
        data["adapters"]["6"]["adapter"] = data["adapters"]["12"]["adapter"]
    elif bad == "report":
        data["report"]["decision"] = "review"
    else:
        data["evidence"]["test-24"] = []
    path = tmp_path / "recording.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ft.replay(path)


def test_offline_comparison_entrypoint():
    output = subprocess.check_output(
        [sys.executable, "-m", "examples.improvement", "--json"], timeout=20
    )
    assert {k: v["decision"] for k, v in json.loads(output).items()} == {
        "Orders": "review",
        "Tickets": "keep_baseline",
        "Tickets (short labels)": "keep_baseline",
        "Catalog": "review",
    }
