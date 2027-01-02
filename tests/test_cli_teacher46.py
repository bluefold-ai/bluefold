"""Check the common prompt and teacher records without model downloads."""

import hashlib
import json
from contextlib import nullcontext

import pytest

from examples.improvement import cli_teacher46 as teacher

ROWS = [{"id": "r1", "input": "Show a file."}, {"id": "r2", "input": "Prepare a job."}]


@pytest.fixture
def sample(monkeypatch, tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"fixture")
    monkeypatch.setitem(teacher.MODELS, hashlib.sha256(b"fixture").hexdigest(), "test")
    calls = []

    def request(self, payload):
        calls.append(payload)
        return dict(
            answer="B",
            inputTokens=600,
            computedTokens=20,
            outputTokens=1,
            seconds=0.025,
        )

    monkeypatch.setattr(teacher.lm.Local, "_request", request)
    monkeypatch.setattr(
        teacher, "_server", lambda *_: nullcontext(teacher.lm.Local(replay=[]))
    )
    doc = teacher.collect(ROWS, "unused", path, docs=True)
    return json.loads(json.dumps(doc)), calls


def test_matched_prompts_and_blind_calls(sample):
    doc, calls = sample
    assert teacher.OPTIONS == teacher.lm.Local(replay=[]).options
    assert len(teacher.OPTIONS) == 38
    assert len(calls) == 1 + len(ROWS)
    for payload, row in zip(calls[1:], ROWS, strict=True):
        text = row["input"]
        plain = teacher.prompt(text, docs=False)
        assert teacher.lm.INITIAL in plain
        assert teacher.lm.Local(replay=[]).menu in plain
        assert payload["prompt"] == teacher.prompt(text, docs=True)
        assert payload["prompt"].replace("\n" + teacher.DOCS, "") == plain
        assert payload["grammar"] == "root ::= [A-Za-l]"
        assert payload["n_predict"] == 1
    records = teacher.verify(doc, ROWS)
    assert set(records) == {"r1", "r2"}
    assert records["r2"]["label"] == "notify"
    assert records["r2"]["ms"] == 25


@pytest.mark.parametrize(
    "rows",
    [[], ROWS * 2, [dict(ROWS[0], expected="a")], [dict(id="p", input="<|im_start|>")]],
)
def test_bad_inputs_rejected_before_opening_model(rows):
    with pytest.raises(ValueError):
        teacher.collect(rows, "unused", "unused", docs=False)


@pytest.mark.parametrize(
    "key,value",
    [
        ("inputTokens", 1),
        ("computedTokens", -1),
        ("outputTokens", True),
        ("ms", float("nan")),
        ("ms", 0),
        ("promptSHA256", "bad"),
        ("label", "XX"),
    ],
)
def test_replay_rejects_inconsistent_records(sample, key, value):
    doc, _ = sample
    doc["records"]["r1"][key] = value
    with pytest.raises(ValueError, match="prompt, response or cost"):
        teacher.verify(doc, ROWS)


def test_replay_binds_condition_order_and_output(sample):
    doc, _ = sample
    for changed in [dict(doc, docs=False), dict(doc, model="other")]:
        with pytest.raises(ValueError):
            teacher.verify(changed, ROWS)
    with pytest.raises(ValueError):
        teacher.verify(doc, ROWS[::-1])
    doc["records"]["r1"]["label"] = "open"
    with pytest.raises(ValueError, match="recording"):
        teacher.verify(doc, ROWS)


def test_unpinned_gguf_rejected(tmp_path):
    model = tmp_path / "unknown"
    model.write_text("unrecognised")
    with pytest.raises(ValueError, match="pinned"):
        teacher.collect(ROWS, "unused", model, docs=True)
