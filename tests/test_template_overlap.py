"""Keep the browser template audit in sync with the bundled training and test splits."""

import json
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = runpy.run_path(str(ROOT / "examples/template-overlap/audit.py"))


def test_template_overlap_sample(capsys):
    AUDIT["main"]([])
    assert capsys.readouterr().out.splitlines() == [
        "Training rows 220 · distinct templates 20",
        "Test rows 40 · distinct templates 17",
        "Exact matches 0/40",
        "Template matches 40/40",
    ]
    folder = AUDIT["SAMPLES"]
    expected = AUDIT["fixture"](AUDIT["bundled_items"](), AUDIT["rows"](folder / "train.jsonl"),
                                AUDIT["rows"](folder / "test.jsonl"))
    assert AUDIT["FIXTURE"].read_text(encoding="utf-8") == expected


def test_prompts_can_hold_line_separators(tmp_path):
    rows = [dict(prompt="one \u2028 two \u2029 three \u0085 four"), dict(prompt="five")]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert AUDIT["rows"](tmp_path / "rows.jsonl") == rows


@pytest.mark.skipif(not shutil.which("node"), reason="Browser masking runs in JavaScript")
def test_browser_matches_template_audit():
    script = """
        global.window = {}
        require("./sample.js")
        require("./audit.js")
        console.log(JSON.stringify(window.bluefoldTemplateAudit))
    """
    report = json.loads(subprocess.check_output(["node", "-e", script], cwd=AUDIT["FIXTURE"].parent, timeout=10))
    assert (report["exactCount"], report["templateCount"], report["patternCount"]) == (0, 40, 17)
    for split in ("train", "test"):
        rows = AUDIT["rows"](AUDIT["SAMPLES"] / f"{split}.jsonl")
        masks = AUDIT["templates"](rows, AUDIT["bundled_items"](), split)
        for row, mask, item in zip(rows, masks, report[split], strict=True):
            assert item["before"] + item["product"] + item["after"] == row["prompt"]
            assert item["pattern"] == "{item}".join(mask)
    for item in report["test"]:
        assert not item["exact"]
        assert item["rows"] == [i for i, row in enumerate(report["train"]) if row["pattern"] == item["pattern"]]


def test_template_overlap_counts_test_rows(tmp_path, capsys):
    (tmp_path / "items.txt").write_text("the lamp\nthe mug\nthe kettle\n", encoding="utf-8")
    for name, prompts in (
        ("train", ["Refund the lamp.", "Refund the mug."]),
        ("test", ["Refund the mug.", "Refund the kettle.", "Can I return the lamp?"]),
    ):
        rows = "".join(json.dumps({"prompt": prompt}) + "\n" for prompt in prompts)
        (tmp_path / f"{name}.jsonl").write_text(rows, encoding="utf-8")
    AUDIT["main"](["--data", str(tmp_path)])
    assert capsys.readouterr().out.endswith("Exact matches 1/3\nTemplate matches 2/3\n")


@pytest.mark.parametrize("prompt", ["Refund it.", "A lamp or a mug?", "A lamp for a lamp."])
def test_template_overlap_needs_one_slot(prompt):
    with pytest.raises(ValueError, match="Test row 1"):
        list(AUDIT["templates"]([{"prompt": prompt}], ["lamp", "mug"], "Test"))
