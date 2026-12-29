"""Unattended checks fail closed and keep unrelated files intact."""

import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from bluefold import api, cli, traces

ROW = dict(id="PRIVATE_CASE", prompt="PRIVATE_PROMPT", expected="yes", response="yes", durationMs=100)


@pytest.fixture
def files(place):
    for name in ("ref", "next"):
        Path(name).write_text(json.dumps(ROW), encoding="utf-8")
    return ["--baseline", "ref", "--candidate", "next"]


def run(capsys, code, args):
    assert cli.main(["regression", "--json", *args]) == code
    log = capsys.readouterr()
    assert not log.err and "PRIVATE" not in log.out
    assert json.loads(log.out)["exitCode"] == code


@pytest.mark.parametrize("flags", [
    ["--min-pass-rate", "100", "--min-pass-rate=0"], ["--baseline=PRIVATE"],
    ["--unknown-option", "PRIVATE_PATH"], ["--max-p95", "100"], ["--budget-usd"],
    ["--min-pass-rate", "-1"], ["--max-p95-ms", "nan"], ["--deadline-ms", "inf"],
    ["--stamp", "a" * 64], ["--plan-id", "PRIVATE_ID"], ["--budget-usd", "PRIVATE_VALUE"],
])
def test_bad_flags_fail_as_redacted_json(files, capsys, flags):
    run(capsys, 2, files + flags)


@pytest.mark.parametrize("policy", [
    "", "min_pas_rate=99", 'require_checks="true"', "deadline_ms=true", "budget_usd=-1",
    "min_pass_rate=101", "max_cost_per_pass=nan", 'bad = "PRIVATE"', "x=[" * 4000,
    "min_pass_rate = 80\nmin_pass_rate = 0", "require_checks=false\n" + "#" * 65536,
])
def test_bad_policy(files, capsys, policy):
    Path("PRIVATE.toml").write_text(policy, encoding="utf-8")
    run(capsys, 2, files + ["--policy", "PRIVATE.toml"])


@pytest.mark.parametrize("previous", [b"Yoomi", b"Bluefold", b"pomi", b"Loopomi"])
def test_invalid_input_replaces_green_reports(files, capsys, previous):
    args = [*files, "--markdown", "out/review.md", "--junit", "out/ci.xml"]
    run(capsys, 0, args)
    md, xml = Path("out/review.md"), Path("out/ci.xml")
    assert "PASSED" in md.read_text() and ET.parse(xml).getroot().get("errors") == "0"
    # A workflow can reuse the output files it generated before the rename.
    for path in (md, xml):
        data = path.read_bytes()
        assert b"Yoomi regression" in data
        path.write_bytes(data.replace(b"Yoomi regression", previous + b" regression"))
    Path("next").write_text("PRIVATE-invalid")
    run(capsys, 2, args)
    assert "INVALID" in md.read_text() and "PASSED" not in md.read_text()
    assert md.read_text().startswith("# Yoomi regression\n")
    assert ET.parse(xml).getroot().get("name") == "Yoomi regression"
    assert ET.parse(xml).getroot().get("errors") == "1"
    assert "PRIVATE" not in md.read_text() + xml.read_text()
    Path("next").write_text(json.dumps(ROW))
    run(capsys, 0, args)


def test_reports_do_not_overwrite_inputs_or_each_other(files, capsys):
    known = Path("ref").read_bytes()
    run(capsys, 2, files + ["--markdown", "ref"])
    run(capsys, 2, files + ["--markdown", "review", "--junit", "./review"])
    Path("review.md").write_text("# Yoomi regression guide\n", encoding="utf-8")
    run(capsys, 2, files + ["--markdown", "review.md"])
    assert Path("review.md").read_text() == "# Yoomi regression guide\n"
    run(capsys, 2, files + ["--markdown", "review", "--junit", "ref/bad"])
    assert not Path("review").exists() and Path("ref").read_bytes() == known
    assert {p.name for p in Path().glob(".tmp*")} == set()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires Unix file types")
def test_special_files_cannot_be_replaced(files, capsys):
    os.mkfifo("pipe")
    Path("link").symlink_to("ref")
    os.link("ref", "hard")
    for name in ("pipe", "link", "hard"):
        run(capsys, 2, files + ["--junit", name])
    assert Path("pipe").is_fifo() and Path("link").is_symlink() and Path("hard").samefile("ref")


@pytest.mark.parametrize("edit", [
    "json_set(record,'$.durationMs','PRIVATE_DURATION')", "json_remove(record,'$.expected')",
    "json_set(record,'$.durationMs',-100)",
])
def test_malformed_project_never_exports_non_numeric_metrics(place, capsys, edit):
    for version in ("a", "b"):
        api.import_agent_run(place, version, [ROW])
    with traces.store(place, writing=True) as db:
        db.execute("UPDATE traces SET record=" + edit)
    run(capsys, 2, ["--project", str(place), "--baseline", "a", "--candidate", "b"])
