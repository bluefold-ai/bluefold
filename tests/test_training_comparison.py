"""Local comparisons with synthetic job outputs in the native answer format."""

import json
import shutil
import subprocess

import pytest

from bluefold.engine import Problem, answers, job
from bluefold.engine.files import digest, read_lines, write_json
from bluefold.engine.project import Project
from bluefold.training_comparison import training_comparison as compare
from bluefold.training_comparison import training_comparison_case as case

from .conftest import write
from .engine.test_older_cards import away, back, elsewhere, made  # noqa: F401 - fixtures

ONE, TWO = "run-0001", "run-0002"


def finish(p, run, matches=(0, 1), *, capped=(), split=False, loss=1.3, step=10):
    folder = p.folder(run)
    (folder / "out").mkdir()
    (folder / "out/adapter_model.safetensors").write_text(f"trained {run}")
    adapter = job.adapter_sha(folder)
    created = p.made(run)
    status = dict(state="finished", endedBy="done", adapter=adapter, step=step, practiceLossBefore=2.0, practiceLossAfter=loss)
    with p.lock():
        p.add("ended", run, **status)
    write_json(folder / "status.json", status)
    write(folder / "metrics.jsonl", [dict(step=0, evalLoss=2.0), dict(step=step, evalLoss=loss)])
    spec = json.loads((folder / "job.json").read_text())
    rows = p.part(run, "practice")
    for base in (True, False):
        path = answers.file_of(p, run, "practice", base)
        model = f"{created['model']}@{created['revision'][:12]}" + ("" if base else f"+{adapter[:12]}")
        records = []
        size = 1 if split and base else created["settings"]["answersAtOnce"]
        for i, row in enumerate(rows):
            meta = dict(model=model, endpoint="local", temperature=0, maxTokens=created["settings"]["maxNewTokens"],
                        limitParameter="max_tokens", inputHash=digest(row.question), promptHash=digest(spec["systemPrompt"]))
            if created["settings"]["answersAtOnce"] > 1:
                ids = [r.id for r in rows[i // size * size:i // size * size + size]]
                meta["group"] = dict(key=digest(ids)[:12], size=len(ids))
            cut = i in capped and not base
            response = row.right if i in ((0, 2) if base else matches) else "private mistake"
            records.append(dict(id=row.id, response=response, meta=meta, inputTokens=7, capped=cut,
                                finishReason="length" if cut else "stop", thinking="private reasoning"))
        write(path, records if base else reversed(records))
        answers.keep(p, run, "practice", path, base)


@pytest.fixture
def pair(place, new):
    new("--system", "private prefix")
    project = Project(place)
    finish(project, ONE)
    return project


def test_practice_only_descriptive_pairs_and_single_case(pair, monkeypatch):
    def refuse(*a, **kw):
        pytest.fail("A comparison must stay local and never open held-out data")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(Project, "test", refuse)
    monkeypatch.setattr(Project, "use_test", refuse)
    monkeypatch.setattr(Project, "kept_back", refuse)
    before = pair.history.read_bytes()
    report = compare(".", ONE)
    assert report["comparable"] and not report["changes"] and not report["reasons"]
    assert report["practice"] == dict(total=30, paired=30, before=2, after=2, fixed=1, regressed=1, failing=27,
                                       retained=1, capped=0, unverified=0)
    assert report["loss"]["before"] == 2.0 and report["loss"]["after"] == 1.3
    assert report["responseCounts"] == {
        "reference": dict(distinct=1, mostFrequent=30, blank=0),
        "baseline": dict(distinct=2, mostFrequent=28, blank=0),
        "candidate": dict(distinct=2, mostFrequent=28, blank=0),
    }
    assert "regressions" in report["nextStep"]
    assert all(word not in json.dumps(report) for word in ("question 2", "private", "test question"))
    first = report["cases"][2]
    detail = case(".", ONE, report["stamp"], first["id"])
    assert detail == dict(**first, question="practice question 2", before="yes", after="private mistake", right="yes")
    with pytest.raises(Problem, match="Choose"):
        case(".", ONE, report["stamp"], "unknown")
    assert pair.history.read_bytes() == before


def test_cross_run_pairs_data_changes_and_stale_review(pair, place, new):
    write(place / "train.jsonl", [dict(prompt="another example", response="different")])
    new("--system", "private prefix", "--batch", 2)
    finish(pair, TWO, (0, 1, 2, 3), loss=0.9)
    report = compare(".", TWO, ONE)
    assert report["comparable"]
    assert {c["key"] for c in report["changes"]} == {"train", "batch"}
    assert report["practice"]["fixed"] == 2 and report["practice"]["regressed"] == 0
    assert report["loss"]["delta"] == pytest.approx(-0.4)
    first = report["cases"][0]["id"]
    with pytest.raises(Problem):
        compare(".", TWO, TWO)
    with pytest.raises(Problem):
        case(".", TWO, report["stamp"], first)
    clone = place.parent / "copy"
    shutil.copytree(place, clone)
    assert compare(clone, TWO, ONE)["stamp"] != report["stamp"]
    path = answers.file_of(pair, ONE, "practice")
    path.write_text(path.read_text().replace("private mistake", "different mistake"))
    with pytest.raises(Problem, match="changed"):
        case(".", TWO, report["stamp"], first, ONE)


@pytest.mark.parametrize("target", ["duplicate", "partial", "truncated", "score", "model", "inputHash", "promptHash",
                                    "missing", "adapter", "template", "data", "status", "unknown"])
def test_unverified_evidence_cannot_support_a_comparison(pair, target):
    path = answers.file_of(pair, ONE, "practice")
    folder = pair.folder(ONE)
    rows = read_lines(path)
    if target == "duplicate":
        rows[-1] = rows[0]
    elif target == "partial":
        rows.pop()
    elif target == "score":
        rows[0]["response"] = "yes"
    elif target in ("model", "inputHash", "promptHash"):
        rows[0]["meta"][target] = "from another run"
    elif target == "unknown":
        rows[0].pop("meta")
    elif target == "template":
        (folder / "chat_template.jinja").write_text("edited")
    elif target == "status":
        write_json(folder / "status.json", dict(state="failed"))
    elif target == "data":
        (pair.root / "data" / pair.made(ONE)["set"] / "practice.jsonl").write_text("")
    elif target == "adapter":
        (folder / "out/adapter_model.safetensors").write_text("another adapter")
    write(path, rows)
    if target == "truncated":
        with path.open("a") as f:
            f.write('{"id"')
    elif target == "missing":
        path.unlink()
    report = compare(".", ONE)
    assert not report["comparable"] and report["reasons"] and not report["cases"]
    assert report["practice"]["before"] is None and report["practice"]["paired"] == 0
    assert report["practice"]["unverified"] == report["practice"]["total"]
    assert "responseCounts" not in report


@pytest.mark.parametrize("setting", ["system", "template", "practice", "maxNewTokens", "model", "revision"])
def test_different_measurement_blocks_pair(pair, place, new, setting):
    args = ["--system", "private prefix"]
    if setting == "system":
        args[-1] = "changed prompt"
    elif setting == "template":
        (place / "other.jinja").write_text("A different template")
        args += ["--chat-template", "other.jinja"]
    elif setting == "practice":
        write(place / "practice.jsonl", [dict(prompt="other question", response="yes")])
    elif setting == "model":
        args += ["--model", "another/model"]
    elif setting == "revision":
        # Keep the short prefix written to the native answer file identical.
        args += ["--revision", "a" * 12 + "b" * 28]
    else:
        args += ["--max-new-tokens", 30]
    new(*args)
    finish(pair, TWO)
    report = compare(".", TWO, ONE)
    assert not report["comparable"] and not report["cases"] and report["reasons"]
    assert setting in [choice["key"] for choice in report["changes"]]
    assert bool(report["loss"]) == (setting == "maxNewTokens")
    assert "changed prompt" not in json.dumps(report)


def test_capped_and_group_mismatches_excluded(place, new):
    p = Project(place)
    new()
    finish(p, ONE, capped=(1,))
    first = compare(".", ONE)
    assert not first["comparable"] and first["practice"]["capped"] == 1 and first["practice"]["paired"] == 29
    assert first["responseCounts"]["reference"]["mostFrequent"] == 29
    assert first["responseCounts"]["baseline"]["mostFrequent"] == 27
    assert first["practice"]["fixed"] == 0 and first["practice"]["after"] == 1
    assert case(".", ONE, first["stamp"], first["cases"][1]["id"])["outcome"] == "capped"
    new()
    finish(p, TWO, split=True)
    second = compare(".", TWO)
    assert not second["comparable"] and second["practice"]["unverified"] == 30


def test_small_samples_and_inconsistent_metrics_are_descriptive(place, new):
    p = Project(place)
    write(place / "practice.jsonl", [dict(prompt="one prompt", response="yes")])
    new()
    assert not compare(".", ONE)["comparable"]
    finish(p, ONE)
    write(p.folder(ONE) / "metrics.jsonl", [dict(step=0, evalLoss=3.8)])
    report = compare(".", ONE)
    assert report["loss"] is None and not report["comparable"] and report["practice"]["paired"] == 1


def test_held_out_release_invalidates_review_but_keeps_practice(pair):
    first = compare(".", ONE)
    with pair.lock():
        pair.add("test used", ONE, how="released", questions=["never display this"])
    second = compare(".", ONE)
    assert first["stamp"] != second["stamp"] and not second["comparable"]
    assert second["practice"] == first["practice"] and "never display this" not in json.dumps(second)
    assert "held-out" in second["reasons"][0]


@pytest.mark.parametrize("method", ["sft", "dpo"])
def test_native_answer_script_with_stand_in_models(place, made, elsewhere, method):  # noqa: F811
    folder = away(made(method), place)
    assert elsewhere(folder)[0] == 0
    assert elsewhere(folder, "answer", "practice", "--base")[0] == 0
    run = back(folder, place)[0]["run"]
    project = Project("p")
    answers.keep(project, run, "practice", answers.file_of(project, run, "practice", True), True)
    report = compare("p", run)
    assert report["comparable"], report["reasons"]
    assert report["practice"]["retained"] == 30


def test_swap_in_a_valid_dataset_from_another_run(pair, place, new):
    write(place / "train.jsonl", [dict(prompt=f"other {i}", response="yes") for i in range(40)])
    new("--system", "private prefix")
    events = pair.events()
    events[0]["set"] = pair.made(TWO)["set"]
    write(pair.history, events)
    assert not compare(".", ONE)["comparable"]


def test_reject_linked_answers_even_when_content_matches(pair, place):
    path = answers.file_of(pair, ONE, "practice")
    external = place / "elsewhere"
    path.rename(external)
    path.symlink_to(external)
    report = compare(".", ONE)
    assert not report["comparable"] and not report["cases"]


def test_fingerprint_detects_an_edit_even_when_match_count_is_unchanged(pair):
    path = answers.file_of(pair, ONE, "practice")
    path.write_text(path.read_text().replace("private mistake", "edited mistake"))
    assert not compare(".", ONE)["comparable"]
    # The historical format can only check job identity, metadata and totals.
    events = pair.events()
    for event in events:
        event.pop("practiceSha", None)
    write(pair.history, events)
    assert compare(".", ONE)["comparable"]


def test_token_count_required_even_for_unbatched_legacy_runs(place, new):
    new("--answers-at-once", 1)
    p = Project(place)
    finish(p, ONE)
    events = p.events()
    for event in events:
        event.pop("practiceSha", None)
    write(p.history, events)
    for base in (False, True):
        path = answers.file_of(p, ONE, "practice", base)
        rows = read_lines(path)
        rows[0].pop("inputTokens")
        write(path, rows)
    assert not compare(".", ONE)["comparable"]


def test_sibling_release_blocks_advancing_without_opening_test_data(pair, new, monkeypatch):
    new("--system", "private prefix")
    finish(pair, TWO)
    first = compare(".", TWO)
    assert first["comparable"]
    pair.use_test(ONE, "released")
    monkeypatch.setattr(Project, "test", lambda *a: pytest.fail("No held-out reads"))
    report = compare(".", TWO)
    assert not report["comparable"] and report["practice"] == first["practice"]
    assert "Another run" in report["reasons"][0] and first["stamp"] != report["stamp"]


def test_repeated_prompts_cannot_inflate_practice_coverage(place, new):
    write(place / "practice.jsonl", [dict(id=str(i), prompt="one question", response="yes") for i in range(30)])
    new()
    finish(Project(place), ONE)
    report = compare(".", ONE)
    assert not report["comparable"] and report["practice"]["paired"] == 30
    assert "repeat" in report["reasons"][0]


@pytest.mark.parametrize("bad", [{"response": "no"}, {"rejected": "yes"}])
def test_ambiguous_legacy_dpo_reference_cannot_support_advancing(place, new, bad):
    for part in ("train", "practice"):
        rows = [dict(prompt=f"{part} {i}", chosen="yes", rejected="no") for i in range(30)]
        if part == "practice":
            rows[0].update(bad)
        write(place / f"{part}.jsonl", rows)
    new("--method", "dpo")
    finish(Project(place), ONE)
    report = compare(".", ONE)
    assert not report["comparable"] and not report["cases"]
