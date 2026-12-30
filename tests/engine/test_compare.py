"""Comparing two results. The files in tests/results were written by the real tools, with made-up models."""

import csv
import json
import random
import re
import zipfile
from pathlib import Path

import pytest

from bluefold.engine import Problem, api, cli, compare, evidence, files, results

REAL = Path(__file__).parent / "results"
LM = "samples_ft_mc_2026-12-23T15-31-33.918012.jsonl"
GEN = "samples_ft_gen_2026-12-23T15-31-33.918012.jsonl"


def table(path, scores, column="correct", **more):
    """scores: a list, or {id: score}"""
    scores = scores if isinstance(scores, dict) else dict(enumerate(scores))
    path.write_text("".join(json.dumps({"id": i, "question": f"Question {i}", column: s, "answer": f"{path.stem} {i}", **{k: v[i] for k, v in more.items()}}) + "\n" for i, s in scores.items()))
    return path


def two(place, old, new, column="correct", old_more=None, new_more=None, **options):
    return api.compare(table(place / "old.jsonl", old, column, **old_more or {}), table(place / "new.jsonl", new, column, **new_more or {}), project="p", **options)


# The rule


def test_equal_models_are_rarely_called_better():
    chance = random.Random(1)
    found = [compare.judge([(float(chance.random() < 0.6), float(chance.random() < 0.6)) for _ in range(60)], 1, True)["verdict"] for _ in range(2000)]
    assert found.count("better") <= 0.06 * 2000 and found.count("worse") <= 0.06 * 2000 and found.count("better") > 10


def test_the_number_of_questions_that_would_settle_it():
    """Checked against the exact test: the chance of a firm result is about 80 to 90%, when the true gain is half of what was seen."""
    chance = random.Random(2)
    for n, better, worse in ((40, 5, 2), (60, 9, 4), (100, 30, 20), (50, 4, 0)):
        changed, gain = (better + worse) / n, (better - worse) / n / 2
        size, up = evidence.needed(n, better, worse), (changed + gain) / 2
        firm = 0
        for _ in range(600):
            m = sum(chance.random() < changed for _ in range(size))
            firm += evidence.tail(m, sum(chance.random() < up / changed for _ in range(m))) <= 0.05
        assert 0.75 < firm / 600 < 0.94, (n, better, worse, size, firm / 600)
    assert evidence.needed(40, 3, 3) is None


def test_fixes_that_can_be_luck_make_a_candidate():
    assert [evidence.clean(30, fixed) for fixed in (1, 4, 5)] == [("candidate", 0.5), ("candidate", 0.0625), ("improved", 0.03125)]


# Verdicts


def test_better_worse_the_same_and_too_few(place):
    old, new = [0] * 30 + [1] * 30, [1] * 12 + [0] * 18 + [1] * 28 + [0] * 2
    up = two(place, old, new)
    assert (up["verdict"], up["better"], up["worse"], up["same"], up["questions"]) == ("better", 12, 2, 46, 60)
    assert up["before"] == 0.5 and up["after"] == pytest.approx(40 / 60) and up["chance"] == pytest.approx(106 / 2**14)
    assert 0 < up["gain"]["atLeast"] < up["gain"]["seen"] and up["needed"] is None and up["comparedBefore"] == 0 and "hold these questions back" in up["cannotKnow"]
    changed = files.read_lines(up["changedFile"])
    assert len(changed) == 14 and changed[0] == dict(change="better", id="0", question="Question 0", right=None, group=None, old=dict(score=0, answer="old 0"), new=dict(score=1, answer="new 0"))
    down = two(place, new, old)
    assert down["verdict"] == "worse" and down["gain"]["atMost"] < 0 and down["comparedBefore"] == 1 and any("compared 1 time before" in n for n in down["notes"])
    same = two(place, old, old)
    assert (same["verdict"], same["why"], same["same"], same["needed"]) == ("uncertain", "same", 60, None)
    assert any("compared 2 times before. Every extra comparison" in n for n in same["notes"])
    few = two(place, [0] * 25, [1] * 25)
    assert few["verdict"] == "uncertain" and few["why"] == "too_few" and "Only 25 questions" in few["sentence"] and few["needed"] == 30
    luck = two(place, [0] * 60, [1, 1, 1] + [0] * 57)
    assert luck["why"] == "luck" and luck["needed"] > 60 and "12.5%" in luck["sentence"]
    assert [c["verdict"] for c in api.comparisons("p")] == ["better", "worse", "uncertain", "uncertain", "uncertain"]


def test_missing_scores_count_against_the_claim(place):
    old, new = [0] * 40, [1] * 8 + [0] * 32
    assert two(place, old, new)["verdict"] == "better"
    new[20:25] = [None] * 5  # 8 to 0 becomes 8 to 5
    found = two(place, old, new)
    assert found["verdict"] == "uncertain" and found["why"] == "missing" and "5 questions without a score" in found["sentence"] and found["leftOut"]["noScore"] == 5
    assert len(files.read_lines(found["noScoreFile"])) == 5 and found["questions"] == 35
    assert two(place, new, old)["why"] == "missing"  # and the other way round
    many = [1] * 20 + [0] * 15 + [None] * 5
    assert two(place, old, many)["verdict"] == "better"


def test_questions_in_one_file_only(place):
    found = two(place, {i: 0 for i in range(50)}, {i: int(i < 20) for i in range(5, 60)})
    assert found["leftOut"] == dict(onlyOld=5, onlyNew=10, noScore=0) and found["questions"] == 45 and any("5 questions only in the old file and 10" in n for n in found["notes"])
    with pytest.raises(Problem, match="no question in common"):
        two(place, {1: 0}, {2: 0})


def test_repeats_are_averaged_and_groups_count_once(place):
    rows = lambda name, f: (place / name).write_text("id,repeat,correct\n" + "".join(f"{i},{e},{f(i, e)}\n" for i in range(40) for e in range(3)))  # noqa: E731
    rows("old.csv", lambda i, e: "no")
    rows("new.csv", lambda i, e: "yes" if i < 9 and e == 2 else "no")
    found = api.compare(place / "old.csv", place / "new.csv", project="p")
    assert (found["verdict"], found["better"], found["same"], found["questions"], found["pairedBy"], found["gain"]) == ("better", 9, 31, 40, "id", None)
    group = {"group": [i // 10 for i in range(400)]}
    old, new = [0] * 400, [1] * 60 + [0] * 340
    assert two(place, old, new)["verdict"] == "better"
    found = two(place, old, new, old_more=group, new_more=group)
    assert (found["counted"], found["questions"], found["better"], found["verdict"]) == ("groups", 40, 6, "better")
    found = two(place, old, [1] * 30 + [0] * 370, old_more=group, new_more=group)
    assert found["verdict"] == "uncertain" and "3 " in found["sentence"] and "40 groups" in found["sentence"]
    with pytest.raises(Problem, match="is in group"):
        two(place, old, new, old_more=group, new_more={"group": [0] * 400})


def test_wins_and_average_must_agree(place):
    old = [0.5] * 40
    new = [0.6] * 20 + [0.0] * 5 + [0.5] * 15
    assert compare.judge(list(zip(old, new, strict=True)), 1, False)["verdict"] == "uncertain"
    found = two(place, old, new, "score")
    assert found["why"] == "average" and "says the opposite" in found["sentence"] and found["gain"] is None and found["needed"] is None
    assert any("Yoomi took it as better" in n for n in found["notes"])
    assert two(place, [0.1 + 0.2] * 40, [0.3] * 40, "score")["same"] == 40  # a rounding error is no difference
    less = two(place, [2.0] * 40, [1.0] * 40, "score", lower_is_better=True)
    assert less["verdict"] == "better" and less["higherIsBetter"] is False and less["before"] == 2


def test_different_right_answers_stop_it(place):
    one, other = {"expected": ["a"] * 40}, {"expected": ["a"] * 39 + ["b"]}
    with pytest.raises(Problem, match="different right answers for 1 question: 39"):
        two(place, [0] * 40, [1] * 40, old_more=one, new_more=other)
    assert two(place, [0] * 40, [1] * 40, old_more=one, new_more=one)["verdict"] == "better"


def test_questions_that_cannot_be_told_apart(place):
    rows = [{"question": "same  text", "correct": True}, {"question": "same text", "correct": False}]
    (place / "a.json").write_text(json.dumps(rows))
    with pytest.raises(Problem, match="nothing tells the two apart"):
        api.read_results(place / "a.json")
    for r, id in zip(rows, "xy", strict=True):
        r["id"] = id
    (place / "a.json").write_text(json.dumps(rows))
    assert api.compare(place / "a.json", place / "a.json", project="p")["same"] == 2  # the IDs do
    rows[0]["id"] = "z"
    (place / "b.json").write_text(json.dumps(rows))
    with pytest.raises(Problem, match="more than once, and nothing tells them apart"):
        api.compare(place / "a.json", place / "b.json", project="p")


# The real files


def test_lm_eval(place):
    held = api.read_results(REAL / LM)
    assert held["tool"] == "lm-eval" and held["toolVersion"] == "0.4.13" and [r["metric"] for r in held["results"]] == ["acc,none"]
    summary = json.loads(next(REAL.glob("results_*")).read_text())["results"]
    assert held["results"][0]["average"] == pytest.approx(summary["ft_mc"]["acc,none"]) and "brier_score" in held["notes"][0]
    both = api.read_results(REAL / GEN)["results"]
    assert {r["metric"]: r["average"] for r in both} == pytest.approx({"exact_match,first": 0.65, "exact_match,digits": 0.0})
    other = next((REAL / "other").glob("samples*"))
    found = api.compare(REAL / LM, other, project="p")
    assert found["questions"] == 40 and found["kind"] == "right_wrong" and found["higherIsBetter"] and found["pairedBy"] == "question"
    with pytest.raises(Problem, match="more than one metric") as e:
        api.compare(REAL / GEN, REAL / GEN, project="p")
    assert e.value.code == "choose" and e.value.detail.splitlines() == ["exact_match,first", "exact_match,digits"]
    # Another right answer in the data: the data row differs, but the text the model saw does not.
    rows = files.read_lines(REAL / LM)
    rows[3]["doc"]["gold"], rows[3]["target"] = 1, "1"
    (place / "samples_changed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(Problem, match="different right answers for 1 question: 3"):
        api.compare(REAL / LM, place / "samples_changed.jsonl", project="p")
    with pytest.raises(Problem, match="only the averages"):
        api.read_results(next(REAL.glob("results_*")))
    # Written twice into the same file, as lm-eval does when it is asked to
    (place / "twice.jsonl").write_text((REAL / LM).read_text() * 2)
    with pytest.raises(Problem, match="is there twice"):
        api.read_results(place / "twice.jsonl")


def test_inspect(place):
    held = {r["metric"]: r for r in api.read_results(REAL / "inspect-new.eval")["results"]}
    assert set(held) == {"match", "length", "many/tone", "many/fact"} and held["match"]["repeats"] == 2
    # The averages Inspect itself wrote down
    with (REAL / "inspect-new.eval").open("rb") as f, zipfile.ZipFile(f) as z:
        header = json.loads(results.unpack(z, "header.json"))
    own = {s["name"]: next(iter(s["metrics"].values()))["value"] for s in header["results"]["scores"]}
    assert held["match"]["average"] == pytest.approx(own["match"]) and held["length"]["average"] == pytest.approx(own["length"]) and held["match"]["scored"] == 39
    found = api.compare(REAL / "inspect-old.eval", REAL / "inspect-new.eval", project="p", metric="match")
    assert (found["questions"], found["better"], found["worse"], found["leftOut"]["noScore"], found["why"]) == (39, 13, 5, 1, "missing")
    row = files.read_lines(found["changedFile"])[0]
    assert row["question"].startswith("What is") and row["right"] and row["new"]["answer"] and isinstance(row["new"]["answer"], list)
    assert "Traceback" not in json.dumps(found)

    long = {q.id: q for q in results.read(REAL / "inspect-long.json").series[0].questions.values()}
    assert long["a"].right == "y" and long["a"].text.startswith("Long text. Long") and "attachment:" not in long["a"].text + json.dumps(long["b"].text)
    # The same choices in another order are the same question with the same right answer.
    log = json.loads((REAL / "inspect-long.json").read_text())
    s = log["samples"][0]
    s["choices"], s["target"] = s["choices"][::-1], "A"
    for m in log["samples"][1]["input"]:
        m["id"] = "another"
    (place / "shuffled.json").write_text(json.dumps(log))
    assert api.compare(REAL / "inspect-long.json", place / "shuffled.json", project="p")["questions"] == 2
    for samples, status, message in ((None, "success", "only the averages"), (None, "error", r"no score for any question, because its evaluation did not end normally \(error\)"),
                                     ([{**s, "scores": {}, "error": {"message": "x"}}], "error", r"did not end normally \(error\)")):
        log["samples"], log["status"] = samples, status
        (place / "head.json").write_text(json.dumps(log))
        with pytest.raises(Problem, match=message):
            api.read_results(place / "head.json")


def test_promptfoo(place):
    file = REAL / "promptfoo.json"
    held = api.read_results(file)
    assert held["toolVersion"] == "0.126.0" and {r["model"] for r in held["results"]} == {"old", "new"} and {r["metric"] for r in held["results"]} == {"pass", "score", "right", "length"}
    with pytest.raises(Problem, match="which is the old") as e:
        api.compare(file, project="p", metric="pass")
    assert e.value.code == "choose"
    found = api.compare(file, project="p", metric="pass", model="old", new_model="new")
    assert (found["questions"], found["better"], found["worse"], found["leftOut"]["noScore"]) == (39, 11, 6, 1)  # an error is no wrong answer
    assert api.compare(REAL / "promptfoo-echo.json", REAL / "promptfoo-echo.json", project="p")["same"] == 31
    given = json.loads(file.read_text())
    next(r for r in given["results"]["results"] if r["vars"]["n"] == 4 and r["provider"]["label"] == "new")["testCase"]["assert"][0]["value"] = "9"
    (place / "changed.json").write_text(json.dumps(given))
    with pytest.raises(Problem, match="two different right answers|different right answers"):
        api.compare(file, place / "changed.json", project="p", metric="pass", model="old", new_model="new")


def test_tables(place):
    with (place / "a.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["ID", "Question", "Correct", "Score", "Model"])
        for i in range(35):
            for m in ("small", "large"):
                out.writerow([i, f"q{i}", "yes" if m == "large" else "no", "" if i == 3 else i / 10, m])
    held = api.read_results(place / "a.csv")["results"]
    assert [(r["model"], r["metric"], r["kind"], r["scored"]) for r in held] == [("small", "right", "right_wrong", 35), ("small", "score", "score", 34), ("large", "right", "right_wrong", 35), ("large", "score", "score", 34)]
    assert api.compare(place / "a.csv", project="p", metric="right", model="small", new_model="large")["verdict"] == "better"
    rows = [dict(id=i, correct=True, model=m, task=t) for t in ("one", "two") for m in ("v1", "v2") for i in range(3)]
    (place / "four.json").write_text(json.dumps(rows))
    with pytest.raises(Problem, match="the new one: v1, v2$") as e:
        api.compare(place / "four.json", project="p")
    assert e.value.detail == "v1\nv2"
    # What `answers` gives for a run of Yoomi: `right` is the right answer, `matches` the verdict.
    (place / "r.json").write_text(json.dumps([dict(id=str(i), question="q" + str(i), right="BILLING", response="x", matches=False) for i in range(3)]))
    assert results.read(place / "r.json").series[0].questions["0"].right == "BILLING"
    for text, message in (("id,correct\n1,maybe\n", "row 1: 'maybe' is neither"), ("a,b\n1,2\n", "It has: a, b"), ("id,correct\n1,yes\n1,no\n", "twice"), ("id,correct\n", "no rows|needs a column"),
                          ("id;score\n1;high\n", "row 1: the score 'high' is not a number")):
        (place / "bad.csv").write_text(text)
        with pytest.raises(Problem, match=message):
            api.read_results(place / "bad.csv")
    (place / "bad.csv").write_bytes("id,question,correct\n1,café,yes\n".encode("latin-1"))
    with pytest.raises(Problem, match="not UTF-8"):
        api.read_results(place / "bad.csv")
    for text in ("", "[]", "{}", "[1]", "{", "PK\x03\x04nothing"):
        (place / "bad.json").write_text(text)
        with pytest.raises(Problem):
            api.read_results(place / "bad.json")


def test_a_right_answer_of_yes_or_no_is_not_the_verdict(place):
    """What `answers` gives for a run of Yoomi on a yes/no task."""
    for name, good in (("old", 0), ("new", 20)):
        (place / f"{name}.json").write_text(json.dumps([dict(id=str(i), question=f"q{i}", right="yes" if i % 2 else "no", response="x", matches=i < good) for i in range(40)]))
    found = api.compare(place / "old.json", place / "new.json", project="p")
    assert (found["verdict"], found["better"]) == ("better", 20) and files.read_lines(found["changedFile"])[1]["right"] == "yes"


def test_a_damaged_file_is_never_a_verdict(place, monkeypatch, capsys):
    whole = (REAL / "inspect-new.eval").read_bytes()
    with (REAL / "inspect-new.eval").open("rb") as f, zipfile.ZipFile(f) as z:
        at = z.getinfo("samples/1_epoch_1.json").header_offset + 90
    (place / "zstd.eval").write_bytes(whole[:at] + bytes(40) + whole[at + 40 :])
    (place / "short.eval").write_bytes(whole[: len(whole) // 2])
    with zipfile.ZipFile(place / "json.eval", "w") as z:
        z.writestr("header.json", json.dumps({"eval": {"model": "m", "task": "t"}, "status": "success"}))
        z.writestr("samples/1_epoch_1.json", "{not json")
    for name in ("zstd", "short", "json"):
        with pytest.raises(Problem, match="could not be read"):
            api.read_results(place / f"{name}.eval")
        assert cli.main(["compare", str(place / f"{name}.eval"), str(REAL / "inspect-new.eval"), "--project", "p", "--fail-if", "worse"]) == 2
    monkeypatch.setattr(api, "compare", lambda *a: 1 / 0)
    assert cli.main(["compare", "a", "b", "--fail-if", "worse", "--json"]) == 2


def test_comparisons_and_runs_share_a_project(place):
    make = lambda: api.create_run("p", *(place / f"{x}.jsonl" for x in ("train", "practice", "test")), model_dir=place / "models--some--model/snapshots" / ("a" * 40), tag="t")  # noqa: E731
    two(place, [0] * 40, [1] * 40)
    made = make()
    two(place, [0] * 40, [1] * 40)
    assert made["run"] == "run-0001" and make()["created"] is False and [r["run"] for r in api.runs("p")] == ["run-0001"]
    assert api.set_time_limit("p", "run-0001", 5)["settings"]["timeLimitMinutes"] == 5 and api.run("p", "run-0001")["state"] == "ready"
    assert [c["comparedBefore"] for c in api.comparisons("p")] == [0, 1] and api.comparisons("p")[1]["notes"][-1].endswith("1 time before, always these same two results")


def test_exit_codes(place, capsys):
    good, bad, few = table(place / "good.jsonl", [1] * 40), table(place / "bad.jsonl", [0] * 40), table(place / "few.jsonl", [1] * 25)
    run = lambda *a: cli.main(["compare", *map(str, a), "--project", "p"])  # noqa: E731
    assert [run(bad, good, "--fail-if", w) for w in ("worse", "not-better")] == [0, 0]
    assert [run(good, bad, "--fail-if", w) for w in ("worse", "not-better")] == [1, 1]
    assert [run(bad, few, "--fail-if", w) for w in ("worse", "not-better")] == [3, 3]
    assert [run(good, bad), run(good, place / "none.csv", "--fail-if", "worse")] == [0, 2]
    capsys.readouterr()
    assert run(bad, good, "--json") == 0 and json.loads(capsys.readouterr().out)["verdict"] == "better"
    assert run(bad, good) == 0
    text = capsys.readouterr().out
    assert text.startswith("Better. The new one is better on 40 and worse on 0 of 40 questions.") and re.search(r"gain of at least 8\d\.\d percentage points", text) and "hold these questions back" in text
