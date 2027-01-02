import json
from pathlib import Path

import pytest

from bluefold import api, convert
from bluefold.engine import Problem

ASK, SAY = "What is it?", "A lamp."
CHAT = [dict(role="user", content=ASK), dict(role="assistant", content=SAY)]


@pytest.mark.parametrize("row, name, asked, answer", [
    (dict(messages=[CHAT[0]], response=SAY), "Chat messages", ASK, SAY),
    (dict(messages=CHAT), "Chat messages", ASK, SAY),
    (dict(messages=[*CHAT, dict(role="user", content="Thanks")]), "Chat messages", ASK, SAY),
    (dict(messages=[dict(role="user", content=[dict(type="text", text=ASK)]), CHAT[1]]), "Chat messages", ASK, SAY),
    ({"conversations": [{"from": "human", "value": ASK}, {"from": "gpt", "value": SAY}]}, "ShareGPT", ASK, SAY),
    (dict(instruction="Name it.", input="Lamp", output=SAY), "Alpaca", "Name it.\n\nLamp", SAY),
    (dict(instruction=ASK, input="", output=SAY, history=[["Hi", "Hello"]]), "Alpaca", ASK, SAY),
    (dict(instruction=ASK, generation=SAY), "instruction and generation", ASK, SAY),
    (dict(question=ASK, answer=SAY), "question and answer", ASK, SAY),
    (dict(problem=ASK, solution=SAY), "problem and solution", ASK, SAY),
    (dict(problem=ASK, answer="short", solution=SAY), "problem and answer", ASK, "short"),
    (dict(question=ASK, answer="short", solution=SAY), "question and answer", ASK, "short"),
    (dict(text=ASK, label="LAMP"), "text and label", ASK, "LAMP"),
    (dict(prompt=[CHAT[0]], completion=[CHAT[1]]), "prompt and completion", ASK, SAY),
    (dict(data=dict(text=ASK), annotations=[dict(result=[dict(value=dict(choices=["Lamp"]))])]), "Label Studio", ASK, "Lamp"),
    (dict(data=dict(text=ASK), annotations=[dict(result=[dict(value=dict(text=[SAY]))])]), "Label Studio", ASK, SAY),
])  # fmt: skip
def test_formats(row, name, asked, answer):
    from bluefold.engine import data

    found, made = convert.row_of(row)
    parsed = data.parse(made)
    assert (found, parsed.turns[-1].content, parsed.response) == (name, asked, answer)


@pytest.mark.parametrize("row", [
    dict(prompt=ASK, chosen=SAY, rejected="A dog."),
    dict(chosen=CHAT, rejected=[CHAT[0], dict(role="assistant", content="A dog.")]),
    dict(prompt=[CHAT[0]], chosen=[CHAT[1]], rejected=[dict(role="assistant", content="A dog.")]),
    dict(input=dict(messages=[CHAT[0]]), preferred_output=[CHAT[1]], non_preferred_output=[dict(role="assistant", content="A dog.")]),
    {"conversations": [{"from": "human", "value": ASK}], "chosen": {"from": "gpt", "value": SAY}, "rejected": {"from": "gpt", "value": "A dog."}},
])  # fmt: skip
def test_preferences(row):
    from bluefold.engine import data

    parsed = data.parse(convert.row_of(row)[1])
    assert (parsed.turns[-1].content, parsed.chosen, parsed.rejected) == (ASK, SAY, "A dog.")


def test_preferences_with_a_problem_column():
    system = dict(role="system", content="Be exact.")
    chosen, rejected = ([system, CHAT[0], dict(role="assistant", content=x)] for x in (SAY, "No."))
    name, made = convert.row_of(dict(problem=ASK, chosen=chosen, rejected=rejected))
    assert name == "Preferences" and made == dict(messages=[system, CHAT[0]], chosen=SAY, rejected="No.")
    for answers in ((SAY, "No."), ([chosen[-1]], [rejected[-1]])):  # the answers alone, so the question is in `problem`
        assert convert.row_of(dict(problem=ASK, chosen=answers[0], rejected=answers[1]))[1] == dict(prompt=ASK, chosen=SAY, rejected="No.")


@pytest.mark.parametrize("row, why", [
    (dict(a=1), "Its columns are: a"), (dict(messages=[dict(role="tool", content="x")]), "not supported"), (dict(messages=[dict(role="user", content="x")]), "no answer"),
    (dict(messages=[dict(role="user", content=[dict(type="image_url")]), CHAT[1]]), "images"), (dict(prompt="x"), "no question and answer"),
])  # fmt: skip
def test_what_it_cannot_read(row, why):
    with pytest.raises(ValueError, match=why):
        convert.row_of(row)


def test_argilla():
    """tests/files/argilla.json was written by Argilla 2.8.0. Its models suggested SALES everywhere, and that must not count."""
    found = []
    for r in json.loads((Path(__file__).parent / "files/argilla.json").read_text()):
        try:
            found.append(convert.row_of(r)[1])
        except ValueError as e:
            found.append(str(e))
    assert found == [
        dict(prompt="Where is my parcel?", response="SHIPPING"), dict(prompt="Please refund the mug.", response="BILLING"), "nobody has answered this record in Argilla",
        dict(messages=[dict(role="user", content="Hello, who are you?")], response="A test."), dict(prompt="Say hi", chosen="Hi!", rejected="No."),
    ]  # fmt: skip
    table = {"id": "7", "status": "completed", "_server_id": None, "text": ASK, "team.responses": ["LAMP"], "team.responses.users": ["u"], "team.suggestion": "SALES"}
    assert convert.row_of(table) == ("Argilla", dict(prompt=ASK, response="LAMP"))
    with pytest.raises(ValueError, match="discarded in Argilla"):
        convert.row_of(dict(table, status="discarded"))


def test_one_file_becomes_three(place):
    rows = [dict(instruction=f"Question {i % 200}", output=f"Answer {i % 200}") for i in range(210)] + [dict(instruction="no answer")]
    (place / "all.json").write_text(json.dumps(rows))
    made = api.split(str(place), str(place / "all.json"))
    assert made["rows"] == dict(train=140, practice=30, test=30) and made["format"] == "Alpaca"
    assert any("1 of 211 rows were left out" in n for n in made["notes"]) and any("10 questions come more than once" in n for n in made["notes"])
    assert api.check_files(**made["files"])["rows"] == made["rows"]
    assert made["example"]["question"].startswith("Question") and made["example"]["right"].startswith("Answer")
    again = api.split(str(place), str(place / "all.json"))
    assert [open(again["files"][k]).read() == open(made["files"][k]).read() for k in made["files"]] == [True] * 3


def test_csv_separator_comes_from_the_header(place):
    def split(separator):
        path = place / "questions.csv"
        rows = "".join(f'"Question {i}; why; how?"{separator}Answer {i}\n' for i in range(9))
        path.write_text(f"question{separator}answer\n" + rows)
        made = api.split(str(place), str(path))
        return {part: Path(file).read_bytes() for part, file in made["files"].items()}

    assert split(";") == split(",")


def test_other_files(place):
    (place / "a.csv").write_text("question,answer\n" + "".join(f"q{i},a{i}\n" for i in range(20)))
    made = api.split(str(place), str(place / "a.csv"))
    assert made["rows"] == dict(train=10, practice=5, test=5) and "can never be sure" in made["notes"][-1]
    (place / "a.tsv").write_text("question\tanswer\n" + "".join(f"q{i}\ta{i}\n" for i in range(20)))
    assert api.split(str(place), str(place / "a.tsv"))["rows"]["train"] == 10
    (place / "p.jsonl").write_text("".join(json.dumps(dict(prompt=f"q{i}", chosen="good", rejected="bad")) + "\n" for i in range(20)))
    made = api.split(str(place), str(place / "p.jsonl"), method="dpo")
    assert api.check_files(**made["files"], method="dpo")["rows"] == made["rows"]
    assert json.loads(open(made["files"]["test"]).readline())["response"] == "good"
    assert api.split(str(place), str(place / "p.jsonl"))["rows"]["train"] == 10  # the chosen answer is the right one
    for name, text, why in (("few.csv", "question,answer\nq,a\n", "at least 8"), ("bad.json", "[{", "is not JSON"), ("nothing.jsonl", "", "0 usable")):
        (place / name).write_text(text)
        with pytest.raises(Problem, match=why):
            api.split(str(place), str(place / name))
    with pytest.raises(Problem, match="DPO needs a chosen"):
        api.split(str(place), str(place / "a.csv"), method="dpo")


@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\u0085"])
def test_a_text_can_hold_any_line_separator(place, mark):
    """JSON allows them unescaped inside a text. Only a newline ends a row."""
    rows = [dict(prompt=f"q{i}{mark}more", response=f"a{i}{mark}more") for i in range(20)]
    (place / "a.jsonl").write_text("\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8", newline="")
    made = api.split(str(place), str(place / "a.jsonl"))
    assert made["rows"] == dict(train=10, practice=5, test=5) and f"{mark}more" in made["example"]["question"]


def test_a_path_typed_by_hand(place, monkeypatch):
    monkeypatch.setenv("HOME", str(place))
    monkeypatch.setenv("USERPROFILE", str(place))
    (place / "x.csv").write_text("a")
    assert api.find_file("~/x.csv") == dict(path=str(place / "x.csv"), name="x.csv")
    with pytest.raises(Problem, match="File not found"):
        api.find_file("~/y.csv")


def test_split_recognizes_column_names_without_changing_values(place):
    def split(header):
        path = place / "questions.csv"
        path.write_text(header + "\n" + "".join(f"Question {i},Answer {i}\n" for i in range(9)))
        made = api.split(str(place), str(path))
        return {part: Path(file).read_bytes() for part, file in made["files"].items()}

    assert split("Question, Answer ") == split("question,answer")
    path = place / "questions.jsonl"
    path.write_text("42\n" + "".join(json.dumps(dict(Question=f"Question {i}", Response=SAY)) + "\n" for i in range(9)))
    made = api.split(str(place), str(path))
    assert made["example"]["right"] == SAY
    assert any("not an object" in note for note in made["notes"])


def test_split_checks_normalized_columns(place):
    path = place / "questions.csv"
    path.write_text("question,answer,Split\nq,a,test\n")
    with pytest.raises(Problem, match="Row 1 is labeled as held out"):
        api.split(str(place), str(path))
    path.write_text("question,Question,answer\nq,other,a\n")
    with pytest.raises(Problem, match="Row 1.*duplicate.*question"):
        api.split(str(place), str(path))
    path.write_text("question,answer\n" + "".join(f"q{i},a,extra\n" for i in range(9)))
    assert api.split(str(place), str(path))["rows"]["train"] == 5


@pytest.mark.parametrize("suffix,delimiter", [(".csv", ","), (".csv", ";"), (".tsv", "\t")])
def test_duplicate_split_column_cannot_hide_held_out_examples(place, suffix, delimiter):
    path = place / f"pool{suffix}"
    text = 'prompt,response,split,"split"\n' + "".join(f"Q{i},yes,test,train\n" for i in range(8))
    path.write_text(text.replace(",", delimiter), encoding="utf-8-sig")
    with pytest.raises(Problem, match="duplicate.*'split'"):
        api.split(str(place), str(path), method="auto")
    assert not list(place.glob("uploads/split-*"))


def test_duplicate_response_is_rejected_before_selecting_an_answer(place):
    path = place / "pairs.csv"
    path.write_text("prompt,response,response\n" + "".join(f"Q{i},yes,no\n" for i in range(8)))
    with pytest.raises(Problem, match="pairs.csv.*duplicate.*'response'"):
        api.split(str(place), str(path))
    with pytest.raises(Problem, match="pairs.csv.*duplicate.*'response'"):
        api.check_files(path, "practice.jsonl")


def test_sizes():
    for n, each in ((8, 2), (120, 30), (200, 30), (1000, 150), (100_000, 500)):
        assert convert.sizes(n) == (each, each)


def test_auto_detects_all_preference_formats_and_preserves_answers(place):
    source = place / "pairs.json"
    rows = []
    for i in range(12):
        prompt = dict(role="user", content=f"Question {i}")
        chosen, rejected = [dict(role="assistant", content=text) for text in ("yes", "no")]
        formats = [
            dict(chosen=[prompt, chosen], rejected=[prompt, rejected]),
            dict(prompt=[prompt], chosen=[chosen], rejected=[rejected]),
            dict(input=dict(messages=[prompt]), preferred_output=[chosen], non_preferred_output=[rejected]),
        ]
        rows.append(formats[i % len(formats)])
    source.write_text(json.dumps(rows))
    result = api.split(str(place), str(source), method="auto")
    assert result["method"] == "dpo" and sum(result["rows"].values()) == 12
    for part, path in result["files"].items():
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if part == "test":
                assert row["response"] == "yes" and "chosen" not in row and "rejected" not in row
            else:
                assert (row["chosen"], row["rejected"]) == ("yes", "no")
    legacy = api.split(str(place), str(source))
    assert legacy["method"] == "sft" and any("chosen" in note and "rejected" in note for note in legacy["notes"])
    assert api.split(str(place), str(source), method="dpo")["method"] == "dpo"


def test_auto_checks_every_usable_row_before_deduplication(place):
    source = place / "data.json"
    singles = [dict(prompt=f"Question {i}", response="answer") for i in range(12)]
    source.write_text(json.dumps([{}, *singles]))
    result = api.split(str(place), str(source), method="auto")
    assert result["method"] == "sft" and "left out" in result["notes"][0]
    pair = dict(prompt=singles[0]["prompt"], chosen="yes", rejected="no")
    for mixed in ([*singles, pair], [pair, *singles]):
        source.write_text(json.dumps(mixed))
        with pytest.raises(Problem, match="single answers and preference pairs.*choose SFT or DPO"):
            api.split(str(place), str(source), method="auto")
        assert api.split(str(place), str(source), method="sft")["method"] == "sft"
    with pytest.raises(Problem, match="Choose Auto-detect"):
        api.split(str(place), str(source), method="unknown")


@pytest.mark.parametrize("bad", [
    dict(prompt=ASK, response=SAY, chosen=SAY),
    dict(prompt=ASK, response=SAY, rejected="no"),
    dict(prompt=ASK, chosen=SAY, rejected="   "),
    dict(prompt=ASK, chosen=SAY, rejected=SAY),
    dict(prompt=ASK, chosen=SAY, rejected="no", response="other"),
    dict(input=dict(messages=[CHAT[0]]), preferred_output=[CHAT[1]]),
    dict(chosen=CHAT, rejected=[dict(role="user", content="Something else?"), CHAT[1]]),
    dict(prompt="Something else?", chosen=CHAT, rejected=[CHAT[0], dict(role="assistant", content="no")]),
    dict(chosen=CHAT, rejected=[*CHAT, CHAT[0]]),
])
def test_auto_refuses_incomplete_or_mismatched_pairs(place, bad):
    source = place / "data.json"
    rows = [dict(prompt=f"Question {i}", chosen="yes", rejected="no") for i in range(12)]
    source.write_text(json.dumps([*rows, bad]))
    with pytest.raises(Problem, match="Row 13.*choose SFT"):
        api.split(str(place), str(source), method="auto")
    assert not list(place.glob("uploads/split-*"))


def test_jsonl_error_reports_real_line(place):
    good = [json.dumps(dict(prompt=f"Question {i}", response="Yes")) for i in range(1, 4)]
    bad = '{"prompt": "Question 4", "response": Yes}'
    last = '{"prompt": "Question 5", "response": "Yes"}'
    path = place / "typo.jsonl"
    path.write_text("\n".join([*good, bad, last]) + "\n")
    for call in (
        lambda: api.split(str(place), str(path)),
        lambda: api.check_files(train=str(path), practice=str(path)),
    ):
        with pytest.raises(Problem, match="Expecting value: line 4 column 38"):
            call()

    spaced = place / "spaced.jsonl"
    spaced.write_text("\n".join([good[0], "", "   ", bad, last]) + "\n")
    for call in (
        lambda: api.split(str(place), str(spaced)),
        lambda: api.check_files(train=str(spaced), practice=str(spaced)),
    ):
        with pytest.raises(Problem, match="Expecting value: line 4 column 38"):
            call()

    partial = place / "partial.jsonl"
    partial.write_text("\n".join([*good, '{"prompt": "Question 4",']))
    practice = place / "practice.jsonl"
    practice.write_text("\n".join(json.dumps(dict(prompt=f"Practice {i}", response="Yes")) for i in range(1, 4)) + "\n")
    assert api.check_files(train=str(partial), practice=str(practice))["rows"]["train"] == 3
    with pytest.raises(Problem, match="line 4 column 25"):
        api.split(str(place), str(partial))


def test_csv_long_text_within_and_over_field_limit(place):
    long_text = "x" * 200_000
    long_csv = place / "long.csv"
    rows = "".join(f"Question {i} {long_text if i == 3 else 'x'},Answer {i}\n" for i in range(9))
    long_csv.write_text("prompt,response\n" + rows, encoding="utf-8")
    practice = place / "practice.jsonl"
    practice.write_text('{"prompt": "Another question", "response": "Yes"}\n', encoding="utf-8")

    made = api.split(str(place), str(long_csv))
    saved = [json.loads(line) for file in made["files"].values() for line in Path(file).read_text(encoding="utf-8").splitlines()]
    assert any(row["prompt"] == f"Question 3 {long_text}" for row in saved)
    assert api.check_files(train=str(long_csv), practice=str(practice))["rows"] == {"train": 9, "practice": 1, "test": 0}

    too_long = place / "too_long.csv"
    too_long.write_text(f"prompt,response\n{'x' * (4 * 2**20 + 1)},Answer\n", encoding="utf-8")
    with pytest.raises(Problem, match=r"field larger than field limit \(4194304\)"):
        api.split(str(place), str(too_long))
    with pytest.raises(Problem, match=r"field larger than field limit \(4194304\)"):
        api.check_files(train=str(too_long), practice=str(practice))
