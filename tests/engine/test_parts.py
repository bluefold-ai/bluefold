import json

import pytest

from bluefold.engine import Problem, api, data, judge, metrics, tools

from .conftest import write


def rows(practice, train=None):
    """Practice checks every 10 steps, one training loss in between."""
    result = []
    for i, value in enumerate(practice):
        if i:
            result.append({"step": i * 10, "loss": (train or [1] * 99)[i - 1], "seconds": i * 10.0})
        result.append({"step": i * 10, "evalLoss": value})
    return result


def test_rows_are_read_from_json_lines_and_csv(place):
    (place / "a.csv").write_text("id,prompt,response\n7,Hello?,Yes\n")
    assert data.read(place / "a.csv")[0].id == "7"
    write(place / "b.jsonl", [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}, {"role": "user", "content": "Ok"}, {"role": "assistant", "content": "Bye"}]}])
    row = data.read(place / "b.jsonl")[0]
    assert row.response == "Bye" and len(row.question) == 3 and "messages" in data.questions([row])[0]


@pytest.mark.parametrize("row, message", [
    ({"prompt": "a"}, "missing response"),
    ({"prompt": " ", "response": "b"}, "row 1"),
    ({"prompt": "a", "answr": "c"}, "missing response. Columns Yoomi does not know: answr"),
    ({"messages": [{"role": "assistant", "content": "a"}]}, "row 1"),
    ({"prompt": "a", "messages": [], "response": "b"}, "either prompt or messages"),
    ([1], "row 1"),
])
def test_bad_rows_name_the_row(place, row, message):
    write(place / "bad.jsonl", [row])
    with pytest.raises(Problem, match=message):
        data.read(place / "bad.jsonl")


@pytest.mark.parametrize("part,label", [("train", "test"), ("train", " Validation "), ("practice", "train"), ("test", "dev")])
def test_check_files_rejects_misplaced_rows(place, part, label):
    files = {name: place / f"{name}.jsonl" for name in ("train", "practice", "test")}
    write(files[part], [dict(prompt="first", response="yes"), dict(prompt="second", response="no", split=label)])
    with pytest.raises(Problem, match=rf"{part}.jsonl, row 2.*split"):
        api.check_files(**files)


def test_matching_split_aliases_and_unrecognized_metadata(place):
    (place / "train.csv").write_text("prompt,response,split,source\nq,yes,train-00000-of-00001,a\n")
    write(place / "practice.jsonl", [dict(prompt="other", response="no", split=" Val ")])
    write(place / "test.jsonl", [dict(prompt="last", response="no", split="custom")])
    result = api.check_files("train.csv", "practice.jsonl", "test.jsonl")
    assert result["ignored"] == {"train": ["source"], "practice": [], "test": ["split"]}


def test_a_question_may_be_in_one_file_only(place):
    write(place / "practice.jsonl", [{"prompt": "TEST  question 3", "response": "x"}])
    with pytest.raises(Problem, match="one file only"):
        data.read_set(*(place / f"{p}.jsonl" for p in ("train", "practice", "test")), "sft")


def test_practice_loss():
    result = lambda r: judge.practice(r)["practiceLoss"]  # noqa: E731
    assert result(rows([2, 1])) == "down"
    assert result(rows([2, 2])) == result(rows([2, 3])) == "not_down"
    assert result(rows([2, 1.99])) == "unknown"
    assert result(rows([2, 1])[1:]) == "unknown"  # nothing from before the first step
    assert result([*rows([2, 1]), {"step": 15, "loss": 1}]) == "unknown"  # nothing from after the last step
    assert result([]) == "unknown"
    assert judge.practice(rows([2, 1]), running=True)["practiceLoss"] == "unknown"


def test_memorising_warning():
    assert judge.warnings(rows([4, 1, 2, 3, 4], [5, 4, 3, 2]))
    assert not judge.warnings(rows([4, 1, 2, 3, 4], [2, 3, 4, 5]))  # training loss rises too
    assert not judge.warnings(rows([4, 1, 2, 1, 2], [5, 4, 3, 2]))


def test_patience():
    limits = dict(stallSeconds=120, stallFactor=10, startSeconds=600)
    fast = [{"step": i, "loss": 1, "seconds": i * 1.0} for i in range(9)]
    slow = [{"step": i, "loss": 1, "seconds": i * 60.0} for i in range(9)]
    assert judge.patience([], [], limits) == 600
    assert judge.patience(fast, [], limits) == 120
    assert judge.patience(slow, [], limits) == 600
    assert judge.patience(fast, [200], limits) == 600  # a long practice check is not a stall


def test_reasons():
    assert "killed" in judge.why_failed(1, ["subprocess.CalledProcessError: Command died with <Signals.SIGKILL: 9>."])
    assert judge.why_failed(1, ["ValueError: too long", "subprocess.CalledProcessError: exit status 1"]) == ("tool_failed", "ValueError: too long")
    assert "disappeared" in judge.why_failed(None, [])


def test_llamafactory_log(place):
    # Fields from LogCallback.on_log at v0.9.5
    write(place / "trainer_log.jsonl", [
        {"current_steps": 5, "total_steps": 10, "loss": 2.5, "lr": 1e-4, "epoch": 0.5, "percentage": 50.0, "elapsed_time": "0:01:05", "remaining_time": "0:01:05", "total_tokens": 900},
        {"current_steps": 10, "total_steps": 10, "eval_loss": 1.5, "epoch": 1.0, "percentage": 100.0, "elapsed_time": "1 day, 0:00:01", "remaining_time": "0:00:00"},
    ])
    kind, total, found = metrics.read(place / "trainer_log.jsonl")
    assert (kind, total) == ("LlamaFactory trainer_log.jsonl", 10)
    assert found == [{"step": 5, "loss": 2.5, "learningRate": 1e-4, "tokens": 900, "seconds": 65.0}, {"step": 10, "evalLoss": 1.5, "seconds": 86401.0}]


def test_swift_log(place):
    # Fields from add_train_message at v4.6.2
    write(place / "logging.jsonl", [
        {"loss": 2.5, "grad_norm": 1.0, "learning_rate": 1e-4, "epoch": 0.1, "global_step/max_steps": "1/10", "elapsed_time": "1m 5s", "memory(GiB)": 3.2, "train_speed(s/it)": 2.0},
        {"eval_loss": 1.5, "global_step/max_steps": "10/10", "elapsed_time": "1d 0h 0m 1s"},
        {"model_info": "text"},
    ])
    kind, total, found = metrics.read(place / "logging.jsonl")
    assert (kind, total) == ("ms-swift logging.jsonl", 10)
    assert found[0] == {"step": 1, "loss": 2.5, "learningRate": 1e-4, "gradNorm": 1.0, "seconds": 65.0, "memory": 3.2}
    assert found[1] == {"step": 10, "evalLoss": 1.5, "seconds": 86401.0}


def test_grad_log_with_a_second_attempt(place):
    # Fields from grad_trainer/trainer.py at v0.9.1. After running out of memory Grad starts again in the same file.
    line = lambda s, loss, **x: {"step": s, "epoch": 0, "loss": loss, "lr": 1e-4, "tokens": s * 10, "timestamp": f"2026-12-01T00:00:0{s}Z", **x}  # noqa: E731
    write(place / "metrics.jsonl", [line(1, 9.0), line(2, 8.0), line(1, 3.0), line(2, 2.0, eval_metrics={"eval_loss": 1.0})])
    kind, total, found = metrics.read(place / "metrics.jsonl")
    assert kind == "Grad metrics.jsonl" and total is None
    assert [(r["step"], r["loss"]) for r in found] == [(1, 3.0), (2, 2.0)] and found[1]["evalLoss"] == 1.0


def test_trainer_state_and_not_a_number(place):
    (place / "trainer_state.json").write_text('{"max_steps": 2, "log_history": [{"step": 1, "loss": 1.0}, {"step": 2, "loss": NaN}, {"step": 2, "train_runtime": 3}]}')
    kind, total, found = metrics.read(place / "trainer_state.json")
    assert total == 2 and found[1] == {"step": 2, "loss": None, "notANumber": ["loss"]}
    assert judge.bad_step(found) == 2 and judge.practice(found)["practiceLoss"] == "unknown"
    json.dumps(found, allow_nan=False)


@pytest.mark.parametrize("text", ["", "{}\n", "hello\n", '{"step": 1, "other": 2}\n'])
def test_other_files_are_refused(place, text):
    (place / "x.jsonl").write_text(text)
    with pytest.raises(Problem):
        metrics.read(place / "x.jsonl")


def test_tools_have_a_label_and_a_link():
    assert {t["label"] for t in tools.listing()} == {tools.RUNS, tools.EXPORTS, tools.READS, tools.LISTED}
    assert all(t["link"].startswith("https://") and t["license"] and t["hardware"] for t in tools.listing())


def test_the_list_covers_the_whole_job():
    rows = {r["id"]: r for r in api.tools()}
    assert len(rows) == 29 and {r["kind"] for r in rows.values()} == {"train", "evaluate", "watch", "data", "serve"}
    assert {k for k, r in rows.items() if r["label"] == "Reads its results"} == {"grad", "lm-eval", "inspect", "promptfoo"}
    for r in rows.values():
        assert r["what"].endswith(".") and all(r[k] for k in ("name", "version", "license", "hardware", "link"))
        assert not r["installable"] or r["id"] in ("trl", "axolotl", "mlx-lm", "llamafactory", "ms-swift")
    assert rows["mlx-lm"]["differs"] and rows["trl"]["differs"] is None and "NeMo Evaluator" in rows["nemo-gym"]["note"]
    with pytest.raises(Problem, match="does not install vLLM"):
        api.install("vllm")
    with pytest.raises(Problem, match="does not make jobs for Ollama"):
        api.settings("ollama", "sft")


def test_nothing_private_reaches_the_tool(monkeypatch):
    for name in ("OPENAI_API_KEY", "HF_TOKEN", "TRACKIO_SPACE_ID", "WANDB_API_KEY"):
        monkeypatch.setenv(name, "secret")
    env = tools.clean_env()
    assert "secret" not in env.values() and env["HF_HUB_OFFLINE"] == "1"

