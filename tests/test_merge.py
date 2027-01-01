"""One whole model from a run. The real merge is tried in checks/, here a stand-in writes the files."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from bluefold import api, merge
from bluefold.engine import Problem, tools

from .engine.conftest import REVISION

SCRIPT = Path(merge.__file__).parent / "templates/merge.py"
MADE = """#!{python}
import json, os, pathlib, sys
if not sys.argv[1].endswith("merge.py"): os.execv({other!r}, [{other!r}, *sys.argv[1:]])
spec = json.load(open(sys.argv[2])); target = pathlib.Path(spec["target"]); target.mkdir()
print("Asking the trained model", flush=True); print("Making one model", flush=True)
(target / "model.safetensors").write_text("whole")
if pathlib.Path(os.environ["HOME"], "broken").exists(): sys.exit("this architecture cannot be merged")
json.dump(spec, open({seen!r}, "w"))
json.dump(dict(questions=len(spec["questions"]), same=len(spec["questions"]) - 1, ollama={template!r}), open(spec["result"], "w"))
"""


@pytest.fixture
def finished(new, ft, place, monkeypatch):
    """A finished run, and a Python of the tool that merges without a model."""

    def make(*options, template="{{ range .Messages }}{{ .Content }}{{ end }}"):
        run = new("--system", "Be brief", *options)["run"]
        ft("run", run)
        python, other = tools.folder("trl") / "bin/python", place / "other-python"
        other.write_text(python.read_text())
        other.chmod(0o755)
        python.write_text(MADE.format(python=sys.executable, other=str(other), seen=str(place / "seen.json"), template=template))
        monkeypatch.setenv("HOME", str(place))
        return run

    return make


def test_one_folder_with_everything(finished, place):
    run = finished()
    assert api.merged(".", run) is None
    done = api.task(api.merge(".", run)["id"], 20)
    assert done["state"] == "done", done
    found = api.merged(".", run)
    folder = place.resolve() / "models" / run
    assert done["result"] == found and found["folder"] == str(folder) and found["check"] == dict(questions=20, same=19) and found["base"]["revision"] == REVISION
    assert (folder / "Modelfile").read_text() == 'FROM .\nPARAMETER temperature 0\nPARAMETER num_predict 256\nTEMPLATE """{{ range .Messages }}{{ .Content }}{{ end }}"""\nSYSTEM """Be brief"""\n'
    seen = json.loads((place / "seen.json").read_text())
    assert seen["source"].endswith(f"snapshots/{REVISION}") and (Path(seen["source"]) / "tokenizer_config.json").is_file()
    assert seen["questions"][0] == [dict(role="system", content="Be brief"), dict(role="user", content="practice question 0")] and seen["engine"] == "engine_trl" and seen["limit"] == 64
    assert not any("test question" in json.dumps(q) for q in seen["questions"])
    commands = {c["id"]: c for c in found["commands"]}
    assert commands["ollama"]["tried"] and f"cd {folder}" in commands["ollama"]["command"] and not commands["vllm"]["tried"] and commands["vllm"]["command"] == f"vllm serve {folder}"
    assert {k for k, c in commands.items() if c["tried"]} == {"ollama", "mlx-lm", "llamacpp"}
    assert {k for k, c in commands.items() if c["note"]} == {k for k, c in commands.items() if "convert_hf_to_gguf.py" in c["command"]} == {"llamacpp", "lmstudio"}
    assert "source code" in commands["llamacpp"]["note"]  # it does not come with an installed llama.cpp
    assert "Ollama gets it from the Modelfile" in found["notes"][0]
    with pytest.raises(Problem, match="already is one model") as e:
        api.merge(".", run)
    assert e.value.code == "not_ready"
    assert str(place) not in (folder / "bluefold.json").read_text()  # the folder may be given to others


def test_a_chat_template_ollama_cannot_have(finished, place):
    run = finished(template=None)
    assert api.task(api.merge(".", run)["id"], 20)["state"] == "done"
    assert "TEMPLATE" not in (place / "models" / run / "Modelfile").read_text()
    assert "including Ollama" in api.merged(".", run)["notes"][0]
    ollama = api.merged(".", run)["commands"][0]
    assert not ollama["tried"] and "convert_hf_to_gguf.py" in ollama["command"] and ".gguf" in ollama["command"] and ollama["note"]


@pytest.mark.parametrize("prompt", ['Answer with """one""" word', 'Say "hello"'])
def test_prompt_omitted_from_modelfile(finished, place, prompt):
    run = finished("--system", prompt)
    assert api.task(api.merge(".", run)["id"], 20)["state"] == "done"
    assert "SYSTEM " not in (place / "models" / run / "Modelfile").read_text()
    assert "including Ollama" in api.merged(".", run)["notes"][0]


def test_a_merge_that_fails_leaves_nothing(finished, place):
    run = finished()
    (place / "broken").touch()
    end = api.task(api.merge(".", run)["id"], 20)
    assert (end["state"], end["code"]) == ("failed", "tool_failed") and "cannot be merged" in end["detail"]
    assert api.merged(".", run) is None and not list((place / "models").iterdir())


def test_only_a_finished_run(new):
    with pytest.raises(Problem, match="has not finished"):
        api.merge(".", new()["run"])


# The files that say how to read the model


OLD = dict(architectures=["LlamaForCausalLM"], rope_theta=100000, torch_dtype="bfloat16", transformers_version="4.42.3")  # as the base model has it
NEW = dict(architectures=["LlamaForCausalLM"], rope_parameters=dict(rope_theta=100000, rope_type="default"), dtype="bfloat16", transformers_version="5.27.0")  # as the training tool writes it


@pytest.fixture
def folders(tmp_path):
    base, whole = tmp_path / "base", tmp_path / "whole"
    for folder, files in ((base, {"config.json": OLD, "tokenizer_config.json": dict(additional_special_tokens=["<|im_end|>"], chat_template="old"), "tokenizer.json": dict(small=True), "special_tokens_map.json": {}, "trainer_state.json": {}}),
                          (whole, {"config.json": NEW, "tokenizer_config.json": dict(extra_special_tokens=["<|im_end|>"], backend="tokenizers"), "tokenizer.json": dict(small=False), "generation_config.json": dict(eos_token_id=2)})):  # fmt: skip
        folder.mkdir()
        for name, about in files.items():
            (folder / name).write_text(json.dumps(about))
        (folder / "model.safetensors").write_text(folder.name)
    return base, whole


def test_what_is_said_about_the_tokenizer_stays_that_of_the_base_model(script, folders):
    """Written again by Transformers 5, it cannot be read by version 4, which llama.cpp's converter pins."""
    base, whole = folders
    script.keep_tokenizer(base, whole)
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        assert (whole / name).read_text() == (base / name).read_text()
    assert json.loads((whole / "tokenizer.json").read_text()) == dict(small=False)  # the tokenizer itself is the one of the training. Ollama could not read this base model's own
    assert (whole / "model.safetensors").read_text() == "whole" and json.loads((whole / "config.json").read_text()) == NEW and not (whole / "trainer_state.json").exists()


def test_a_tokenizer_nobody_wrote_again_is_taken_from_the_base_model(script, folders):
    base, whole = folders
    (whole / "tokenizer.json").unlink()
    script.keep_tokenizer(base, whole)
    assert json.loads((whole / "tokenizer.json").read_text()) == dict(small=True)


def understood(folder):
    """What Transformers 5 makes of both ways to write the same settings. It also says where it read them."""
    about = json.loads((folder / "config.json").read_text())
    new = dict(rope_parameters=dict(rope_theta=about.pop("rope_theta"), rope_type="default"), dtype=about.pop("torch_dtype")) if "rope_theta" in about else {}
    return {**about, **new, "_name_or_path": str(folder)}


def test_the_settings_stay_those_of_the_base_model(script, folders):
    """Transformers 4 does not know `rope_parameters`, takes 10000 for `rope_theta` without a word, and the model answers worse."""
    base, whole = folders
    script.keep_settings(base, whole, understood)
    assert json.loads((whole / "config.json").read_text()) == OLD


@pytest.mark.parametrize("change", [dict(architectures=["LlamaForConditionalGeneration"]), dict(quantization_config=dict(bits=4)), dict(torch_dtype="float32")], ids=["only its part for text", "in fewer bits", "another precision"])
def test_settings_that_no_longer_fit_are_not_kept(script, folders, change):
    base, whole = folders
    (base / "config.json").write_text(json.dumps({**OLD, **change}))
    script.keep_settings(base, whole, understood)
    assert json.loads((whole / "config.json").read_text()) == NEW


# The chat template in Ollama's language, for the ways in which common models write a conversation


class Tok:
    def __init__(self, render, bos=None, adds=False):
        self.render, self.bos_token, self.add_bos_token = render, bos, adds

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return self.render(messages, add_generation_prompt)


def chatml(messages, ask, default=""):
    start = f"<|im_start|>system\n{default}<|im_end|>\n" if default and messages[0]["role"] != "system" else ""
    return start + "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + ("<|im_start|>assistant\n" if ask else "")


def llama(messages, ask):
    return "<|begin_of_text|>" + "".join(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>" for m in messages) + ("<|start_header_id|>assistant<|end_header_id|>\n\n" if ask else "")


def gemma(messages, ask):
    if messages[0]["role"] == "system":
        raise ValueError("System role not supported")
    return "<bos>" + "".join(f"<start_of_turn>{'model' if m['role'] == 'assistant' else 'user'}\n{m['content']}<end_of_turn>\n" for m in messages) + ("<start_of_turn>model\n" if ask else "")


def first_only(messages, ask):
    """The system prompt stands inside the first question, as in Mistral's early templates."""
    system = messages[0]["content"] if messages[0]["role"] == "system" else None
    text, rest = "<s>", messages[1:] if system else messages
    for n, m in enumerate(rest):
        text += f"[INST] {system + chr(10) * 2 if system and n == 0 else ''}{m['content']} [/INST]" if m["role"] == "user" else f" {m['content']}</s>"
    return text


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("merge_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SPEC["questions"] = [[dict(role="user", content="How are\nyou?")]]
    return module


def go(template, messages):
    """The little of Go's template language that we use."""
    out, dot = "", None
    first = re.match(r'\{\{ if ne \(index \.Messages 0\)\.Role "system" \}\}(.*?)\{\{ end \}\}', template, re.S)
    if first:
        out += first[1] if messages[0]["role"] != "system" else ""
        template = template[first.end() :]
    turns = dict(re.findall(r'if eq \.Role "(\w+)" \}\}(.*?\{\{ \.Content \}\}.*?)\{\{ (?=else|end)', template, re.S))
    for dot in messages:
        out += turns[dot["role"]].replace("{{ .Content }}", dot["content"])
    return out + template.rsplit("{{ end }}", 1)[1]


TALK = [dict(role="system", content="S"), dict(role="user", content="Hi"), dict(role="assistant", content="Hello"), dict(role="user", content="Bye")]


@pytest.mark.parametrize("render", [chatml, lambda m, a: chatml(m, a, "You are helpful"), llama, first_only], ids=["chatml", "with a system prompt of its own", "llama", "system in the first question"])
def test_ollama_shows_the_model_the_same_text(script, render):
    made = script.ollama(Tok(render, bos="<|begin_of_text|>" if render is llama else None))
    for talk in (TALK, TALK[1:], TALK[:2], TALK[1:2]):
        assert go(made, talk) == render(talk, True)


def test_a_template_without_system_messages(script):
    made = script.ollama(Tok(gemma))
    assert "system" not in made.removeprefix('{{ if ne (index .Messages 0).Role "system" }}') and go(made, TALK[1:]) == gemma(TALK[1:], True)
    script.SPEC["questions"] = [TALK[:2]]  # the run has a system prompt, so this cannot be right
    assert script.ollama(Tok(gemma)) is None


def test_the_first_token_comes_only_once(script):
    """Ollama puts it in front by itself when the tokenizer says so."""
    made = script.ollama(Tok(llama, bos="<|begin_of_text|>", adds=True))
    assert "<|begin_of_text|>" not in made and go(made, TALK) == llama(TALK, True).removeprefix("<|begin_of_text|>")


def last_question(messages, ask):
    """The system prompt stands before the last question, wherever that is."""
    system, rest = (messages[0]["content"], messages[1:]) if messages[0]["role"] == "system" else ("", messages)
    return "".join(f"[INST]{system if m is rest[-1] else ''}{m['content']}[/INST]" if m["role"] == "user" else f"{m['content']}</s>" for m in rest)


@pytest.mark.parametrize("render", [last_question, lambda m, a: f"{len(m)} turns\n" + chatml(m, a), lambda m, a: chatml(m, a).replace("im_start", "{{im}}")], ids=["before the last question", "counts the turns", "braces"])
def test_what_does_not_fit_is_left_alone(script, render):
    assert script.ollama(Tok(render)) is None
