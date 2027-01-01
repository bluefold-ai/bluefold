"""Answer questions with the trained model, using the tool's own environment.

python answer.py practice [--base]   writes answers/practice.jsonl (or practice-before.jsonl)
python answer.py --check             checks that training and answering show the model the same text
"""

import datetime
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

# Stay offline, also when this file is run by hand. To let the base model be downloaded: HF_HUB_OFFLINE=0
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

JOB = json.loads(Path("job.json").read_text(encoding="utf-8")) if Path("job.json").is_file() else {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def rows(path):
    """Only a newline ends a row. Python's splitlines also cuts at U+2028, U+2029 and U+0085, which JSON allows inside a text."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def tokenizer(base=None, template=None):
    from transformers import AutoTokenizer

    base = base or JOB["base"]
    tok = AutoTokenizer.from_pretrained(base["model"], revision=base["revision"])
    template = template or Path("chat_template.jinja").read_text(encoding="utf-8")
    if JOB.get("method") == "dpo" and JOB["tool"]["id"] == "trl" and not JOB.get("linkedModel") and tok.chat_template != template:
        sys.exit("TRL's DPO uses the model's own chat template, which differs from chat_template.jinja.")
    tok.chat_template = template
    return tok


def linked(target="out/cache/model"):
    """TRL's DPO takes the chat template from the model's own folder. This one, laid out like the Hugging Face cache, has links
    to the pinned model and the template of this run. run.sh shows it to TRL under the model's real name."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    base = JOB["base"]
    source = Path(snapshot_download(base["model"], revision=base["revision"], allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]))
    target = Path(target) / ("models--" + base["model"].replace("/", "--")) / "snapshots" / base["revision"]
    target.mkdir(parents=True)
    for file in source.iterdir():
        if file.is_file() and file.name != "chat_template.jinja" and not file.name.startswith("."):
            (target / file.name).symlink_to(file.resolve())
    template = Path("chat_template.jinja").read_text(encoding="utf-8")
    (target / "chat_template.jinja").write_text(template, encoding="utf-8")
    if AutoTokenizer.from_pretrained(str(target)).chat_template != template:
        sys.exit("TRL's DPO would not use the chat template of this run.")


def turns(question):
    raw = question.get("input", question.get("messages"))
    system = [{"role": "system", "content": JOB["systemPrompt"]}] if JOB["systemPrompt"] else []
    return raw, system + ([{"role": "user", "content": raw}] if isinstance(raw, str) else raw)


def shown(tok, messages):
    """What the model sees before it answers."""
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]


def whole(tok, messages):
    return tok.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"]


def trained(row):
    """(question, answers) of one training row, in either tool's format."""
    if "messages" in row:
        said = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        return said[:-1], [said[-1:]]
    return row["prompt"], [row[k] for k in ("completion", "chosen", "rejected") if k in row]


def card():
    """Which NVIDIA card is this? The computer that made the job could not know. Returns what goes into out/check.json."""
    import torch

    if not torch.cuda.is_available():
        sys.exit("This job needs an NVIDIA card. PyTorch finds none on this computer.")
    if JOB.get("dtype") != "bfloat16":
        return {}
    # Without emulation, PyTorch says yes from compute capability 8.0 on. Older cards (T4, V100, P100, RTX 20) calculate with
    # bfloat16 but cannot train with it. https://github.com/pytorch/pytorch/blob/v2.16.0/torch/cuda/__init__.py (is_bf16_supported)
    old = not torch.cuda.is_bf16_supported(including_emulation=False)
    if old and JOB["tool"]["id"] != "trl":
        sys.exit(f"This NVIDIA card is older than bfloat16, and {JOB['tool']['name']} needs that here. Make this run with TRL, which trains in float16 on such a card.")
    # run.sh gives these to TRL. They win over config.yaml, whose values only become the defaults:
    # https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py (TrlParser.parse_args_and_config)
    Path("out").mkdir(exist_ok=True)
    Path("out/flags").write_text("--dtype float32 --bf16 false --fp16 true\n" if old else "")
    if not old:
        return {}
    print("This NVIDIA card is older than bfloat16, so Yoomi trained in float16.", flush=True)
    return {"dtype": "float16"}


def precision():
    """The one this run was trained in. Only on an older NVIDIA card is it another than in job.json."""
    file = Path("out/check.json")
    found = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    return "float16" if JOB.get("dtype") == "bfloat16" and found.get("dtype") == "float16" else JOB.get("dtype")


def check():
    special = card() if JOB["device"] == "cuda" else {}
    tok = tokenizer()
    longest, seen = 0, {}
    for part in ("train", "validation"):
        seen[part] = []
        for n, row in enumerate(rows(f"data/{part}.jsonl"), 1):
            prompt, answers = trained(row)
            start = shown(tok, prompt)
            seen[part].append(start)
            for answer in answers:
                ids = whole(tok, prompt + answer)
                longest = max(longest, len(ids))
                if ids[: len(start)] != start or len(ids) == len(start):
                    sys.exit(f"data/{part}.jsonl, row {n}: the chat template shows a different text when training than when answering.")
                if len(ids) > JOB["limits"]["maxLength"]:
                    sys.exit(f"data/{part}.jsonl, row {n} has {len(ids)} tokens. The limit is {JOB['limits']['maxLength']}. Nothing was cut; raise --max-length.")
    asked = [shown(tok, turns(q)[1]) for q in rows("questions/practice.jsonl")]
    if asked != seen["validation"]:
        sys.exit("The practice questions are not the same text as the practice rows.")
    result = {"sameText": True, "rows": sum(map(len, seen.values())), "longestTokens": longest, **special}
    Path("out").mkdir(exist_ok=True)
    Path("out/check.json").write_text(json.dumps(result) + "\n")
    if JOB.get("linkedModel"):
        linked()
    print("Checked: training and answering show the model the same text.", result)


class Thinking:
    """Keeps what a model thinks apart from its answer, by the tokens around the thinking. Only those this model knows are used.
    https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tokenizer_utils.py (_infer_thinking, _infer_structural_markers)"""

    def __init__(self, tok):
        self.tok, self.start, self.end, self.drop = tok, None, None, []
        vocab = tok.get_vocab()
        encode = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
        for start, end in (("<think>", "</think>"), ("<longcat_think>", "</longcat_think>"), ("<|think:start|>", "<|think:end|>")):
            if start in vocab and end in vocab:
                self.start, self.end = [vocab[start]], [vocab[end]]
                return
        if "<|channel>" in vocab and "<channel|>" in vocab:
            self.start, self.end = encode("<|channel>thought"), encode("<channel|>")
        elif all(t in vocab for t in ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")):
            self.start, self.end = encode("<|open|>think<|sep|>"), encode("<|close|>think<|sep|>")
            self.drop = [encode(t) for t in ("<|open|>response<|sep|>", "<|close|>response<|sep|>", "<|close|>message<|sep|>")]

    @staticmethod
    def last(ids, mark):
        """Where the last `mark` begins, or -1."""
        return next((i for i in range(len(ids) - len(mark), -1, -1) if ids[i : i + len(mark)] == mark), -1)

    def text(self, ids):
        for mark in self.drop + ([self.start, self.end] if self.start else []):
            while (at := self.last(ids, mark)) >= 0:
                ids = ids[:at] + ids[at + len(mark) :]
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    def opened(self, messages, asked):
        """Does the template itself open the thinking, after the question? A marker inside the question does not count."""
        if self.last(asked, self.start) <= self.last(asked, self.end):
            return False
        question = self.tok.apply_chat_template(messages, add_generation_prompt=False, tokenize=True, return_dict=True)["input_ids"]
        added = asked[len(os.path.commonprefix([asked, question])) :]
        return self.last(added, self.start) > self.last(added, self.end)

    def split(self, made, messages, asked, cut=False):
        """(answer, thinking or None). `made` are the new tokens, `asked` the tokens of the question.
        `cut`: cut off, and thinking is on. Some models think without writing the first mark, so then no mark means still thinking."""
        if not self.start:
            return self.tok.decode(made, skip_special_tokens=True).strip(), None
        if (at := self.last(made, self.end)) >= 0:
            return self.text(made[at + len(self.end) :]), self.text(made[:at]) or None
        if cut or self.last(made, self.start) >= 0 or self.opened(messages, asked):
            return "", self.text(made) or None  # it never came to an answer
        return self.text(made), None


def stops(tok, ids):
    """The usual end tokens, plus the one this template puts after an answer."""
    ids = set(ids if isinstance(ids, list) else [ids]) | {tok.eos_token_id}
    ask = [{"role": "user", "content": "a"}]
    after = whole(tok, ask + [{"role": "assistant", "content": "b"}])[len(shown(tok, ask)) :]
    known = Thinking(tok)
    marks = {i for mark in (known.start, known.end, *known.drop) for i in mark or []}  # in some models these are special tokens too
    ids |= set([i for i in after if i in tok.all_special_ids and i not in marks][:1])
    return sorted(i for i in ids if i is not None)


def adapter_file():
    return next(f for f in (Path("out/adapter_model.safetensors"), Path("out/adapters.safetensors")) if f.is_file())


# A group holds at most this many tokens, questions and longest answers together, because memory grows with them. A card has its own
# memory and says when it is full. A Mac shares it with everything else and becomes slow instead, so there it is half as many.
# Measured on a Mac with Qwen3 0.6B in float32: 6.3 GB in all with 8,000 tokens, 10.4 GB with 16,000.
TOKENS = 16384 if JOB.get("device") == "cuda" else 8192
TIMED = 8
# The words of PyTorch, on a card and on the graphics chip of a Mac.
FULL = re.compile(r"out of memory|Insufficient Memory", re.I)


def save(path, text):
    part = path.with_suffix(".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def group_of(ids):
    """The name of a group. Every answer carries it, so two files of answers show whether they were made in the same groups."""
    return {"key": digest(ids)[:12], "size": len(ids)}


def planned(path, questions, lengths, size, limit):
    """(the plan, is it new?) Which questions are asked together. The model as it was before training follows the same one."""
    about = digest([[[q["id"], digest(turns(q)[0]), n] for q, n in zip(questions, lengths, strict=True)], size, limit])
    if path.is_file():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan["about"] == about:
            return plan, False
    order = sorted(range(len(questions)), key=lambda n: (-lengths[n], n))  # the longest first: if memory runs out, then early
    count = min(TIMED, len(order))
    timed = [order[round(k * (len(order) - 1) / max(1, count - 1))] for k in range(count)]
    groups = []
    while order:
        fit = max(1, min(size, TOKENS // (lengths[order[0]] + limit)))
        groups.append([questions[n]["id"] for n in order[:fit]])
        order = order[fit:]
    plan = {"about": about, "size": size, "groups": groups, "timed": [questions[n]["id"] for n in timed], "ms": {}}
    save(path, json.dumps(plan, ensure_ascii=False) + "\n")
    return plan, True


def answer(part, base):
    from engine import Engine

    tok = tokenizer()
    more = {"dtype": precision()} if JOB.get("dtype") else {}
    model = Engine(JOB["base"], JOB["device"], tok.chat_template, None if base else "out", **more)
    apart = Thinking(tok)
    name = f"{JOB['base']['model']}@{JOB['base']['revision'][:12]}"
    if not base:
        name += "+" + hashlib.sha256(adapter_file().read_bytes()).hexdigest()[:12]
    end = stops(tok, model.end)
    limit = JOB["limits"]["maxNewTokens"]
    size = JOB["limits"].get("answersAtOnce", 1)
    config = {"model": name, "endpoint": "local", "temperature": 0, "maxTokens": limit, "limitParameter": "max_tokens",
              "promptHash": digest(JOB["systemPrompt"] or "")}

    target = Path("answers") / f"{part}{'-before' if base else ''}.jsonl"
    target.parent.mkdir(exist_ok=True)
    questions = rows(f"questions/{part}.jsonl")
    done = {}
    if target.exists():
        # Continue after an interruption. Drop a half-written last line, and answers from another model.
        for line in target.read_text(encoding="utf-8").split("\n"):
            try:
                record = json.loads(line)
            except ValueError:
                break
            if all(record["meta"].get(k) == v for k, v in config.items()):
                done[record["id"]] = line

    def line(question, ids, made, ms, **about):
        raw, messages = turns(question)
        capped = made[-1] not in end
        response, thought = apart.split(made, messages, ids, capped and JOB.get("thinking") == "on")
        record = {
            "id": question["id"],
            "response": response,
            "thinking": thought,
            "tokens": len(made),
            "inputTokens": len(ids),
            "ms": ms,
            "finishReason": "length" if capped else "stop",
            "capped": capped,
            "purpose": "comparison_only",
            "notice": "For comparison only. Never use for training.",
            "meta": {**config, "inputHash": digest(raw), "date": datetime.datetime.now(datetime.UTC).isoformat(), **about},
        }
        return json.dumps(record, ensure_ascii=False)

    def alone(ids, limit=limit):
        began = time.monotonic()
        made = model.answer(ids, limit, end)
        return made, round((time.monotonic() - began) * 1000)

    if size == 1:
        save(target, "".join(x + "\n" for x in done.values()))
        with target.open("a", encoding="utf-8") as out:
            for n, question in enumerate(questions, 1):
                if question["id"] in done:
                    continue
                ids = shown(tok, turns(question)[1])
                out.write(line(question, ids, *alone(ids)) + "\n")
                out.flush()
                print(f"answered {n:,} / {len(questions):,}", flush=True)
        return

    ids = {q["id"]: shown(tok, turns(q)[1]) for q in questions}
    by_id = {q["id"]: q for q in questions}
    place = target.with_name(f"{part}-groups.json")
    plan, new = planned(place, questions, [len(ids[q["id"]]) for q in questions], size, limit)
    # Only whole groups count, and only those of this plan. The other side may since have split a group that is finished here.
    # That does not matter: the answers stay, and carry the name of their own group.
    whole = Counter(json.dumps(json.loads(x)["meta"].get("group")) for x in done.values())
    done = {} if new else {k: x for k, x in done.items() if (g := json.loads(x)["meta"].get("group")) and whole[json.dumps(g)] == g["size"] and k in by_id}
    save(target, "".join(x + "\n" for x in done.values()))

    def left():
        return [g for g in plan["groups"] if not all(k in done for k in g)]

    if left() and name not in plan["ms"]:
        print("Measuring the time of one answer.", flush=True)
        # How long does one answer take? Only a question asked alone can tell. These answers are thrown away.
        alone(ids[plan["timed"][0]], min(limit, 8))  # the first one is always slower
        plan["ms"][name] = {k: alone(ids[k])[1] for k in plan["timed"]}
        save(place, json.dumps(plan, ensure_ascii=False) + "\n")
    with target.open("a", encoding="utf-8") as out:
        while groups := left():
            group, full = groups[0], False
            try:
                made = model.answers([ids[k] for k in group], limit, end)
            except RuntimeError as e:
                if len(group) == 1 or not FULL.search(str(e)):
                    raise
                full = True
            if full:  # not inside `except`: the error itself still holds the memory there
                model.free()
                plan["groups"] = [half for g in plan["groups"] for half in ((g[: (len(g) + 1) // 2], g[(len(g) + 1) // 2 :]) if g in groups and len(g) > 1 else (g,))]
                save(place, json.dumps(plan, ensure_ascii=False) + "\n")
                print(f"The memory is not enough for {len(group)} answers at once. Going on with {(len(group) + 1) // 2}.", flush=True)
                continue
            ready = {k: line(by_id[k], ids[k], x, plan["ms"][name].get(k), group=group_of(group)) for k, x in zip(group, made, strict=True)}
            out.write("".join(x + "\n" for x in ready.values()))
            out.flush()
            done.update(ready)
            print(f"answered {len(done):,} / {len(questions):,}", flush=True)
    save(target, "".join(done[q["id"]] + "\n" for q in questions))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--base"]
    if args == ["--check"]:
        check()
    elif len(args) == 1 and args[0] in ("practice", "test"):
        answer(args[0], "--base" in sys.argv)
    else:
        sys.exit(__doc__)
