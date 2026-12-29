"""The thinking switch against every chat template that TRL 1.20.0 brings along. No model, no training, a few seconds.

python checks/templates.py       Needs: loopomi tools install trl

1. Loopomi and Transformers must make the same text from each template. 2. With the switch set, a question ends as it does with
the switch passed by hand, also when MLX-LM passes true. 3. A question must stay the beginning of the question with its answer,
or `answer.py --check` would stop a run.
"""

import datetime
import json
import subprocess
import sys

from bluefold.engine import thinking, tools

TOKENS = dict(bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>", unk_token="<UNK>")
ASK = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Where is <b>it</b>?"}]
THEIRS = """
import json, sys, trl, pathlib
from transformers.utils.chat_template_utils import render_jinja_template
r, out = json.load(sys.stdin), {}
for f in sorted((pathlib.Path(trl.__file__).parent / "chat_templates").glob("*.jinja")):
    text = f.read_text(); rows = []
    for given in r["given"]:
        try: rows.append(render_jinja_template([r["ask"]], chat_template=text, add_generation_prompt=True, **r["tokens"], **given)[0][0])
        except Exception as e: rows.append(None)
    out[f.name] = [text, rows]
print(json.dumps(out))
"""
GIVEN = [{}, *({name: value} for name in thinking.NAMES for value in (True, False))]


def text(render, *a, **k):
    try:
        return render(*a, **k)
    except Exception:  # noqa: BLE001 - some templates want other messages
        return None


done = subprocess.run([str(tools.find("trl") / "bin/python"), "-c", THEIRS], input=json.dumps(dict(ask=ASK, tokens=TOKENS, given=GIVEN)), capture_output=True, text=True, env=tools.clean_env())
theirs = json.loads(done.stdout.splitlines()[-1])
render, bad, off, no_start = thinking.renderer(TOKENS, datetime.datetime.now()), [], [], []
for name, (template, rows) in theirs.items():
    ours = [text(render, template, ASK, **given) for given in GIVEN]
    if ours != rows:
        bad.append(f"{name}: another text than Transformers")
    made, state = thinking.settle(template, TOKENS, False)
    switch = next((n for n, i in (("enable_thinking", 1), ("thinking", 3)) if rows[i] != rows[i + 1]), None)
    if (state == "off") != bool(switch) or not state and made != template:
        bad.append(f"{name}: switch {switch}, but Loopomi says {state}")
    if state:
        off.append(name)
        want = rows[GIVEN.index({switch: False})]
        if {text(render, made, ASK, **given) for given in GIVEN} != {want}:
            bad.append(f"{name}: not off for everybody")
        on, _ = thinking.settle(template, TOKENS, True)
        if text(render, on, ASK, enable_thinking=True) != text(render, on, ASK) or text(render, on, ASK) != rows[GIVEN.index({switch: True})]:
            bad.append(f"{name}: not on for everybody")
        for label, t in (("off", made), ("as it is", template)):
            start, whole = text(render, t, ASK), text(render, t, [*ASK, {"role": "assistant", "content": "WEST"}], add_generation_prompt=False)
            if whole is None or not whole.startswith(start):
                no_start.append(f"{name} ({label})")
print(f"{len(theirs)} templates, {sum(r[0] is not None for _, r in theirs.values())} take these messages, {len(off)} have the switch: {', '.join(off)}")
print("A run would be stopped by its first check, because the question is not the beginning of question and answer:", ", ".join(no_start) or "none")
print("\n".join(bad) or "All as Transformers does it")
sys.exit(bool(bad))
