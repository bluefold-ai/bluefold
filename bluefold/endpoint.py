"""Your runs behind OpenAI's chat completions, so that other tools can question them: lm-eval, Inspect, promptfoo, EvalScope and any other client.

It is part of the window's server. Only this computer can reach it, and only with the key. Answers are always the most
likely ones, so the temperature is ignored. Test questions that are still kept back are refused here as everywhere.
"""

import hashlib
import json
import os
import re
import secrets
import shutil
import time
import uuid
from collections import Counter

from . import platforms, projects
from .engine import Problem, api, tasks
from .engine.files import home, locked, read_json

ROLES = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant"}
CANNOT = ("tools", "functions", "logprobs", "top_logprobs", "response_format", "audio")


def key():
    """Made once and kept, so a command you have saved still works tomorrow. Only you can read the file."""
    file = home() / "key"
    file.parent.mkdir(parents=True, exist_ok=True)
    with locked(home() / ".key.lock"):
        if not file.is_file():
            with os.fdopen(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write("ft-" + secrets.token_urlsafe(24))
    return file.read_text().strip()


def places():
    """{project's name in an address: its folder}. Two folders with the same name get a piece of their path's hash, which stays the same."""
    slug = {p["folder"]: re.sub(r"[^\w.-]+", "-", p["name"]).strip("-") or "project" for p in projects.listing()}
    twice = Counter(slug.values())
    return {s if twice[s] == 1 else f"{s}-{hashlib.sha256(f.encode()).hexdigest()[:4]}": f for f, s in slug.items()}


def able(run):
    return not platforms.WINDOWS and run["state"] == "finished" and run["origin"] == "made here"


def models():
    """Every finished run in the projects Loopomi knows, after and before training."""
    names = [f"{place}/{r['run']}{end}" for place, folder in places().items() for r in api.runs(folder) if able(r) for end in ("", "/before")]
    return dict(object="list", data=[dict(id=n, object="model", created=0, owned_by="you") for n in names])


def find(model):
    """(project, run, before training?) for such a name."""
    place, run, before = [*str(model).split("/"), "", ""][:3]
    folder = places().get(place)
    if not folder or before not in ("", "before") or str(model).count("/") > 2:
        raise Problem(f"No model named {model}. GET /v1/models lists them", "not_found")
    if not able(api.run(folder, run)):
        raise Problem(f"{run} cannot answer questions. It has to be a finished run that was made here", "not_ready")
    return folder, run, before == "before"


def text_of(content):
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return "".join(p["text"] for p in content)
    if not isinstance(content, str):
        raise Problem("Only text messages are supported")
    return content


def complete(given):
    """One answer, in OpenAI's format."""
    platforms.require_training()
    project, run, base = find(given.get("model"))
    if bad := next((k for k in CANNOT if given.get(k)), None):
        raise Problem(f"{bad} is not supported")
    if given.get("n", 1) not in (1, None):
        raise Problem("Answers are always the most likely ones, so there is only one for each question")
    messages = [dict(role=ROLES.get(m.get("role")), content=text_of(m.get("content"))) for m in given.get("messages") or []]
    if not messages or None in [m["role"] for m in messages]:
        raise Problem("Messages need the role system, user or assistant")
    limit = given.get("max_completion_tokens") or given.get("max_tokens")
    # The run's own system prompt stands before the question, unless the question brings one.
    system = "" if messages[0]["role"] == "system" else None
    task = api.ask([dict(id="1", messages=messages)], project=project, run=run, base=base, system=system, max_new_tokens=limit)
    while task["state"] not in tasks.ENDED:
        task = api.task(task["id"], wait=5)
    # The tool that asked keeps the answer. Thousands of questions need not stay here as well.
    shutil.rmtree(home() / "tasks" / task["id"], ignore_errors=True)
    (home() / "tasks" / f".{task['id']}.lock").unlink(missing_ok=True)
    if task["state"] != "done":
        raise Problem(task["reason"], task["code"], task["detail"], task["link"])
    said = task["result"]["answers"][0]
    text, end = said["response"], "length" if said["capped"] else "stop"
    stops = given.get("stop") or []
    cuts = [at for s in ([stops] if isinstance(stops, str) else stops) if s and (at := text.find(s)) >= 0]
    if cuts:
        text, end = text[: min(cuts)], "stop"
    return dict(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}", object="chat.completion", created=int(time.time()), model=given["model"],
        choices=[dict(index=0, message=dict(role="assistant", content=text), finish_reason=end, logprobs=None)],
        usage=dict(prompt_tokens=said["inputTokens"], completion_tokens=said["tokens"], total_tokens=said["inputTokens"] + said["tokens"]),
    )  # fmt: skip


def stream(whole):
    """The same answer for clients that want it in pieces: one piece."""
    said = whole["choices"][0]
    for delta, end in (dict(role="assistant", content=said["message"]["content"]), None), ({}, said["finish_reason"]):
        yield "data: " + json.dumps(dict(whole, object="chat.completion.chunk", choices=[dict(index=0, delta=delta, finish_reason=end)], usage=None)) + "\n\n"
    yield "data: [DONE]\n\n"


def told(project, run=None):
    """The same for a terminal. Without a run, only the address, the key and the names."""
    platforms.require_training()
    if not run:
        names = [m["id"] for m in models()["data"]]
        return f"Address: {address()}\nKey: {key()}\nModels:\n" + ("".join(f"  {n}\n" for n in names) or "  none yet. A run has to finish first\n") + "Commands for one of them: loopomi serve RUN"
    found = info(project, run)
    return f"{run} answers as {found['model']}, and as {found['before']} without its training.\n\n" + "\n\n".join(f"{c['tool']}\n{c['command']}" for c in found["commands"])


def address():
    """None while no server of ours runs."""
    mark = read_json(home() / "window.json")
    return f"http://127.0.0.1:{mark['port']}/v1" if mark else None


def info(project, run):
    """Where this run answers, and how each evaluation tool finds it.

    https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/docs/interface.md
    https://github.com/UKGovernmentBEIS/inspect_ai/blob/0.3.298/docs/providers.qmd (OpenAI-compatible)
    https://github.com/promptfoo/promptfoo/blob/0.126.0/site/docs/providers/openai.md
    https://github.com/modelscope/evalscope/blob/v1.16.0/docs/en/get_started/parameters.md
    """
    platforms.require_training()
    folder = projects.remember(project)["folder"]
    name = f"{next(n for n, f in places().items() if f == folder)}/{run}"
    find(name)
    secret, at = key(), address() or "http://127.0.0.1:4680/v1"
    return dict(address=address(), key=secret, model=name, before=f"{name}/before", commands=[
        dict(tool="lm-eval", id="lm-eval", reads=True, command=f"OPENAI_API_KEY={secret} lm-eval run --model local-chat-completions \\\n  --model_args model={name},base_url={at}/chat/completions,num_concurrent=1 \\\n  --tasks gsm8k --limit 100 --apply_chat_template --log_samples --output_path results"),
        dict(tool="Inspect", id="inspect", reads=True, command=f"BLUEFOLD_API_KEY={secret} BLUEFOLD_BASE_URL={at} \\\n  inspect eval inspect_evals/gsm8k --model openai-api/bluefold/{name} --limit 100"),
        dict(tool="promptfoo", id="promptfoo", reads=True, command=f"# in promptfooconfig.yaml\nproviders:\n  - id: openai:chat:{name}\n    config:\n      apiBaseUrl: {at}\n      apiKey: {secret}"),
        dict(tool="EvalScope", id="evalscope", reads=True, command=f"evalscope eval --model {name} --eval-type openai_api \\\n  --api-url {at} --api-key {secret} \\\n  --datasets gsm8k --limit 100"),
        dict(tool="Python", id="python", reads=False, command=f'from openai import OpenAI\n\nclient = OpenAI(base_url="{at}", api_key="{secret}")\nanswer = client.chat.completions.create(\n    model="{name}", messages=[{{"role": "user", "content": "Hello"}}]\n)\nprint(answer.choices[0].message.content)'),
    ])  # fmt: skip
