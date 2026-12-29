"""One whole model in the programs that serve it, with the commands that Loopomi prints, word for word.

    python checks/serving.py PROJECT RUN

The run has to be finished and its practice questions answered. Take one that learned its task: a model that is unsure
answers differently after every rounding. What is on the PATH is tried, and the rest is left out:

    ollama          gets a folder of its own for its models, and is closed afterwards
    llama-server    also needs LLAMA_CPP, the folder with llama.cpp's source code, and a `python` that has the packages of its converter
    mlx_lm.server   Loopomi's own MLX-LM is used if there is none on the PATH

Every answer has to be the same as in Loopomi. Files these programs could not read were found this way, and by no other test.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from bluefold import api
from bluefold.engine import tools

PROJECT, RUN = Path(sys.argv[1]).absolute(), sys.argv[2]
PLACE = Path(tempfile.mkdtemp(prefix="bluefold-serving-"))


def rows(name):
    return [json.loads(line) for line in (PROJECT / "runs" / RUN / name).read_text(encoding="utf-8").splitlines()]


def post(url, **body):
    with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120) as r:
        return json.load(r)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until_open(port, server):
    for _ in range(240):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        if server.poll() is not None:
            sys.exit(f"It ended at once. See {PLACE}")
        time.sleep(0.25)
    sys.exit(f"It never opened port {port}. See {PLACE}")


def shell(command, name, **env):
    log = PLACE / f"{name}.log"
    if subprocess.run(["sh", "-c", command], cwd=PLACE, env={**os.environ, **env}, stdout=log.open("a"), stderr=subprocess.STDOUT).returncode:
        sys.exit(f"{command.splitlines()[-1]}\nfailed. {log} says:\n{log.read_text(errors='replace')[-1500:]}")


def serve(command, name, port, ask, **env):
    server = subprocess.Popen(["sh", "-c", "exec " + command], cwd=PLACE, env={**os.environ, **env}, stdout=(PLACE / f"{name}.log").open("a"), stderr=subprocess.STDOUT)
    try:
        until_open(port, server)
        time.sleep(1)
        return ask()
    finally:
        server.terminate()
        server.wait(30)


def compared(name, answer):
    """How many practice questions get the same answer. `answer` is given one conversation."""
    want = {r["id"]: r["response"].strip() for r in rows("answers/practice.jsonl")}
    asked = {r["id"]: r["input"] if isinstance(r["input"], list) else [dict(role="user", content=r["input"])] for r in rows("questions/practice.jsonl")}
    same = sum(answer(turns).strip() == want[i] for i, turns in asked.items())
    print(f"{name}: {same} of {len(asked)} practice answers are the same as in Loopomi", flush=True)
    return same == len(asked)


def openai(port):
    system = [dict(role="system", content=text)] if (text := api.merged(PROJECT, RUN)["systemPrompt"]) else []
    return lambda turns: post(f"http://127.0.0.1:{port}/v1/chat/completions", messages=system + turns, temperature=0, max_tokens=64)["choices"][0]["message"]["content"]


def ollama(command):
    *make, start = command.split("\n")
    port = free_port()
    env = dict(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(PLACE / "ollama"), HOME=str(PLACE))

    def ask():
        shell(" && ".join(make), "ollama", **env)
        return compared("Ollama", lambda turns: post(f"http://127.0.0.1:{port}/api/chat", model=start.split()[-1], stream=False, messages=turns)["message"]["content"])  # its Modelfile has the system prompt

    return serve("ollama serve", "ollama", port, ask, **env)


def llamacpp(command):
    convert, start = command.split("\n")
    shell(convert.replace("convert_hf_to_gguf.py", f"'{os.environ['LLAMA_CPP']}/convert_hf_to_gguf.py'"), "llamacpp")
    return serve(start, "llamacpp", 9931, lambda: compared("llama.cpp", openai(9931)))


def mlx(command):
    port = free_port()
    program = shutil.which("mlx_lm.server") or str(tools.find("mlx-lm") / "bin/mlx_lm.server")
    return serve(command.replace("mlx_lm.server", f"'{program}'", 1) + f" --port {port}", "mlx-lm", port, lambda: compared("MLX-LM", openai(port)))


if __name__ == "__main__":
    if not api.merged(PROJECT, RUN):
        done = api.task(api.merge(PROJECT, RUN)["id"], 300)
        assert done["state"] == "done", done
    commands = {c["id"]: c["command"] for c in api.merged(PROJECT, RUN)["commands"]}
    here = dict(ollama=(ollama, shutil.which("ollama")), llamacpp=(llamacpp, shutil.which("llama-server") and os.environ.get("LLAMA_CPP")), **{"mlx-lm": (mlx, shutil.which("mlx_lm.server") or tools.find("mlx-lm"))})
    good = [go(commands[name]) if found else print(f"{name}: not here, left out") for name, (go, found) in here.items()]
    shutil.rmtree(PLACE)
    sys.exit(False in good)
