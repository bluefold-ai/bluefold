"""One whole model from a finished run, for the programs that serve models: Ollama, LM Studio, llama.cpp, vLLM, SGLang and MLX-LM.

A run keeps only what was trained, next to a base model that stays as it was. Merging puts both into one folder in the
project's models/, with the chat template of the run and a Modelfile that brings its system prompt to Ollama.
"""

import re
import shlex
import shutil
import time
from pathlib import Path

from .engine import Problem, ask, hold, judge, models, tasks, tools
from .engine.files import (
    digest,
    disk_size,
    human,
    now,
    read_json,
    write,
    write_json,
)
from .engine.project import Project
from .engine.run import environment

tasks.WORK["merge"] = __name__
CHECKED = 20  # practice questions asked before and after
CONVERTER = "convert_hf_to_gguf.py is in the source code of llama.cpp. The packages it needs are listed there in requirements/requirements-convert_hf_to_gguf.txt."


def place(project, run):
    return project.root.resolve() / "models" / run


def begin(root, run):
    project = Project(root)
    ask.subject(project=root, run=run)  # says at once why it cannot be loaded
    if place(project, run).exists():
        raise Problem(f"{run} already is one model, in {place(project, run)}. Delete or rename that folder to make it again", "not_ready")
    hold.refuse_if_busy()
    root = str(project.root.resolve())
    return tasks.begin("merge", dict(project=root, run=run), dict(root=root, run=run), id=f"merge-{digest(root)[:8]}-{run}")


def work(task, root, run):
    project = Project(root)
    spec, folder, target = ask.subject(project=root, run=run), project.folder(run), place(project, run)
    source = models.here(spec["base"]["model"], spec["base"]["revision"])[2]
    need = 1.1 * max(disk_size(source), 2 * (models.parameters(source) or 0))
    target.parent.mkdir(parents=True, exist_ok=True)
    if (free := shutil.disk_usage(target.parent).free) < need:
        raise Problem(f"The whole model needs about {human(need)}, and {human(free)} are free on this disk", "disk_full")
    part = target.with_name(f".{run}.part")
    shutil.rmtree(part, ignore_errors=True)
    rows = project.part(run, "practice") if project.made(run).get("set") else []
    questions = [q["messages"] for q in ask.with_system(rows[:CHECKED], spec["system"])]
    write_json(task.folder / "merge.json", dict(
        templates=str(tools.HERE / "templates"), engine=spec["engine"].removesuffix(".py"), base=spec["base"], source=str(source), template=spec["template"], adapter=spec["adapter"], device=spec["device"], dtype=spec["dtype"],
        target=str(part), links=str(task.folder / "links"), result=str(task.folder / "check.json"), questions=questions, limit=min(spec.get("limit") or 64, 64),
    ))  # fmt: skip

    def wait():
        task.check()
        time.sleep(0.2)

    def line(text):
        if text.startswith(("Asking the ", "Making one ")):
            task.tell(text)

    try:
        task.tell("Waiting for the computer")
        env = environment(folder)
        with hold.computer(f"merging {run}", wait, kind="merge", project=root, run=run, env=str(env)) as lock:
            code, last = task.run([str(env / "bin/python"), str(Path(__file__).parent / "templates/merge.py"), str(task.folder / "merge.json")], line, cwd=task.folder,
                                  env=tools.clean_env(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false"), pass_fds=(lock.fileno(),))  # fmt: skip
        if code:
            raise judge.no_memory("\n".join(last)) or Problem("The model could not be merged", "tool_failed", detail="\n".join(last[-8:]))
        check = read_json(task.folder / "check.json")
        write(part / "Modelfile", modelfile(check.pop("ollama"), spec["system"], spec.get("limit")))
        job = read_json(folder / "job.json")
        write_json(part / "bluefold.json", dict(
            run=run, madeAt=now(), base=spec["base"], license=models.license_of(source), tool={k: job["tool"][k] for k in ("name", "version")}, method=job["method"], systemPrompt=spec["system"], check=check,
        ))  # fmt: skip
        part.rename(target)
    finally:
        shutil.rmtree(part, ignore_errors=True)
        shutil.rmtree(task.folder / "links", ignore_errors=True)
    return shown(root, run)


def modelfile(template, system, limit):
    """https://github.com/ollama/ollama/blob/v0.40.26/docs/modelfile.mdx"""
    text = "FROM .\nPARAMETER temperature 0\n" + (f"PARAMETER num_predict {limit}\n" if limit else "")
    if template:
        text += f'TEMPLATE """{template}"""\n'
    return text + (f'SYSTEM """{system}"""\n' if system and '"""' not in system and not system.endswith('"') else "")


def shown(root, run):
    """What is in models/ for this run, and how each program takes it. None before it was merged."""
    project = Project(root)
    folder = place(project, run)
    about = read_json(folder / "bluefold.json")
    if not about:
        return None
    name = re.sub(r"[^a-z0-9.-]+", "-", f"{project.root.resolve().name}-{run}".lower()).strip("-.")
    at, notes = shlex.quote(str(folder)), []
    path = folder / "Modelfile"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    ready = "\nTEMPLATE " in text
    if prompt := about["systemPrompt"]:
        if ready and text.endswith(f'\nSYSTEM """{prompt}"""\n'):
            notes.append("It was trained with your system prompt. Ollama gets it from the Modelfile. With the others, send it along with every question.")
        else:
            notes.append("It was trained with your system prompt. Send it with every question in all programs, including Ollama.")
    if about["license"]:
        notes.append(f"The base model's licence also applies to this one: {about['license']}.")
    gguf = f"python convert_hf_to_gguf.py {at} --outfile {name}.gguf"
    commands = [
        dict(tool="Ollama", id="ollama", tried=ready, command=f"cd {at}\nollama create {name}\nollama run {name}" if ready else f"{gguf}\necho 'FROM ./{name}.gguf' > Modelfile\nollama create {name}\nollama run {name}"),
        dict(tool="MLX-LM", id="mlx-lm", tried=True, command=f"mlx_lm.server --model {at}"),
        dict(tool="llama.cpp", id="llamacpp", tried=True, command=f"{gguf}\nllama-server -m {name}.gguf"),
        dict(tool="LM Studio", id="lmstudio", tried=False, command=f"{gguf}\nlms import {name}.gguf"),
        dict(tool="vLLM", id="vllm", tried=False, command=f"vllm serve {at}"),
        dict(tool="SGLang", id="sglang", tried=False, command=f"sglang serve {at}"),
    ]  # fmt: skip
    return dict(folder=str(folder), size=disk_size(folder), name=name, notes=notes, **{k: about[k] for k in ("run", "madeAt", "base", "license", "systemPrompt", "check")},
                commands=[c | dict(note=CONVERTER if gguf in c["command"] else None) for c in commands])  # fmt: skip
