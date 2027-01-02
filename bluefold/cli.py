"""The yoomi command. The engine's commands, with the parts Yoomi adds. Everything goes through api.py."""

import argparse
import shlex
import shutil
import sys
import time
from pathlib import Path

from . import api, platforms, regression_cli
from .agents import LEVELS
from .choices import at
from .engine import Problem, cli
from .engine.cli import follow, print_answers, show_json, table
from .engine.tools import RUNS, TOOLS

cli.api = api  # the engine's commands then know agents and computers as well
WORDS = {"better": "Better", "worse": "Worse", "uncertain": "Still uncertain"}


def cmd_auto_improve(a):
    if a.diagnose:
        result = api.agent_failure_analysis(a.project, a.baseline)
        groups = result["groups"]
    else:
        result = api.auto_improve_agent(a.project, a.baseline, a.goal, a.trials, a.validation)
        groups = result["diagnosis"]
    if a.json:
        return show_json(result)
    for group in groups:
        print(group["title"], len(group["cases"]), group["nextCheck"])
    if a.diagnose:
        print("Failures", sum(len(g["cases"]) for g in groups))
        return
    if result["decision"] == "unsupported":
        raise Problem(result["reason"])
    dev = result["development"]
    print(f"Replay  {result['before']} → {dev['correct']}/{dev['total']}   {len(result['history'])} trials   {result['stop']}")
    for rule in result["policy"]["rules"]:
        print(rule["source"], "→", rule["target"], "when", rule["kind"], repr(rule["term"]), "matches")
    if check := result["validation"]:
        print(f"Validation  {check['correct']}/{check['total']}   {len(check['regressed'])} regressed")
    print("Decision", result["decision"], "· No changes applied. Use --json to save the policy.")


def cmd_open(a):
    from . import server

    server.serve(a.project if a.project != "." else None, a.port, not a.no_browser)


def cmd_notify(a):
    item = api.send_notification(a.title, a.body, a.level)
    return show_json(item) if a.json else print("Sent to the local Yoomi inbox.")


def cmd_serve(a):
    """The window's server without the window. What other tools need is printed first."""
    from . import server

    server.serve(a.project if a.project != "." else None, a.port, browser=False, tools=a.run or True)


def cmd_run(a):
    if not a.on:
        return cli.cmd_run(a)
    api.start(a.project, a.run, on=a.on)
    if a.detach:
        return show_json(dict(run=a.run, started=True)) if a.json else print(f"{a.run} goes to {a.on}. Follow it with: yoomi watch {a.run}")
    try:
        status = cli.watch(a, a.run)
    except KeyboardInterrupt:
        print(f"\nStopped watching. The run goes on. End it with: yoomi stop {a.run}", file=sys.stderr)
        return 130
    return int(status["state"] != "finished")


def first_tool(method="sft"):
    """As in the window: a tool that is here already, otherwise the one that needs less space."""
    able = [t for t in api.tools() if t["runs"].get(method, {}).get("canRun")]
    return min(able, key=lambda t: (not t["installed"], t["needs"] or 0), default=None)


def cmd_new(a):
    chosen = first_tool(a.method) if not a.tool and not a.on else None
    a.tool = a.tool or (chosen["id"] if chosen else "trl")
    tool = next(t for t in api.tools() if t["id"] == a.tool)
    if chosen and not a.json:
        print(f"With {tool['name']}. Choose another tool with --tool", flush=True)
    if not a.json and not a.on and not tool["installed"] and tool["runs"].get(a.method, {}).get("canRun"):
        print(f"First: yoomi tools install {a.tool}", flush=True)
    return cli.cmd_new(a)


def cmd_answer(a):
    cli.cmd_answer(a)
    if not a.json and not a.test and not a.base:
        print(f"Next: yoomi improve {a.run}")


def cmd_sample(a):
    """The three files of the sample, and with --start a first run."""
    found = api.sample()
    if a.start:
        platforms.require_training()
        tool = a.tool or (first_tool() or {}).get("id")
        if not tool:
            raise Problem("No training tool runs on this computer. Use your own graphics card: yoomi computers", "not_supported")
        done = follow(a, api.begin(a.project, tool=tool, **found))
        return show_json(done) if a.json else print(f"{done['run']} has started with {tool}. Follow it with: yoomi watch {done['run']}")
    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    for part, file in found["files"].items():
        if (folder / f"{part}.jsonl").exists():
            raise Problem(f"{folder / f'{part}.jsonl'} already exists")
        shutil.copyfile(file, folder / f"{part}.jsonl")
    if a.json:
        return show_json(dict(folder=str(folder), **found))
    print(f"Three files in {folder}: 220 training, 40 practice and 40 test rows, all made up\n"
          f"  Try them with: yoomi new --train {folder}/train.jsonl --practice {folder}/practice.jsonl --test {folder}/test.jsonl \\\n"
          f"    --model {found['model']} --revision {found['revision']} \\\n    --system \"{found['system']}\" --epochs 1 --learning-rate 0.001 --max-new-tokens 8")  # fmt: skip


def tokens(row):
    """What requests cost, or that their agent did not count."""
    if row["questions"] == row["uncounted"]:
        return "not counted by the agent" if row["questions"] else "none"
    return f"{row['inputTokens']:,} in, {row['outputTokens']:,} out" + (f", {row['uncounted']} not counted" if row["uncounted"] else "")


def cmd_agent_models(a):
    found = api.agent_choices(a.agent, refresh="all")
    if a.json:
        return show_json(found)
    if not found["models"]:
        return print(found["modelsNote"])
    known = {m["id"]: m for m in found["models"]}
    table(list(known.values()), [("Model", lambda m: m["id"]), ("Name", lambda m: m["name"] + (" (default)" if m["default"] else "")), ("Effort", lambda m: ", ".join(e["level"] for e in m["efforts"]) or None)])
    own = any(e["model"] for m in found["models"] for e in m["efforts"])
    print("\nChoose one with: yoomi improve RUN --agent " + a.agent + " --model ID" + ("\nEach effort has an id of its own, with its word in the place of the one above. All of them: yoomi agents models " + a.agent + " --json" if own else " --effort LEVEL" if any(m["efforts"] for m in found["models"]) else ""))


def cmd_agent_usage(a):
    """How much of the plan is used, as the agent reports it, and what Yoomi itself asked."""
    found, own = api.agent_choices(a.agent, refresh="usage") if a.agent else None, api.agent_questions()
    if a.json:
        return show_json(dict(plan=found, bluefold=own))
    if found:
        usage = found["usage"] or dict(plan=None, windows=[])
        print(" ".join(filter(None, (usage["plan"], "plan" if usage["plan"] else None))) or a.agent)
        for w in usage["windows"]:
            print(f"  {w['name']:20} {w['usedPercent']:3.0f}% used" + (f", resets at {at(w['resetsAt'])}" if w["resetsAt"] else ""))
        if found["usageNote"]:
            print(f"  {found['usageNote']}" + (f": {found['usageLink']}" if found["usageLink"] else ""))
        print()
    rows = [dict(m, agent=x["name"]) for x in own["agents"] if a.agent in (None, x["agent"]) for m in x["models"]]
    if not rows:
        return print(f"No requests from Yoomi in the last {own['days']} days")
    print(f"Requests from Yoomi in the last {own['days']} days")
    table(rows, [("Agent", lambda r: r["agent"]), ("Model", lambda r: r["model"] or "default"), ("Requests", lambda r: r["questions"]), ("Tokens", tokens)])


def cmd_servers(a):
    if a.action == "forget":
        if not a.name:
            raise Problem("Give the agent ID from yoomi servers")
        api.forget_model_server(a.name)
        return show_json({"forgotten": a.name}) if a.json else print("Removed the saved connection.")
    if a.action == "add":
        if not a.name or not a.base_url or not a.model:
            raise Problem("Give a server name, --base-url and --model")
        row = api.add_model_server(a.name, a.base_url, a.model, a.key_env)
        if a.json:
            return show_json(row)
        rows = [row]
    else:
        rows = api.model_servers()
        if a.json:
            return show_json(rows)
    if not rows:
        return print("No saved model servers. Use yoomi servers add --help to connect one.")
    table(rows, [("Agent ID", lambda r: r["id"]), ("Name", lambda r: r["name"]),
                 ("Model", lambda r: r["models"][0]), ("Base URL", lambda r: r["address"]),
                 ("Key variable", lambda r: r["keyEnv"]), ("Status", lambda r: r["note"] or "Configured")])
    print(f"To send a test request, run yoomi agents test {rows[0]['id']}")


def cmd_agents(a):
    if a.action == "usage":
        return cmd_agent_usage(a)
    if a.action == "models":
        if not a.agent:
            raise Problem("Which agent? For example: yoomi agents models claude")
        return cmd_agent_models(a)
    if a.action == "test":
        if not a.agent:
            raise Problem("Which agent? For example: yoomi agents test claude")
        said = api.test_agent(a.agent, a.model, a.effort)
        return show_json(said) if a.json else print(f"{a.agent} answered in {said['seconds']:g} seconds" + (f" with {said['model']}" if said["model"] else "") + (". This system cannot close folders to it" if said["fenced"] is False else ""))
    rows = api.agents()
    if a.json:
        return show_json(rows)
    signed = {True: "yes", False: "no", None: "not known"}
    table(rows, [("Agent", lambda r: r["id"]), ("Name", lambda r: r["name"]), ("Here", lambda r: r["version"] or "yes" if r["installed"] else "no"),
                 ("Signed in", lambda r: signed[r["signedIn"]] if r["installed"] and r["kind"] == "program" else None), ("Offline", lambda r: "yes" if r["offline"] else "no"),
                 ("Paid by", lambda r: r["account"] if r["installed"] else None), ("Tested by us", lambda r: r["tested"] or "no"),
                 ("Next step", lambda r: r["link"] if not r["installed"] else r["signIn"] if r["signedIn"] is False else r["note"] if r["kind"] == "server" else None)])  # fmt: skip
    print("\nOffline: works without internet, and nothing is sent to anybody. The others get settings, losses and counts, and Yoomi never sees your login.")


def cmd_tools(a):
    """The engine installs and removes. The list and `show` say how each tool and Yoomi work together."""
    if a.action in ("install", "remove") or a.json and a.action == "list":
        return cli.cmd_tools(a)
    rows = api.tools()
    if a.action == "show":
        t = next((t for t in rows if t["id"] == a.tool), None)
        if not t:
            raise Problem(f"Which tool? One of: {', '.join(t['id'] for t in rows)}" if not a.tool else f"No tool named {a.tool}. yoomi tools lists them", "not_found")
        if a.json:
            return show_json(t)
        print(" ".join(filter(None, (t["name"], t["version"]))) + f": {t['label']}\n  {t['what']}\n  {' '.join(filter(None, (t['how'], t['connect'])))}")
        for name, value in (("Tested", t["tested"]), ("Hardware", t["hardware"]), ("Licence", t["license"]), ("Good to know", t["note"]), ("Source", t["link"])):
            if value:
                print(f"  {name}: {value}")
        return None
    rows = [t for t in rows if a.kind in (None, t["kind"])]
    table(rows, [("Tool", lambda t: t["id"]), ("For", lambda t: t["kind"]), ("Version", lambda t: t["version"]), ("What Yoomi does", lambda t: t["label"]),
                 ("Installed", lambda t: cli.human(t["size"]) if t["installed"] else "older version" if t["versions"] else "no" if t["installable"] else None)])  # fmt: skip
    print("\nHow one of them works with Yoomi: yoomi tools show lm-eval")


def cmd_merge(a):
    """The base model and what was trained on it as one model, and the command for each program that serves models."""
    found = api.merged(a.project, a.run)
    if not found:
        task = api.merge(a.project, a.run)
        if a.detach:
            return show_json(task) if a.json else print(f"Started. Follow it with: yoomi tasks watch {task['id']}")
        found = follow(a, task)
    if a.json:
        return show_json(found)
    print(f"{found['folder']}, {cli.human(found['size'])}\n  {found['check']['same']} of {found['check']['questions']} practice answers are the same as before merging")
    print("".join(f"  {n}\n" for n in found["notes"]) + "\n" + "\n\n".join(f"{c['tool']}{'' if c['tried'] else ', not tried by us'}\n" + (f"  {c['note']}\n" if c["note"] else "") + c["command"] for c in found["commands"]))


def line(points):
    return cli.curve([dict(y=y) for _, y in points], "y") or f"{points[0][1]:.4g}"


def cmd_log(a):
    if a.keep:
        kept = api.keep_log(a.project, a.path, a.run, a.adapter, a.name)
        return show_json(kept) if a.json else print(f"{kept['run']} is now next to your own runs")
    found = api.read_log(a.path, a.number)
    if missing := [t for t in (a.number or ()) if t not in found["tags"]]:
        has = ", ".join(found["tags"][:12]) + (" and others" if len(found["tags"]) > 12 else "")
        raise Problem(f"There is no metric {', '.join(missing)} in this log (has: {has})", "not_found")
    if a.run is not None and a.run not in {r["name"] for r in found["runs"]}:
        raise Problem(f"There is no run {a.run} in this log", "not_found")
    if a.json:
        return show_json(found)
    print(f"{found['kind']}, {len(found['runs'])} {'run' if len(found['runs']) == 1 else 'runs'}")
    rows = [(r, tag) for r in found["runs"] if a.run in (None, r["name"]) for tag in found["shown"] if r["name"] in found["series"].get(tag, {})]
    table(rows, [("Run", lambda x: x[0]["name"]), ("Number", lambda x: x[1]), ("Steps", lambda x: x[0]["steps"]), ("From first to last", lambda x: line(found["series"][x[1]][x[0]["name"]]))])
    if left := [t for t in found["tags"] if t not in found["shown"]]:
        print(f"\n{len(left)} more: {', '.join(left[:12])}{' and others' if len(left) > 12 else ''}. Choose with --number NAME")


def cmd_curves(a):
    made = api.write_log(a.project, a.run, a.folder)
    if a.json:
        return show_json(made)
    print(f"{made['file']}\n\n" + "\n\n".join(f"{c['tool']}{', uploads the numbers to your account there' if c['sends'] else ''}\n{c['command']}" for c in made["commands"]))


def cmd_improve(a):
    if a.examples and not a.json:
        name = next((x["name"] for x in api.agents() if x["id"] == a.agent), a.agent)
        print(f"{name} will also get up to {a.examples} practice questions with their answers, and your system prompt.", file=sys.stderr)
    return follow_improvement(a, api.improve(a.project, a.run, a.agent, a.runs, a.minutes, a.goal, a.examples, a.model, a.on, a.effort))


def cmd_carry_on(a):
    return follow_improvement(a, api.carry_on(a.project, a.id))


def follow_improvement(a, task):
    if a.detach:
        return show_json(task) if a.json else print(f"Started. Follow it with: yoomi tasks watch {task['id']}")
    told, shown = 0, not a.json and sys.stderr.isatty()
    line = lambda text="": shown and print(f"\r{text:70}" + ("" if text else "\r"), end="", file=sys.stderr, flush=True)  # noqa: E731
    try:
        while not a.json:
            session = next(s for s in api.improvements(a.project) if s["id"] == task["id"])
            line()
            for r in session["rounds"][told:]:
                changed = ", ".join(f"{k} {v:g}" for k, v in (r["changed"] or {}).items()) or "nothing"
                print(f"{r['run'] or 'No new run'}: {r['reason']}" + (f"\n  Changed: {changed}" if r["run"] else ""), flush=True)
            told = len(session["rounds"])
            if session["state"] not in ("waiting", "running"):
                break
            line(f"  {session['reason']}")
            time.sleep(1)
        result = follow(a, api.task(task["id"]))
    except KeyboardInterrupt:
        print(f"\nStopped watching. It goes on. End it with: yoomi tasks cancel {task['id']}", file=sys.stderr)
        return 130
    return show_json(result) if a.json else print(result["outcome"] + (f"\nNext: yoomi verdict {result['best']}" if result["best"] else ""))


def cmd_improvements(a):
    if a.id:
        if a.round:
            found = api.sent_to_agent(a.project, a.id, a.round)
            return show_json(found) if a.json else print(found["sent"])
        rows = [s for s in api.improvements(a.project) if s["id"] == a.id]
        if not rows:
            raise Problem(f"No improvement called {a.id}", "not_found")
        if a.json:
            return show_json(rows[0])
        for r in rows[0]["rounds"]:
            print(f"{r['n']}. {r['run'] or 'no new run'}: {r['reason']}")
        return print(rows[0]["sentence"] or rows[0]["reason"])
    rows = api.improvements(a.project)
    if a.json:
        return show_json(rows)
    if not rows:
        return print("No improvements yet. Start with: yoomi improve RUN")
    table(rows, [("Improvement", lambda r: r["id"]), ("State", lambda r: r["state"]), ("Agent", lambda r: r["agentName"]), ("From", lambda r: r["startingRun"]),
                 ("Runs", lambda r: len([x for x in r["rounds"] if x["run"]])), ("Best", lambda r: r["best"]), ("Made", lambda r: r["createdAt"][:16])])  # fmt: skip


def cmd_verdict(a):
    if a.run in (kept := api.verdicts(a.project)):
        found = kept[a.run]
    else:
        count = (api.run(a.project, a.run)["rows"] or {}).get("test") or 0
        if not a.yes:
            return show_json(dict(run=a.run, questions=count, started=False)) if a.json else print(
                f"This asks {a.run} its {count} test questions, before and after training. Test questions work once, so do this with the run you have chosen.\nTo go on, add --yes")  # fmt: skip
        found = follow(a, api.verdict(a.project, a.run))
    if a.json:
        return show_json(found)
    print(f"{WORDS[found['verdict']]}. {found['sentence']}\n  Right before training {found['rightBefore']}, after {found['rightAfter']}, of {found['questions']}\n  {found['note']}")


def cmd_computers(a):
    if a.action != "list" and not a.name or a.action == "add" and not a.host:
        raise Problem("For example: yoomi computers add mybox me@192.168.1.20" if a.action == "add" else f"Which computer? For example: yoomi computers {a.action} mybox")
    if a.action == "forget":
        found = api.forget_computer(a.name)
        return show_json(found) if a.json else print(f"{a.name} is forgotten here. Nothing on it was changed")
    rows = [api.add_computer(a.name, a.host)] if a.action == "add" else [api.look_at_computer(a.name)] if a.action == "look" else api.computers()
    if a.json:
        return show_json(rows if a.action == "list" else rows[0])
    if not rows:
        return print("No computers yet. Add one you can reach with ssh: yoomi computers add mybox me@192.168.1.20")
    table(rows, [("Name", lambda r: r["name"]), ("Address", lambda r: r["host"]), ("System", lambda r: r["system"]), ("Cards", lambda r: ", ".join(f"{c['name']} {c['memory'] / 1024:.0f} GB" for c in r["cards"]) or "none"),
                 ("Free space", lambda r: cli.human(r["free"])), ("Seen", lambda r: r["seenAt"][:16]), ("", lambda r: r["trouble"])])  # fmt: skip


def near(path):
    """As short as it can be written in this folder."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return path


def cmd_split(a):
    made = api.split(a.project, a.file, a.method)
    if a.json:
        return show_json(made)
    files = {k: near(v) for k, v in made["files"].items()}
    print(f"Read as: {made['format']}\n" + "".join(f"  {made['rows'][k]:>6,} {what}: {files[k]}\n" for k, what in (("train", "training rows"), ("practice", "practice questions"), ("test", "test questions")))
          + "".join(f"  {n}\n" for n in made["notes"]), end="")  # fmt: skip
    here, small = next((m["name"] for m in api.models() if m["chatTemplate"]), None), api.sample()["model"]
    if not here:
        print(f"First: yoomi models download {small} --yes     (a very small one, or any other base model)")
    print("Next: yoomi new " + " ".join(f"--{k} {shlex.quote(v)}" for k, v in files.items()) + (" --method dpo" if a.method == "dpo" else "") + f" --model {here or small}")


def cmd_pack(a):
    if not a.tool and not a.model:
        raise Problem("Say what to bring, for example: --tool trl --model HuggingFaceTB/SmolLM2-135M-Instruct")
    done = follow(a, api.pack(a.folder, a.tool, a.model))
    return show_json(done) if a.json else print(f"Ready: {done['folder']}, {cli.human(done['size'])}, for {done['computer']}\nCopy it to the other computer and run there: sh install.sh")


def cmd_unpack(a):
    done = follow(a, api.unpack(a.folder))
    return show_json(done) if a.json else print("Installed: " + (", ".join(done["tools"] + done["models"]) or "nothing"))


def parser():
    p = cli.parser()
    p.description = "Your personal agent for AI engineering. An open-source desktop agent for AI research, post-training, inference, and agent development. Run yoomi without a command to open the app."
    sub = next(x for x in p._actions if isinstance(x, argparse._SubParsersAction))
    regression_cli.register(sub)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON")
    common.add_argument("--project", default=".", help="project folder (default: this folder)")

    def add(name, call, text):
        s = sub.add_parser(name, help=text, description=text, parents=[common])
        s.set_defaults(call=call)
        return s

    s = add("auto-improve", cmd_auto_improve, "diagnose agent errors and test local label corrections")
    s.add_argument("baseline", help="recorded agent version")
    s.add_argument("--goal", type=float, default=100, help="target accuracy in percent")
    s.add_argument("--trials", type=int, default=8, help="maximum trials (1–32)")
    s.add_argument("--validation", help="separate version with unseen inputs")
    s.add_argument("--diagnose", action="store_true", help="only group observed failures")
    for name in ("new", "run"):
        sub.choices[name].add_argument("--on", metavar="COMPUTER", help="train on a computer of your own, see: yoomi computers")
    sub.choices["run"].set_defaults(call=cmd_run)
    sub.choices["answer"].set_defaults(call=cmd_answer)
    sub.choices["new"].set_defaults(call=cmd_new, tool=None)
    next(x for x in sub.choices["new"]._actions if x.dest == "tool").help = "default: one that is installed, otherwise the smallest that runs here"
    sub.choices["tools"].set_defaults(call=cmd_tools)
    next(x for x in sub.choices["tools"]._actions if x.dest == "action").choices = ["list", "show", "install", "remove"]
    for x in sub._choices_actions:
        if x.dest == "results":
            x.help = sub.choices["results"].description = "what a file with results holds: lm-eval, Inspect, promptfoo, EvalScope, DeepEval, NeMo Gym, CSV, JSON or JSON Lines"

    s = sub.add_parser("notify", help="send a local notification across projects on this computer")
    s.set_defaults(call=cmd_notify)
    s.add_argument("title")
    s.add_argument("body")
    s.add_argument("--level", choices=["info", "success", "warning", "error"], default="info")
    s.add_argument("--json", action="store_true", help="print JSON")
    s = add("open", cmd_open, "open the window")
    s.add_argument("--port", type=int)
    s.add_argument("--no-browser", action="store_true", help="only print the address")
    s = add("serve", cmd_serve, "let evaluation tools on this computer question your finished runs, in OpenAI's format")
    s.add_argument("run", nargs="?", help="print the commands for this run")
    s.add_argument("--port", type=int)
    s = add("sample", cmd_sample, "write the sample's three files, or start a first run with them")
    s.add_argument("folder", nargs="?", default="sample")
    s.add_argument("--start", action="store_true", help="install a tool and download a small model if they are missing, then train")
    s.add_argument("--tool", choices=[k for k, t in TOOLS.items() if t["label"] == RUNS])
    s = add("servers", cmd_servers, "manage remote GPU model servers without sending requests")
    s.add_argument("action", nargs="?", choices=["list", "add", "forget"], default="list")
    s.add_argument("name", nargs="?", help="display name to add, or agent ID to forget")
    s.add_argument("--base-url", help="HTTPS API base or local SSH forward, including /v1")
    s.add_argument("--model", help="model ID on the server")
    s.add_argument("--key-env", help="optional environment variable name beginning with YOOMI_GPU_ (legacy BLUEFOLD_GPU_ is also supported)")
    s = add("agents", cmd_agents, "plan runs with a fixed plan, a coding agent, or a local or remote model")
    s.add_argument("action", nargs="?", choices=["list", "models", "usage", "test"], default="list", help="models: which ones it offers. usage: how much of your plan is used. Both ask the agent's own program")
    s.add_argument("agent", nargs="?")
    s.add_argument("--model", help="a model of that agent, by its own name")
    s.add_argument("--effort", choices=LEVELS, help="how hard it thinks, if the model can choose")
    s = add("improve", cmd_improve, "plan the next runs from the numbers so far, and train them")
    s.add_argument("run", help="the run to start from")
    s.add_argument("--agent", default="fixed", help="who plans, see: yoomi agents (default: a fixed plan without AI, which works offline)")
    s.add_argument("--runs", type=int, default=3, help="at most this many new runs (default 3)")
    s.add_argument("--minutes", type=float, default=60, help="for all of them together (default 60)")
    s.add_argument("--goal", default="", help="what matters to you, in your own words. It is sent to the agent")
    s.add_argument("--examples", type=int, default=0, help="also send up to this many practice questions with their answers, and your system prompt (default 0)")
    s.add_argument("--model", help="a model of that agent, see: yoomi agents models AGENT")
    s.add_argument("--effort", choices=LEVELS, help="how hard it thinks, if the model can choose")
    s.add_argument("--on", metavar="COMPUTER", help="train on a computer of your own")
    s.add_argument("--detach", action="store_true", help="return at once")
    s = add("carry-on", cmd_carry_on, "go on with an improvement that was stopped or interrupted")
    s.add_argument("id", help="see: yoomi improvements")
    s.add_argument("--detach", action="store_true", help="return at once")
    s = add("improvements", cmd_improvements, "what agents have planned in this project, and what they were sent")
    s.add_argument("id", nargs="?")
    s.add_argument("--round", type=int, help="print the exact text that was sent in this round")
    s = add("verdict", cmd_verdict, "is this run really better? Uses its test questions, once")
    s.add_argument("run")
    s.add_argument("--yes", action="store_true", help="use the test questions")
    s = add("merge", cmd_merge, "make one whole model of a finished run, for Ollama, vLLM and other programs that serve models")
    s.add_argument("run")
    s.add_argument("--detach", action="store_true", help="return at once")
    s = add("curves", cmd_curves, "write the numbers of a run as a TensorBoard file, and show how other tools open it")
    s.add_argument("run")
    s.add_argument("--folder", help="where to (default: tensorboard/ in the project folder)")
    s = add("log", cmd_log, "read the log of another training tool: TensorBoard, MLflow, Trackio, trainer_state.json, JSON Lines or CSV")
    s.add_argument("path", help="a file, or a folder with logs. It is not changed")
    s.add_argument("--number", action="append", metavar="NAME", help="show this number, for example train/loss. Repeat it for more")
    s.add_argument("--keep", action="store_true", help="bring a run of it into the project, next to your own")
    s.add_argument("--run", help="which run, if there is more than one")
    s.add_argument("--adapter", help="with --keep: the folder with adapter_config.json and adapter_model.safetensors")
    s.add_argument("--name", default="", help="with --keep: a note to yourself")
    s = add("split", cmd_split, "one file of examples (OpenAI, ShareGPT, Alpaca, Label Studio, Argilla, CSV and others) into training, practice and test")
    s.add_argument("file")
    s.add_argument("--method", choices=["sft", "dpo"], default="sft")
    s = add("pack", cmd_pack, "make a folder that brings Yoomi, tools and models to a computer without internet")
    s.add_argument("folder", help="a new folder, for example on a USB drive")
    s.add_argument("--tool", action="append", default=[], help="a training tool to bring. Repeat it for more")
    s.add_argument("--model", action="append", default=[], metavar="NAME[@REVISION]", help="a base model to bring. Repeat it for more")
    s = add("unpack", cmd_unpack, "install the tools and models of such a folder, without internet")
    s.add_argument("folder")
    s = add("computers", cmd_computers, "computers of your own with a graphics card, reached with ssh")
    s.add_argument("action", nargs="?", choices=["list", "add", "look", "forget"], default="list")
    s.add_argument("name", nargs="?")
    s.add_argument("host", nargs="?", help="as for ssh, for example me@192.168.1.20")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "regression":
        return regression_cli.main(argv[1:])
    # The engine's own main shows errors; it only has to know the longer list of commands.
    cli.parser, before = parser_with(cli.parser), cli.parser
    try:
        return cli.main(argv or ["open"])
    finally:
        cli.parser = before


def parser_with(engine):
    def made():
        cli.parser = engine
        return parser()

    return made


__all__ = ["main", "print_answers"]

if __name__ == "__main__":
    sys.exit(main())
