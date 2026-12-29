"""The whole way with the network switched off, on a Mac: install from a kit, train, plan, compare, ask, make one model, open the window and question a run from outside.

    loopomi pack KIT --tool mlx-lm --model HuggingFaceTB/SmolLM2-135M-Instruct
    python checks/offline.py KIT [TOOL]     MLX-LM, or another tool that is in the kit

Every command runs in a sandbox that only lets it reach this computer, with a new home folder, so nothing that is already
installed can help. It trains the small sample up to three times, which takes a few minutes. macOS does not let a program in a
sandbox start `ps`, so a small helper outside runs it for them.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import quiet  # noqa: E402

RULES = '(version 1)(allow default)(deny network-outbound)(allow network-outbound (remote ip "localhost:*"))'


class Processes(BaseHTTPRequestHandler):
    def do_POST(self):
        asked = self.rfile.read(int(self.headers["Content-Length"])).decode().split("\n")
        out = subprocess.run(["/bin/ps", *asked], capture_output=True, env={"LC_ALL": "C"}).stdout
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def main(kit, tool_id="mlx-lm"):
    place = Path(tempfile.mkdtemp(prefix="bluefold-offline-"))
    home, bin_ = place / "home", place / "bin"
    home.mkdir()
    bin_.mkdir()
    helper = HTTPServer(("127.0.0.1", 0), Processes)
    threading.Thread(target=helper.serve_forever, daemon=True).start()
    (bin_ / "ps").write_text(f"#!/bin/sh\nIFS='\n'\nexec /usr/bin/curl -s --data-binary \"$*\" http://127.0.0.1:{helper.server_port}/\n")
    (bin_ / "ps").chmod(0o755)
    env = dict(HOME=str(home), PATH=f"{bin_}:/usr/bin:/bin:/usr/sbin:/sbin", TMPDIR=os.environ.get("TMPDIR", "/tmp"), LANG="en_US.UTF-8")
    times = {}

    def run(name, *command, fails=False):
        began = time.monotonic()
        done = subprocess.run(["/usr/bin/sandbox-exec", "-p", RULES, *map(str, command)], cwd=place, env=env, capture_output=True, text=True, timeout=3600)
        times[name] = round(time.monotonic() - began, 1)
        if (done.returncode != 0) != fails:
            raise SystemExit(f"{name} ended with {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        print(f"{name}: {times[name]} s", flush=True)
        return done.stdout

    for address in ("https://pypi.org/", "https://huggingface.co/", "http://1.1.1.1/"):
        run(f"{address} cannot be reached", "/usr/bin/curl", "-sS", "--max-time", 5, address, fails=True)
    run("install", "/bin/sh", Path(kit).absolute() / "install.sh")
    tool = home / ".local/bin/loopomi"

    def ft(name, *command):
        return json.loads(run(name, tool, *command, "--json").strip().splitlines()[-1])

    print("  " + run("version", tool, "--version").strip())
    assert [a["id"] for a in ft("agents", "agents") if a["installed"] and a["offline"]] == ["fixed"]
    quiet.wait()
    first = ft("first run", "sample", "--start", "--tool", tool_id)["run"]
    run("watch", tool, "watch", first)
    done = ft("improve", "improve", first, "--runs", 2, "--minutes", 20)
    print("  " + done["sentence"])
    found = ft("verdict", "verdict", done["best"], "--yes")
    print("  " + found["sentence"])
    print("  " + run("ask", tool, "ask", "My parcel has not arrived yet", "--run", done["best"]).strip())
    whole = ft("one whole model", "merge", done["best"])
    print(f"  {whole['check']['same']} of {whole['check']['questions']} answers are the same as before")
    curves = ft("curves as a TensorBoard file", "curves", done["best"])
    read = ft("read that file", "log", curves["folder"])
    assert read["kind"] == "TensorBoard" and read["runs"][0]["name"] == done["best"]

    window = subprocess.Popen(["/usr/bin/sandbox-exec", "-p", RULES, str(tool), "open", "--no-browser"], cwd=place, env=env, stdout=subprocess.PIPE, text=True)
    try:
        address = re.search(r"http://\S+", window.stdout.readline())[0]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor())
        page = opener.open(address, timeout=10).read().decode()

        def call(name, **given):
            asked = urllib.request.Request(f"{address.split('?')[0]}api/{name}", json.dumps(given).encode(), {"Content-Type": "application/json"})
            return json.loads(opener.open(asked, timeout=30).read())

        shown = call("runs", project=str(place))
        assert "<title>Loopomi" in page and [r["run"] for r in shown] == [first, *done["runs"]]
        print("window: answers")
        asked = call("endpoint", project=str(place), run=done["best"])
        body = json.dumps(dict(model=asked["model"], messages=[dict(role="user", content="My parcel has not arrived yet")])).encode()
        said = urllib.request.Request(asked["address"] + "/chat/completions", body, {"Content-Type": "application/json", "Authorization": f"Bearer {asked['key']}"})
        print("another program asked:", json.loads(opener.open(said, timeout=120).read())["choices"][0]["message"]["content"])
    finally:
        window.terminate()
    for r in shown:
        print(f"  {r['run']} {r['state']}, {r['answers']['practice']['matches']} of {r['answers']['practice']['rows']} practice answers right, {r['userNote'] or 'first run'}")
    print(json.dumps(dict(folder=str(place), seconds=times)))


if __name__ == "__main__":
    main(*sys.argv[1:])
