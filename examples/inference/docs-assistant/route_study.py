"""Reproduce the desktop agent routing comparison with two local GGUF files."""

import argparse
import json
import os
import subprocess
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from yoomi import api

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
MODELS = ("Qwen2.5-1.5B-Instruct", "Qwen3-8B")
DATA = ROOT / "site/assets/cli-study.json"


def tasks():
    # Classify only the question using the same function as Home, before adding the common CLI reference.
    rows = json.loads(DATA.read_text())["fresh"]
    classify = """
        import fs from 'node:fs'
        import { homePurpose } from './ui/src/lib/agent-routing.ts'
        console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, 'utf8')).map(homePurpose)))
    """
    categories = subprocess.check_output(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", classify],
        text=True, input=json.dumps([r["prompt"] for r in rows]), cwd=ROOT,
    )
    catalog = (HERE / "commands.txt").read_text().strip()
    return [dict(id=r["id"], task=task, expected=r["expected"], prompt=f"{catalog}\n\nQuestion: {r['prompt']}")
            for r, task in zip(rows, json.loads(categories), strict=True)]


def generate(model, key, messages, schema):
    from llama_cpp import LlamaGrammar

    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    text += "<|im_start|>assistant\n"
    if key == MODELS[1]:
        text += "<think>\n\n</think>\n\n"
    grammar = LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)
    result = model(text, temperature=0, max_tokens=32, grammar=grammar, stop=["<|im_end|>"])
    return dict(choices=[dict(message=dict(content=result["choices"][0]["text"]))], usage=result["usage"])


def compare(models, folder):
    # Serve the local models through Yoomi's normal server adapter. No cloud fallback or user settings.
    class Local(BaseHTTPRequestHandler):
        def send(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/v1/models":
                return self.send_error(404)
            self.send(dict(data=[dict(id=name) for name in MODELS]))

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name = body["model"]
            schema = body["response_format"]["json_schema"]["schema"]
            self.send(generate(models[name], name, body["messages"], schema))

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Local) as server:
        address = f"http://127.0.0.1:{server.server_port}/v1"
        (folder / "agents.json").write_text(json.dumps({"local-qwen": {"address": address}}))
        targets = [dict(agent="local-qwen", model=name, account=None, effort=None) for name in MODELS]
        api.set_agent_routing([dict(target=targets[0], tasks=["analysis", "draft"]),
                               dict(target=targets[1], tasks=["improve", "trial", "research", "review", "code"])],
                              automatic=True)
        preview = api.agent_routing_preview(tasks(), targets, preferred=targets[0])
        print("Frozen selection", Counter(r["selected"] for r in preview["cases"]), flush=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            return api.run_routing_evaluation(preview["id"], approved=True)
        finally:
            server.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("large", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    from llama_cpp import Llama

    with tempfile.TemporaryDirectory() as folder:
        os.environ["BLUEFOLD_HOME"] = folder
        models = {}
        for key, path in zip(MODELS, [args.small, args.large], strict=True):
            model = Llama(model_path=str(path), n_ctx=2048, n_gpu_layers=-1, n_batch=512, verbose=False, seed=42)
            models[key] = model
            generate(model, key, [dict(role="user", content="Say ready.")],
                     dict(type="object", properties={"answer": {"type": "string"}}, required=["answer"]))
            print("Ready", key, flush=True)
        run = compare(models, Path(folder))
        with args.output.open("x") as f:
            json.dump(run["record"], f, indent=2)
            f.write("\n")
        print(json.dumps({k: v for k, v in run["report"].items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
