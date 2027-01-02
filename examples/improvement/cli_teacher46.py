"""Matched menu and documentation trials on two frozen local Qwen models."""

import hashlib
import math
import secrets
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from . import cli_reflector as lm
from . import cli_review_trial as review
from .cli_signals43 import _digest, _inputs

SMALL = "183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4"
LARGE = review.MODEL
MODELS = {SMALL: "Qwen2.5-1.5B", LARGE: "Qwen3-8B"}
_MENU = lm.Local(replay=[])
OPTIONS = _MENU.options

# A fixed synopsis of public CLI help in bluefold/cli.py and
# bluefold/engine/cli.py. Keep this separate from requests and grades.
DOCS = """Command reference
tasks list, watch or cancel background installs, downloads and answers.
agents models, usage and test apply to planners. tokens counts question text.
settings describes available parameters. limit changes a run's time budget.
sample writes tutorial files. split converts a single collection into three files.
check reads three files. new makes a job directory. run starts training.
watch RUN --once prints status and all metrics. runs lists the run inventory.
import --to RUN --answers FILE adds answers. answer RUN generates them.
set-test assigns questions. release grants access. verdict uses a final test.
results FILE inspects one report. compare OLD NEW computes a relative result.
comparisons lists saved analyses. regression checks two agent versions for failures.
improve plans trials. carry-on resumes them. improvements reports plan history.
log PATH reads another tool's metrics. curves RUN writes TensorBoard data.
pack creates a bundle. unpack installs it. merge produces standalone weights.
computers manages SSH hosts. servers registers remote endpoints. serve starts an API."""


def prompt(text, docs: bool):
    """Return the exact same one-letter prompt for a teacher or a student."""
    if type(docs) is not bool or not isinstance(text, str) or not text.strip():
        raise ValueError("Use a text request and a boolean documentation switch.")
    system = lm.INITIAL + "\n" + _MENU.menu
    return lm._chat(system + ("\n" + DOCS if docs else ""), text)


@contextmanager
def _server(server, model):
    """Bind a single offline slot to loopback and reuse its system prefix."""
    with tempfile.TemporaryDirectory() as tmp:
        token = secrets.token_urlsafe(32)
        key = Path(tmp) / "api-key"
        key.write_text(token + "\n", encoding="utf-8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = [
            str(server.resolve()),
            "--offline",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model",
            str(model.resolve()),
            "--ctx-size",
            str(lm.CONTEXT),
            "--parallel",
            "1",
            "--api-key-file",
            str(key),
            "--no-webui",
            "--cache-ram",
            "0",
            "--n-gpu-layers",
            "all",
        ]
        proc = subprocess.Popen(args, env={"HOME": tmp, "PATH": "/usr/bin:/bin"})
        try:
            until = time.monotonic() + 90
            while time.monotonic() < until and proc.poll() is None:
                connection = HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    connection.request("GET", "/health")
                    if connection.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    connection.close()
                time.sleep(0.2)
            else:
                raise RuntimeError("The offline teacher did not start.")
            yield lm.Local((port, token))
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _payload(text, docs):
    return dict(
        prompt=prompt(text, docs),
        cache_prompt=True,
        temperature=0,
        seed=42,
        grammar="root ::= [A-Za-l]",
        n_predict=1,
    )


def _record(client, text, docs):
    payload = _payload(text, docs)
    measurement = client._request(payload)
    answer = measurement.pop("answer")
    if answer not in OPTIONS:
        raise ValueError("Expected a single permitted letter.")
    return dict(
        label=OPTIONS[answer],
        ms=1000 * measurement.pop("seconds"),
        promptSHA256=_digest(payload),
        **measurement,
    )


def _check(record, text, docs):
    if (
        not isinstance(record, dict)
        or record.keys()
        != {
            "label",
            "ms",
            "promptSHA256",
            "inputTokens",
            "computedTokens",
            "outputTokens",
        }
        or record["promptSHA256"] != _digest(_payload(text, docs))
        or record["label"] not in OPTIONS.values()
        or type(record["ms"]) not in (int, float)
        or not math.isfinite(record["ms"])
        or record["ms"] <= 0
        or any(
            type(record[k]) is not int
            for k in ("inputTokens", "computedTokens", "outputTokens")
        )
        or not 0 < record["computedTokens"] <= record["inputTokens"] < lm.CONTEXT
        or record["outputTokens"] != 1
    ):
        raise ValueError("Changed teacher prompt, response or cost.")


_WARMUP = "Choose one letter."


def verify(doc, rows):
    """Check request order, prompt and cost integrity without loading weights."""
    _inputs(rows)
    if (
        not isinstance(doc, dict)
        or doc.keys()
        != {
            "model",
            "modelSHA256",
            "docs",
            "requestsSHA256",
            "records",
            "warmup",
            "digest",
        }
        or type(doc["docs"]) is not bool
        or doc["modelSHA256"] not in MODELS
        or MODELS[doc["modelSHA256"]] != doc["model"]
        or doc["requestsSHA256"] != _digest(rows)
        or not isinstance(doc["records"], dict)
        or doc["records"].keys() != {row["id"] for row in rows}
    ):
        raise ValueError("Changed model, documentation mode or requests.")
    _check(doc["warmup"], _WARMUP, doc["docs"])
    for row in rows:
        _check(doc["records"][row["id"]], row["input"], doc["docs"])
    if doc["digest"] != _digest({k: v for k, v in doc.items() if k != "digest"}):
        raise ValueError("Teacher recording changed.")
    return doc["records"]


def collect(rows, server, model, *, docs: bool):
    """Collect one prediction for every unlabelled request, after one warmup."""
    _inputs(rows)
    prompt(_WARMUP, docs)
    model = Path(model)
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest not in MODELS:
        raise ValueError("Use a pinned teacher model.")
    with _server(Path(server), model) as client:
        warmup = _record(client, _WARMUP, docs)
        records = {r["id"]: _record(client, r["input"], docs) for r in rows}
    doc = dict(
        model=MODELS[digest],
        modelSHA256=digest,
        docs=docs,
        requestsSHA256=_digest(rows),
        warmup=warmup,
        records=records,
    )
    doc["digest"] = _digest(doc)
    verify(doc, rows)
    return doc
