"""Private training transport. Launched with the reviewed project's Python."""

import json
import os
import socket
import sys
from types import ModuleType

REQUEST_LIMIT = 16 * 1024 * 1024


def limit(action):
    return 8 * 1024 * 1024 if action == "export_model" else 128 * 1024


def encode(value, maximum):
    message = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    if len(message) > maximum:
        raise ValueError
    return message


def decode(data):
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        return None


def _load(root, relative, source):
    path = os.path.join(root, relative)
    # No existing bytecode may shadow the source just reviewed. Imports
    # resolve relative to the trainer and its project using the selected venv.
    sys.pycache_prefix = os.getcwd()
    sys.path[:0] = [os.path.dirname(path), root]
    name = ".".join(relative.split("/")[:-1] + ["__yoomi_trainer__"])
    module = ModuleType(name)
    module.__file__ = path
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(source.removeprefix("\ufeff"), path, "exec"), vars(module))
    return module


def _owner(model):
    return getattr(model, "__self__", model)


def serve(channel):
    models = {}
    serial = 0
    with channel.makefile("rb") as stream:
        while packet := stream.readline(REQUEST_LIMIT + 1):
            if len(packet) > REQUEST_LIMIT:
                return
            action, *args = decode(packet)
            value = None
            try:
                if action == "load":
                    trainer = _load(*args)
                elif action == "train":
                    predictor = trainer.train(*args)
                    if any(_owner(predictor) is _owner(obj) for obj in models.values()):
                        channel.sendall(b'{"error":"reused"}\n')
                        continue
                    if not callable(predictor):
                        raise TypeError
                    serial += 1
                    models[serial] = predictor
                    value = serial
                    del predictor
                elif action == "release":
                    del models[args[0]]
                elif action == "predict":
                    value = models[args[0]](args[1])
                elif action == "propose" and hasattr(trainer, "propose"):
                    value = trainer.propose(args[0])
                elif action == "export_model" and hasattr(trainer, "export_model"):
                    value = trainer.export_model(models[args[0]])
            except Exception:
                channel.sendall(b'{"error":"callback"}\n')
                return
            try:
                if (action == "predict" and (not isinstance(value, dict) or "response" not in value)
                        or action in ("propose", "export_model") and value is not None and not isinstance(value, dict)):
                    raise ValueError
                channel.sendall(encode(dict(result=value), limit(action)))
            except (RecursionError, TypeError, ValueError):
                channel.sendall(b'{"error":"reply"}\n')
                return


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv.pop())) as channel:
        channel.set_inheritable(False)
        serve(channel)
