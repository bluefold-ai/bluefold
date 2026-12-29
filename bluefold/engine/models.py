"""Base models: which are here, where they are, and downloading one.

Models are kept in the layout of the Hugging Face cache, so every tool finds them:
https://huggingface.co/docs/huggingface_hub/guides/manage-cache
"""

import contextlib
import functools
import hashlib
import http.client
import json
import math
import os
import queue
import re
import shutil
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

from . import Problem, __version__, device, tasks, thinking
from .files import digest, home, human, locked, read_json, sha, write_json

# What a model needs. Weights in older formats can run code when they are opened, so only safetensors are used.
WANTED = re.compile(r"(?!consolidated)[^/]+\.(safetensors|json|jinja|txt|model)|README\.md")
KNOWN = re.compile(r"[\w.-]+(/[\w.-]+)?", re.ASCII)  # the tools refuse other letters


def cache():
    """https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables"""
    base = os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface"
    return Path(os.environ.get("HF_HUB_CACHE") or Path(base) / "hub").expanduser()


def added():
    return read_json(home() / "models/added.json", {})


def model_folder(model, revision, root=None):
    return (root or home() / "models") / ("models--" + model.replace("/", "--")) / "snapshots" / revision


def link_model(model, revision, source):
    """Show an existing model folder to the tools without copying or changing it."""
    link = model_folder(model, revision)
    if link.parent.resolve() == Path(source).absolute().parent.resolve():
        return
    with locked(home() / "models/.lock"):
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() == Path(source).resolve():
                return
            link.unlink()
        elif link.exists():
            return
        link.symlink_to(Path(source).resolve(), target_is_directory=True)


def complete(folder):
    """A cache can hold a model's small files without its weights, or only some of them."""
    if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
        return False
    with contextlib.suppress(ValueError, AttributeError):
        parts = (read_json(folder / "model.safetensors.index.json") or {}).get("weight_map", {})
        return all((folder / name).is_file() for name in set(parts.values()))
    return False


def checked_revision(revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise Problem("The revision must be the full 40-character commit, so the same model is used everywhere")
    return revision


def find_model(model=None, revision=None, source=None):
    """(name, revision, folder or None). A snapshot folder names its own model and revision."""
    if source:
        source = Path(source)
        if not complete(source):
            raise Problem(f"No complete model in {source}: it needs config.json and safetensors files")
        parts = source.absolute().parts
        if len(parts) > 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
            model = model or parts[-3][8:].replace("--", "/")
            revision = revision or parts[-1]
        elif not (model and revision):
            made = add(source, model)
            model, revision = made["name"], made["revision"]
    if not model or not revision:
        raise Problem("Give the model's name and its revision (the full commit), or the folder it is in")
    checked_revision(revision)
    if not source:
        source = next((f for root in (home() / "models", cache()) if complete(f := model_folder(model, revision, root))), None)
    return model, revision, source


def here(model, revision, source=None):
    """The folder of a model that has to be on this computer, unchanged."""
    model, revision, source = find_model(model, revision, source)
    if not source:
        raise Problem(f"The base model {model} is not on this computer", "not_found")
    mark = added().get(f"{model}@{revision}")
    if mark and contents(Path(mark["folder"])) != revision:
        raise Problem(f"The files of {model} were changed after it was added. Add the folder again", "changed")
    link_model(model, revision, source)
    return model, revision, Path(source)


def template(source):
    """https://huggingface.co/docs/transformers/v5.27.0/en/chat_templating"""
    if (source / "chat_template.jinja").is_file():
        return (source / "chat_template.jinja").read_text(encoding="utf-8")
    config = read_json(source / "tokenizer_config.json", {})
    found = config.get("chat_template")
    if isinstance(found, list):
        found = next((t["template"] for t in found if t["name"] == "default"), None)
    if not found:
        raise Problem("This model has no chat template. Give one as a Jinja file")
    return found


def tokens(source):
    """The model's special tokens by name. Transformers hands them to every template: special_tokens_map in
    https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/tokenization_utils_base.py"""
    found = {**read_json(source / "special_tokens_map.json", {}), **read_json(source / "tokenizer_config.json", {})}
    text = {k: v.get("content") if isinstance(v, dict) else v for k, v in found.items() if k.endswith("_token")}
    return {k: v for k, v in text.items() if isinstance(v, str)}


def shown(source, think=False):
    """(chat template, "on", "off" or None): the model's own, with thinking switched off unless `think`."""
    return thinking.settle(template(source), tokens(source), think)


def parameters(source):
    """How many numbers the model has, from the heads of its safetensors files."""
    size = 0
    shapes = {}
    for f in source.glob("*.safetensors"):
        if not WANTED.fullmatch(f.name):
            continue
        size += f.stat().st_size
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError, struct.error), f.open("rb") as data:
            head = json.loads(data.read(min(struct.unpack("<Q", data.read(8))[0], 100_000_000)))
            shapes.update({name: math.prod(x["shape"]) for name, x in head.items() if name != "__metadata__"})
    if read_json(source / "config.json", {}).get("tie_word_embeddings") and any("embed_tokens" in name for name in shapes):
        shapes.pop("lm_head.weight", None)  # the same numbers, stored twice
    return sum(shapes.values()) or size // 2


def longest(source):
    """The most tokens the model was made for, if its config says so."""
    config = read_json(source / "config.json", {})
    return config.get("max_position_embeddings") or (config.get("text_config") or {}).get("max_position_embeddings")


def license_of(source):
    """From the front of the model's README: https://huggingface.co/docs/hub/model-cards#model-card-metadata"""
    with contextlib.suppress(OSError, ValueError, yaml.YAMLError, AttributeError):
        text = (source / "README.md").read_text(encoding="utf-8")
        found = yaml.safe_load(text.split("---")[1]) if text.startswith("---") else {}
        name = found.get("license")
        return found.get("license_name") or name if name == "other" else name
    return None


def describe(model, revision, source, origin):
    source = Path(source)
    has = True
    try:
        template(source)
    except (Problem, ValueError):
        has = False
    size = sum(f.stat().st_size for f in source.iterdir() if f.is_file())
    return dict(name=model, revision=revision, size=size, license=license_of(source) or read_json(home() / "models/licenses.json", {}).get(f"{model}@{revision}"),
                chatTemplate=has, maxTokens=longest(source), parameters=(count := parameters(source)), trainingMemory=device.memory(count), folder=str(source), ready=True, **{"from": origin})


def listing():
    result = {}
    for key, mark in added().items():
        model, revision = key.rsplit("@", 1)
        if complete(Path(mark["folder"])):
            result[key] = describe(model, revision, mark["folder"], "added")
    for root, origin in ((home() / "models", "downloaded"), (cache(), "cache")):
        for folder in sorted(root.glob("models--*/snapshots/*")):
            model, revision = folder.parts[-3][8:].replace("--", "/"), folder.name
            if f"{model}@{revision}" not in result and re.fullmatch(r"[0-9a-f]{40}", revision) and complete(folder):
                result[f"{model}@{revision}"] = describe(model, revision, folder.resolve() if folder.is_symlink() else folder, "added" if folder.is_symlink() else origin)
    return sorted(result.values(), key=lambda m: m["name"].lower())


def contents(source):
    """A revision for a folder that has none: from its small files, and from the size, layout and ends of its weights.
    Reading only the ends keeps this quick for a model of many gigabytes."""
    found = {}
    for f in sorted(source.iterdir()):
        if not f.is_file() or not WANTED.fullmatch(f.name):
            continue
        if f.suffix != ".safetensors":
            found[f.name] = sha(f)
            continue
        h, size = hashlib.sha256(), f.stat().st_size
        with f.open("rb") as data:
            head = min(struct.unpack("<Q", data.read(8).ljust(8, b"\0"))[0], 100_000_000)
            h.update(data.read(head + (1 << 20)))
            data.seek(max(0, size - (1 << 20)))
            h.update(data.read())
        found[f.name] = [size, h.hexdigest()]
    return digest(found)[:40]


def add(folder, name=None):
    source = Path(folder).expanduser().absolute()
    if not source.is_dir():
        raise Problem(f"No folder at {source}", "not_found")
    if not complete(source):
        raise Problem(f"No complete model in {source}: it needs config.json and safetensors files")
    if source.parent.name == "snapshots" and source.parent.parent.name.startswith("models--") and re.fullmatch(r"[0-9a-f]{40}", source.name):
        name, revision = name or source.parent.parent.name[8:].replace("--", "/"), source.name
    else:
        name, revision = name or "local/" + (re.sub(r"([-.])[-.]+", r"\1", re.sub(r"[^\w.-]+", "-", source.name, flags=re.ASCII)).strip("-.") or "model"), contents(source)
        if not KNOWN.fullmatch(name) or "--" in name or ".." in name:
            raise Problem("A model name may hold letters, numbers, dots and dashes, with one slash")
        with locked(home() / "models/.lock"):
            write_json(home() / "models/added.json", {**added(), f"{name}@{revision}": {"folder": str(source)}})
    link_model(name, revision, source)
    return describe(name, revision, source, "added")


# Downloading. Written with Python's own library, because the core has few dependencies.
# Addresses and fields: https://github.com/huggingface/huggingface_hub/blob/v2.8.0/src/huggingface_hub/hf_api.py
# (model_info with files_metadata: siblings[].rfilename, size, blobId, lfs.sha256; gated; sha; cardData.license)


def endpoint():
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def token():
    """The login this user already has. Read each time, never kept or shown.
    https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hftoken"""
    if found := os.environ.get("HF_TOKEN", "").strip():
        return found
    base = os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface"
    with contextlib.suppress(OSError):
        return Path(os.environ.get("HF_TOKEN_PATH") or Path(base) / "token").expanduser().read_text().strip() or None
    return None


class SameHost(urllib.request.HTTPRedirectHandler):
    """Files are handed out by another host. The login only goes along while the host stays the same."""

    def redirect_request(self, req, *args):
        new = super().redirect_request(req, *args)
        if new and "Authorization" in req.unredirected_hdrs and urllib.parse.urlsplit(new.full_url)[:2] == urllib.parse.urlsplit(req.full_url)[:2]:
            new.add_unredirected_header("Authorization", req.unredirected_hdrs["Authorization"])
        return new


def fetch(url, start=0, page=None):
    req = urllib.request.Request(url, headers={"User-Agent": f"loopomi/{__version__}"})
    host = urllib.parse.urlsplit(url)
    if (key := token()) and (host.scheme == "https" or host.hostname in ("127.0.0.1", "localhost")):
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    if start:
        req.add_header("Range", f"bytes={start}-")
    try:
        return urllib.request.build_opener(SameHost).open(req, timeout=30)
    except urllib.error.HTTPError as e:
        e.close()
        # Without a login the real server answers 401 for a name that does not exist, and gives no code. Seen on 2026-12-23.
        why = e.headers.get("X-Error-Code")
        if why == "GatedRepo" or e.code == 403 and why != "RepoNotFound":
            how = "Ask for access on its page" if key else "Ask for access on its page, then log in on this computer with: hf auth login"
            raise Problem(f"This model needs its owner's permission. {how}", "needs_permission", link=page) from None
        if why == "RevisionNotFound":
            raise Problem("This model has no such revision", "not_found", link=page) from None
        if why == "EntryNotFound":
            raise Problem("The model server does not have this file of the model", "not_found", link=page) from None
        if e.code in (401, 404):
            name = urllib.parse.urlsplit(page or "").path.strip("/")
            how = "your login does not open one" if key else "a private one needs a login: hf auth login"
            raise Problem(f"There is no public model called {name}, and {how}", "not_found", link=page) from None
        if e.code == 416:
            raise
        raise Problem(f"The model server answered with error {e.code}. Try again later", "no_internet", link=page) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        cause = getattr(e, "reason", e)
        if isinstance(cause, ssl.SSLError):
            raise Problem("The connection to the model server is not secure, so nothing was downloaded", "no_internet", detail=str(cause)) from None
        raise Problem("The model server cannot be reached. Check the internet connection", "no_internet", detail=str(cause)) from None


SEARCH_LIMIT = 32


def _public_models(query, timeout):
    params = urllib.parse.urlencode(dict(search=query, filter="safetensors", sort="downloads", direction=-1, limit=SEARCH_LIMIT, expand="library_name"))
    request = urllib.request.Request(f"{endpoint()}/api/models?{params}", headers={"User-Agent": f"loopomi/{__version__}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(256_001)
        if len(body) > 256_000 or not isinstance(rows := json.loads(body), list):
            raise ValueError
    except urllib.error.HTTPError as exc:
        exc.close()
        raise Problem(f"Model search returned error {exc.code}. Try again later or enter the full model ID", "no_internet") from None
    except (OSError, http.client.HTTPException):
        raise Problem("Model search is unavailable. Check your connection or enter the full model ID", "no_internet") from None
    except (ValueError, RecursionError):
        raise Problem("Model search returned an unreadable response. Try again or enter the full model ID", "tool_failed") from None

    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("id") or row.get("modelId")
        if not isinstance(name, str) or not KNOWN.fullmatch(name) or ".." in name or "--" in name or name.endswith(".git"):
            continue
        if any(len(part) > 96 or part.startswith((".", "-")) or part.endswith((".", "-")) for part in name.split("/")):
            continue
        yield name, row.get("library_name") == "transformers"


def _near_family(term, name):
    """A single missing, extra, mistyped or transposed letter in a family name."""
    family = re.split("[^a-z]", name.rsplit("/", 1)[-1].lower(), maxsplit=1)[0]
    if abs(len(term) - len(family)) > 1 or len(family) < 3:
        return False
    for i, (a, b) in enumerate(zip(term, family, strict=False)):
        if a != b:
            if len(term) != len(family):
                longer, shorter = sorted((term, family), key=len, reverse=True)
                return longer[i + 1 :] == shorter[i:]
            return term[i + 1 :] == family[i + 1 :] or term[i : i + 2][::-1] + term[i + 2 :] == family[i:]
    return True


def search(query):
    """Public suggestions only. Keep the user's login and the exact revision lookup out of typeahead requests."""
    query = query.strip() if isinstance(query, str) else ""
    if len(query) > 200 or not re.fullmatch(r"[\w.-][\w. -]*(?:/[\w. -]*)?", query, re.ASCII) or ".." in query or query.startswith("./"):
        return []

    def compact(value):
        return re.sub("[^a-z0-9]", "", value.lower())

    if len(compact(query)) < 2:
        return []
    if os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE"):
        raise Problem("Model search is offline. Turn off HF_HUB_OFFLINE to search Hugging Face", "no_internet")

    # Prefer the exact repository, then the model name and prefix, keeping download order for ties.
    owner, _, model = query.lower().rpartition("/")
    term = compact(model)
    matches = {}

    def rank(name, transformers):
        base = compact(name.rsplit("/", 1)[-1])
        return name.lower() != query.lower(), term != base, not base.startswith(term), not name.lower().startswith(term + "/"), not transformers, term not in base

    for name, transformers in _public_models(query, timeout=5):
        if not owner or name.lower().startswith(owner + "/"):
            matches.setdefault(name.lower(), (rank(name, transformers), name))

    # One shorter, anonymous lookup when the Hub missed a family. Never correct an explicit owner or model ID.
    direct = [name for _, name in sorted(matches.values(), key=lambda match: match[0])[:8]]
    if re.fullmatch("[a-z]{3,16}", query.lower()) and len(matches) < SEARCH_LIMIT and not any(
        name == term or name.startswith(term + "/") or name.endswith("/" + term) for name in matches
    ):
        alternatives = {}
        with contextlib.suppress(Problem):
            for name, transformers in _public_models(term[:1] if len(term) <= 4 else term[:2], timeout=2):
                if name.lower() not in matches and _near_family(term, name):
                    alternatives.setdefault(name.lower(), (rank(name, transformers), name))
        close = [name for _, name in sorted(alternatives.values(), key=lambda match: match[0])[:3]]
        direct[3:3] = close
    return direct[:8]


def info(name, revision=None):
    """What a download would bring, before anything is downloaded."""
    if not KNOWN.fullmatch(name or ""):
        raise Problem("Give a model name such as HuggingFaceTB/SmolLM2-135M-Instruct")
    page = f"https://huggingface.co/{name}"
    with fetch(f"{endpoint()}/api/models/{name}/revision/{urllib.parse.quote(revision or 'main', safe='')}?blobs=true", page=page) as answer:
        try:
            given = json.loads(answer.read())
            commit = checked_revision(given["sha"])
            files = []
            for f in given["siblings"]:
                if WANTED.fullmatch(f["rfilename"]):
                    big = f.get("lfs") or {}
                    hash_, kind = (big["sha256"], "sha256") if big else (f["blobId"], "git")
                    if not re.fullmatch(r"[0-9a-f]{64}" if big else r"[0-9a-f]{40}", hash_):
                        raise ValueError("hash")
                    files.append(dict(name=f["rfilename"], size=int(f["size"]), hash=hash_, kind=kind))
        except (ValueError, KeyError, TypeError, Problem) as e:
            raise Problem("The model server gave an answer Loopomi does not understand", "tool_failed", detail=str(e)) from None
    if not any(f["name"].endswith(".safetensors") for f in files):
        raise Problem("This model has no safetensors files, so Loopomi cannot use it", "not_supported", link=page)
    ready = complete(model_folder(name, commit)) or complete(model_folder(name, commit, cache()))
    blobs = home() / "models" / ("models--" + name.replace("/", "--")) / "blobs"
    size = sum(f["size"] for f in files)
    have = sum(next((p.stat().st_size for p in (blobs / f["hash"], blobs / (f["hash"] + ".part")) if p.exists()), 0) for f in files)
    # https://github.com/huggingface/huggingface_hub/blob/v2.8.0/src/huggingface_hub/hf_api.py (SafeTensorsInfo.total)
    count = (given.get("safetensors") or {}).get("total") or sum(f["size"] for f in files if f["name"].endswith(".safetensors")) // 2
    return dict(name=name, revision=commit, parameters=count, trainingMemory=device.memory(count), size=size, left=0 if ready else max(0, size - have), license=(given.get("cardData") or {}).get("license"),
                files=files, needsPermission=bool(given.get("gated")), link=page, ready=ready)


END = object()


def aside(task, work):
    """What the generator `work` yields, made in a thread. A silent server blocks that thread, and never a cancel."""
    ready, left = queue.Queue(8), threading.Event()

    def put(item):
        while not left.is_set():
            with contextlib.suppress(queue.Full):
                return ready.put(item, timeout=0.2)

    def run():
        try:
            for item in work():
                put((item, None))
                if left.is_set():
                    return
            put((END, None))
        except BaseException as e:  # noqa: BLE001 - it is raised again where it is waited for
            put((None, e))

    threading.Thread(target=run, daemon=True).start()
    try:
        while True:
            task.check()
            with contextlib.suppress(queue.Empty):
                item, problem = ready.get(timeout=0.2)
                if problem:
                    raise problem
                if item is END:
                    return
                yield item
    finally:
        left.set()


def hash_of(path, kind, size, check=lambda: None):
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % size)  # how git names a file
    with path.open("rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
            check()
    return h.hexdigest()


def download(name, revision=None):
    """Ask what it is first, so an unknown or closed model fails at once and not in the background."""
    about = info(name, revision)
    if about["needsPermission"] and not token():
        raise Problem("This model needs its owner's permission. Ask for access on its page, then log in on this computer with: hf auth login", "needs_permission", link=about["link"])
    free = shutil.disk_usage(existing(home())).free
    if about["left"] > free:
        raise Problem(f"Not enough free space: {name} still needs {human(about['left'])}, and {human(free)} is free", "no_space")
    commit = about["revision"]
    return tasks.begin("download", dict(model=name, revision=commit), dict(name=name, revision=commit), id=f"download-{name.replace('/', '--')}-{commit[:12]}", total=about["size"], unit="bytes")


def existing(path):
    while not path.exists():
        path = path.parent
    return path


def work(task, name, revision):
    found = here_already(name, revision)
    if found:
        return found
    task.tell("Asking for the list of files")
    about = next(aside(task, lambda: iter([info(name, revision)])))
    if about["revision"] != revision:
        raise Problem("The model server gave another revision than the one asked for", "wrong_file")
    root = home() / "models" / ("models--" + name.replace("/", "--"))
    blobs = root / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    total, before = about["size"], 0
    for f in about["files"]:
        task.tell(f"Downloading {f['name']}", done=before, total=total)
        blob = blobs / f["hash"]
        if not (blob.exists() and blob.stat().st_size == f["size"]):
            url = f"{endpoint()}/{name}/resolve/{revision}/{urllib.parse.quote(f['name'])}"
            get(task, url, blobs / (f["hash"] + ".part"), f, before, about["link"])
            os.replace(blobs / (f["hash"] + ".part"), blob)
        before += f["size"]
    # The snapshot appears in one step, when every file is here and right.
    target = root / "snapshots" / revision
    part = root / "snapshots" / f".{revision}"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    for f in about["files"]:
        (part / f["name"]).symlink_to(Path("../../blobs") / f["hash"])
    if target.is_symlink():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)  # an incomplete one; its files are only links
    os.replace(part, target)
    if about["license"]:
        with locked(home() / "models/.lock"):
            write_json(home() / "models/licenses.json", {**read_json(home() / "models/licenses.json", {}), f"{name}@{revision}": about["license"]})
    task.tell(done=total)
    return here_already(name, revision)


def here_already(name, revision):
    folder = model_folder(name, revision)
    if complete(folder):
        return describe(name, revision, folder, "added" if folder.is_symlink() else "downloaded")
    folder = model_folder(name, revision, cache())
    return describe(name, revision, folder, "cache") if complete(folder) else None


TRIES = 5  # in a row that get no further than any try before


def get(task, url, part, f, before, page):
    """One file, carried on from where it was cut off."""
    failed, best, lost = 0, part.stat().st_size if part.exists() else 0, None

    def parts(have):
        with fetch(url, have, page) as answer:
            if answer.status != 206:
                have = 0  # this server cannot carry on, so begin again
            elif not (answer.headers.get("Content-Range") or "").startswith(f"bytes {have}-"):
                raise Problem(f"The model server sent the wrong part of {f['name']}", "wrong_file")
            yield have
            while data := answer.read1(1 << 18):
                yield data

    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > f["size"]:
            part.unlink()
            have = 0
        if have < f["size"] or not part.exists():
            with contextlib.closing(aside(task, functools.partial(parts, have))) as answer:
                try:
                    have = next(answer)
                    with part.open("ab" if have else "wb") as out:
                        for data in answer:
                            out.write(data)
                            have += len(data)
                            task.tell(f"Downloading {f['name']}", done=before + min(have, f["size"]))
                            if have > f["size"]:
                                break
                except (Problem, OSError, http.client.HTTPException) as e:
                    if isinstance(e, Problem) and e.code != "no_internet" or isinstance(e, OSError) and e.errno and not isinstance(e, ConnectionError | TimeoutError):
                        raise
                    lost = str(e)
        if have >= f["size"]:
            break
        # Only getting further than ever before counts. Otherwise a server that always cuts off would be asked forever.
        failed, best = (0, have) if have > best else (failed + 1, best)
        if failed == TRIES:
            raise Problem("The connection was lost. Start the download again and it carries on", "no_internet", detail=lost)
        task.tell(f"The connection was lost. Trying again, {f['name']}")
        end = time.monotonic() + min(2**failed, 15)
        while time.monotonic() < end:
            task.check()
            time.sleep(0.1)
    task.tell(f"Checking {f['name']}")
    if have != f["size"] or hash_of(part, f["kind"], f["size"], task.check) != f["hash"]:
        part.unlink()
        raise Problem(f"{f['name']} is not the file it should be, so it was refused and deleted. Start the download again", "wrong_file")
