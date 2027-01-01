"""Build a bounded, local architecture map from static evidence, without running project code."""

import os
import re
import stat
from collections import Counter, defaultdict, deque
from pathlib import Path, PurePosixPath

import yaml

from . import agent_discovery as agents
from . import code_files
from . import project_scan_signals as signals
from . import project_sources_ssh as reader
from .engine import Problem
from .project_sources import _RULES
from .session_discovery import _linked, _snapshot

_KINDS = ("agent", "inference", "training", "model", "evidence", "infra", "data")
_MAX_COMPONENTS = 12
_MAX_SOURCES = 5
_MAX_FILES = 8  # display per node


def _candidates(root):
    """Collect metadata first so local module imports can resolve in either direction."""
    queue = deque([()])
    files = {}
    seen = 0
    partial = False
    while queue:
        parts = queue.popleft()
        children = []
        try:
            with code_files._parent(root, parts) as parent, os.scandir(parent) as entries:
                for entry in entries:
                    seen += 1
                    if seen > reader._ENTRIES:
                        return files, True
                    name = entry.name
                    if not reader.allowed(name, _RULES):
                        continue
                    try:
                        info = code_files._stat(parent, name)
                    except OSError:
                        partial = True
                        continue
                    if _linked(info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        if len(parts) < reader._DEPTH:
                            children.append((*parts, name))
                        else:
                            partial = True
                    elif code_files._regular(info) and (mode := reader.selection(name, _RULES)):
                        if mode != "metadata" and info.st_size > _RULES["size"]:
                            partial = True
                            continue
                        files["/".join((*parts, name))] = (info, mode)
        except OSError:
            if not parts:
                raise Problem("Cannot read the selected source folder.") from None
            partial = True
        queue.extend(sorted(children, key=lambda p: (p[-1] != "src", p)))
    return files, partial


def _priority(path):
    name = PurePosixPath(path).name
    return path.count("/"), name not in {"pyproject.toml", "package.json", "requirements.txt"}, path


def source_file(path):
    """The viewer can only open files whose contents pass the scan's scope."""
    if not isinstance(path, str):
        return False
    parts = path.split("/")
    return (len(parts) <= reader._DEPTH + 1 and all(reader.allowed(p, _RULES) for p in parts)
            and reader.selection(parts[-1], _RULES) == "source")


def _content(root, path, info):
    if not code_files._regular(info) or info.st_size > _RULES["size"]:
        raise ValueError
    if info.st_size == 0:
        return b"", ""
    with _snapshot(root.anchor, (*root.parts[1:], *path.split("/")), info) as stream:
        data = stream.read(info.st_size)
    text = data.decode("utf-8-sig")
    if len(data) != info.st_size or code_files.unsafe_text(text):
        raise ValueError
    return data, text


def read_local(root, path):
    if not source_file(path):
        raise Problem("Choose a scanned source file.")
    root = code_files._root(root)
    parts = path.split("/")
    try:
        with code_files._parent(root, parts[:-1]) as parent:
            info = code_files._stat(parent, parts[-1])
        return _content(root, path, info)[1]
    except (OSError, ValueError):
        raise Problem("This file is unavailable or no longer eligible. Rescan the project to refresh the map.", "not_ready") from None


def _inspect(root, contents=None):
    files, truncated = _candidates(root)
    remaining = _RULES["total"]
    rows = []
    for index, path in enumerate(sorted(files, key=_priority)):
        if index == _RULES["files"]:
            truncated = True
            break
        info, mode = files[path]
        try:
            data, text = b"", ""
            if mode == "source" and info.st_size:
                if info.st_size > remaining:
                    truncated = True
                    continue
                remaining -= info.st_size
                data, text = _content(root, path, info)
            rows.append(signals.inspect(path, text, files))
            if contents is not None and mode == "source":
                contents[path] = data
        except (OSError, SyntaxError, RecursionError, ValueError, OverflowError, AttributeError, TypeError, yaml.YAMLError):
            truncated = True
    started = {name for row in rows for name in row.starts}
    for row in rows:
        row.main |= row.path in started
    return rows, truncated


def _facts(data):
    return [dict(label=label, value=str(value)) for label, value in data.items() if value is not None]


def _component(key, rows):
    kind, label = key
    grouped = defaultdict(set)
    relations = set()
    for row in rows:
        relation, facts = row.signals[key]
        relations.add(relation)
        for field, values in facts.items():
            grouped[field].update(values)
    evidence = {
        "contains": "Filename", "imports": "Import", "configures": "Configuration",
        "launches": "Launch command", "references": "Reference", "declares": "Dependency",
    }
    facts = {"Evidence": " · ".join(sorted(evidence[r] for r in relations)), "Matching files": len(rows)}
    for field, values in sorted(grouped.items()):
        facts[field] = next(iter(values)) if len(values) == 1 else "Multiple values"
    detail = {
        "agent": "Agent framework", "inference": "Serving configuration", "training": "Post-training",
        "infra": "Runtime dependency", "model": "Model reference", "data": "Data filenames",
        "evidence": "Log filenames" if label == "Training logs" else "Tracing library",
    }[kind]
    if relations == {"declares"}:
        detail = "Declared dependency"
    elif kind == "inference" and relations <= {"imports", "declares"}:
        detail = "Serving library"
    elif label == "CUDA":
        detail = "GPU code or configuration"
    elif kind == "training":
        method = [facts[k] for k in ["Method", "Tuning"] if k in facts]
        if method:
            detail = " · ".join(method)
    return dict(id=kind + "-" + re.sub("[^a-z0-9]+", "-", label.lower()).strip("-"), kind=kind, label=label,
                detail=detail, files=[r.path for r in rows[:_MAX_FILES]], facts=_facts(facts))


def _select_sources(rows):
    """Prefer runnable entries and files backing different components over dependency lists."""
    refs = Counter(p for row in rows for p in row.refs)
    ordered = sorted(rows, key=lambda row: (
        not row.main, not row.refs, row.path not in refs, not row.recipe,
        all(r == "declares" for r, _ in row.signals.values()),
        not row.language, -len(row.signals), -len(row.refs) - refs[row.path], _priority(row.path),
    ))
    selected = {}
    if ordered:
        selected[ordered[0].path] = ordered[0]
    for kind in _KINDS[:3]:
        for row in ordered:
            if any(k == kind for k, _ in row.signals):
                selected[row.path] = row
                break
    for row in ordered:
        if len(selected) == _MAX_SOURCES:
            break
        if row.refs or row.path in refs or row.signals or row.language:
            selected[row.path] = row
    return selected


def _graph(rows, languages):
    groups = defaultdict(list)
    for row in rows:
        for key in row.signals:
            groups[key].append(row)
    # Reserve one slot per kind even when a manifest declares dozens of optional frameworks.
    by_kind = defaultdict(list)
    priority = {"launches": 0, "configures": 0, "imports": 1, "references": 1, "contains": 1, "declares": 2}
    for key, members in groups.items():
        best = min(priority[row.signals[key][0]] for row in members)
        by_kind[key[0]].append((best, -len(members), key))
    rank = [(pos, _KINDS.index(kind), key) for kind, group in by_kind.items()
            for pos, (_, _, key) in enumerate(sorted(group))]
    keys = [key for _, _, key in sorted(rank)[:_MAX_COMPONENTS]]
    selected = _select_sources(rows)
    root = dict(id="source", kind="source", label="Project files", detail=f"{len(rows)} file{'s' if len(rows) != 1 else ''} inspected",
                files=[row.path for row in rows[:_MAX_FILES]], facts=_facts({
                    "Files inspected": len(rows), "Languages": ", ".join(languages) or None,
                    "Components": len(groups), "Shown on map": len(keys) if len(keys) != len(groups) else None,
                }))
    nodes, edges = [root], []
    ids = {name: f"entry-{i}" for i, name in enumerate(selected, 1)}
    for path, row in selected.items():
        base = PurePosixPath(path).name
        label = path if sum(PurePosixPath(p).name == base for p in selected) > 1 else base
        detail = ("Entry point" if row.main else "Training recipe" if row.recipe else
                  "Dependency file" if base in agents._MANIFESTS else row.language or "Project file")
        nodes.append(dict(id=ids[path], kind="source", label=label, detail=detail, files=[path], facts=_facts({
            "Language": row.language or None, "Local references": len(row.refs), "Detected components": len(row.signals),
        })))
        edges.append(dict(source="source", target=ids[path], label="contains"))
        for ref in sorted(row.refs & ids.keys()):
            edges.append(dict(source=ids[path], target=ids[ref], label="imports" if row.language in {"Python", "TypeScript", "JavaScript"} else "references"))
    for key in keys:
        node = _component(key, groups[key])
        nodes.append(node)
        matches = [row for row in selected.values() if key in row.signals]
        for row in matches:
            edges.append(dict(source=ids[row.path], target=node["id"], label=row.signals[key][0]))
        if not matches:
            edges.append(dict(source="source", target=node["id"], label="includes"))
    return nodes, edges


def _analysis(nodes, rows):
    findings = []
    areas = []
    training_path = None

    def add(node, title, detail, action):
        findings.append(dict(node=node["id"], title=title, detail=detail, action=action))

    def first(kind):
        return next((node for node in nodes if node["kind"] == kind), None)

    if agent := first("agent"):
        areas.append("agent")
        tracing = next((n for n in nodes if n["kind"] == "evidence" and n["label"] != "Training logs"), None)
        add(agent, f"Trace a task with {agent['label']}",
            f"The project references {tracing['label']}. Check its exporter before collecting a representative trace." if tracing else
            "No supported tracing library was found in the scanned files. Review the adapter and entry point before capturing a test.",
            "connect")
    if engine := first("inference"):
        areas.append("inference")
        settings = {f["label"]: f["value"] for f in engine["facts"]}
        varying = [key.lower() for key, value in settings.items() if value == "Multiple values"]
        if varying:
            detail = f"Values differ for {', '.join(varying)}. Check which configuration the live process uses before comparing benchmarks."
        elif width := settings.get("Tensor parallel"):
            detail = f"Tensor parallel size is set to {width}. Check the active value and GPU assignment, then measure queue depth and memory use."
        else:
            detail = "Check the active model, queue depth and GPU memory before tuning. Source files alone cannot confirm what is running."
        add(engine, f"Verify {engine['label']} against a live server", detail, "inference")
        add(engine, "Establish a performance baseline",
            "Replay the same requests at two concurrency levels. Compare time to first token and throughput while holding answer quality fixed.",
            "benchmark")
    training = first("training")
    log = next((row for row in rows if ("evidence", "Training logs") in row.signals), None)
    recipe = next((row for row in rows if row.recipe), None)
    if training or log:
        areas.append("training")
        training_path = (log or recipe).path if log or recipe else None
        if log:
            add(next((n for n in nodes if n["label"] == "Training logs"), training or nodes[0]),
                "Inspect the training curve", "A log filename was found. Open it to compare training and validation metrics by step.", "watch")
        else:
            add(training, "Check for training measurements",
                "No recognized training log was found. Open a run folder to verify the method and check validation loss before changing the recipe.", "watch")
    if not areas:
        if gpu := next((n for n in nodes if n["label"] in {"CUDA", "Triton kernels"}), None):
            add(gpu, "Profile the GPU workload", "GPU code does not identify the active device or bottleneck. Measure a representative operation.", "inference")
        add(nodes[0], "Review the entry point" if rows else "Choose a source folder",
            "No supported agent, serving engine or trainer was identified. Review the files and select code for a closer look." if rows else
            "No supported source files were found. Check the folder or import a smaller directory containing source files.", "code")
    return areas, training_path, findings


def _modules(rows):
    """Keep the supporting evidence once per file, including files outside the overview map."""
    paths = {row.path for row in rows}
    # Budget across files so a large generated source cannot crowd out other modules.
    remaining = 2048
    priority = {"flow": 0, "setting": 1, "tool": 2, "call": 3, "class": 4, "function": 4, "import": 5}
    entries = []
    budgets = [0] * len(rows)
    for row in rows:
        records = sorted(row.events, key=lambda e: (priority[e["kind"]], e["line"]))
        entries.append(records)
    for depth in range(64):
        for i, events in enumerate(entries):
            if remaining and depth < len(events):
                budgets[i] += 1
                remaining -= 1
        if not remaining:
            break
    modules = []
    for row, events, limit in zip(rows, entries, budgets, strict=True):
        components = []
        for (kind, label), (relation, facts) in sorted(row.signals.items()):
            values = {k: ", ".join(sorted(v)[:6]) for k, v in facts.items() if v}
            components.append(dict(kind=kind, label=label, relation=relation, facts=_facts(values)))
        refs = sorted(row.refs & paths)
        modules.append(dict(path=row.path, language=row.language, lines=row.lines, entry=row.main, recipe=row.recipe,
                            components=components, references=refs[:32], events=events[:limit],
                            partial=len(events) > limit or len(refs) > 32))
    return modules


def scan(root: Path, *, contents=None) -> dict:
    """Inspect an original directory or a temporary, filtered import snapshot."""
    root, single = agents._selection(root)
    if single or root in (root.parent, Path.home().resolve()):
        raise Problem("Choose a project folder of its own.")
    rows, truncated = _inspect(root, contents)
    languages = sorted({row.language for row in rows if row.language})
    nodes, edges = _graph(rows, languages)
    areas, training_path, findings = _analysis(nodes, rows)
    stack = [name for name in signals.STACK if any(name in row.stack for row in rows)]
    return dict(scanned=len(rows), truncated=truncated, languages=languages, stack=stack, areas=areas,
                nodes=nodes, edges=edges, findings=findings, trainingPath=training_path, modules=_modules(rows))
