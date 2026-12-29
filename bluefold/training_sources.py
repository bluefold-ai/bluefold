"""Stage a local dataset in the same private JSONL format as the run wizard."""

import csv
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from . import convert
from .engine import Problem, data
from .engine.api import call
from .engine.files import digest
from .engine.project import Project
from .session_discovery import _linked
from .training_files import binary, selected

_LIMIT = 128 * 2**20
_RECORD = 4 * 2**20
_EXTENSIONS = {".jsonl", ".ndjson", ".csv", ".tsv", ".json", ".parquet"}
_LAYOUT = "Use train and optionally practice or validation and test. Use one file or a complete numbered shard set per split."


def _folder(path):
    """Match whole split names only. Never append unrecognized files to train."""
    if _linked(path.lstat()):
        raise Problem("Choose a dataset directory that is not a link.")
    groups = {}
    with os.scandir(path) as entries:
        for i, entry in enumerate(entries):
            if i >= 1024:
                raise Problem("Choose a directory with at most 1,024 entries.")
            file = Path(entry.path)
            if file.name.lower() in {"dataset_info.json", "dataset_infos.json", "dataset_dict.json"}:
                continue
            match = convert.SPLIT_NAME.fullmatch(file.stem.lower())
            if file.suffix.lower() not in _EXTENSIONS:
                if match or convert.SPLIT_NAME.fullmatch(file.name.lower().split(".")[0]) or entry.is_dir(follow_symlinks=False) or entry.is_symlink():
                    raise Problem(_LAYOUT)
                continue
            if not match:
                raise Problem(_LAYOUT)
            name, index, count = match.groups()
            part = convert.split_label(name)
            layout = (name, file.suffix.lower(), count)
            previous, shards = groups.setdefault(part, (layout, {}))
            number = int(index or 0)
            if previous != layout or number in shards:
                raise Problem(_LAYOUT)
            shards[number] = file
    if "train" not in groups or "test" in groups and "practice" not in groups:
        raise Problem(_LAYOUT)
    files = {}
    for part, ((_, _, count), shards) in groups.items():
        if int(count or 1) != len(shards) or sorted(shards) != list(range(len(shards))):
            raise Problem(_LAYOUT)
        files[part] = [shards[i] for i in range(len(shards))]
    return files


def _parquet(stream):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise Problem("Parquet needs optional PyArrow in the Loopomi runtime. You can also use JSONL or CSV.") from None

    try:
        reader = pq.ParquetFile(stream, thrift_string_size_limit=2**20, thrift_container_size_limit=100_000)
        meta = reader.metadata
        if not 0 < meta.num_rows <= data.LIMIT or meta.num_columns > 256 or meta.num_row_groups > 1024:
            raise Problem(f"Choose 1 to {data.LIMIT:,} rows with up to 256 fields in 1,024 row groups.")
        total = 0
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            total += group.total_byte_size
            if group.total_byte_size < 0 or total > _LIMIT or any(
                group.column(j).file_path for j in range(group.num_columns)
            ):
                raise Problem("Choose a self-contained Parquet file up to 128 MiB uncompressed.")
        names = reader.schema_arrow.names
        if len(set(names)) != len(names):
            raise Problem("Choose Parquet data with unique column names.")
        for batch in reader.iter_batches(batch_size=32, use_threads=False):
            if batch.nbytes > _LIMIT:
                raise Problem("Choose smaller Parquet records.")
            yield from batch.to_pylist()
    except pa.ArrowException:
        raise Problem("Choose a readable, self-contained Parquet file.") from None


def _records(file):
    ext = file.suffix.lower()
    with binary(file, _EXTENSIONS, _LIMIT) as (stream, size):
        if ext == ".parquet":
            yield from _parquet(stream)
            return
        if stream.peek(3).startswith(b"\xef\xbb\xbf"):
            stream.read(3)
        if ext == ".json" and stream.peek(4096).lstrip().startswith(b"["):
            if size > 16 * 2**20:
                raise Problem("Convert JSON arrays larger than 16 MiB to JSONL.")
            yield from json.load(stream)
            return

        def lines():
            while raw := stream.readline(_RECORD + 1):
                if len(raw) > _RECORD:
                    raise Problem("Keep each training record within 4 MiB.")
                yield raw.decode("utf-8")

        if ext in (".csv", ".tsv"):
            reader = csv.DictReader(lines(), delimiter="\t" if ext == ".tsv" else ",", strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise Problem("Use a header with unique column names.")
            for record in reader:
                if None in record or None in record.values():
                    raise Problem("Check the number of columns in the dataset.")
                yield record
        else:
            for line in lines():
                if line.strip():
                    yield json.loads(line)


def _row(record, part):
    """Keep canonical IDs and answers. Use the single-file converter for other formats."""
    if not isinstance(record, dict):
        raise ValueError
    if (label := convert.split_label(record.get("split"))) and label != part:
        raise Problem("The split column disagrees with the selected split. Keep held-out data separate.")
    for left, right in (("chosen", "rejected"), ("preferred_output", "non_preferred_output")):
        if (left in record or right in record) and not (record.get(left) and record.get(right)):
            raise Problem("A preference needs both answers.")
    record = {k: v for k, v in record.items() if v not in (None, "")}
    if isinstance(record.get("id"), int):
        record["id"] = str(record["id"])
    canonical = ("messages" in record or isinstance(record.get("prompt"), str)) and (
        "response" in record or "chosen" in record
    ) and all(isinstance(record.get(field, ""), str) for field in ("chosen", "rejected", "response"))
    if canonical and not any(record.get(k) for k in ("system", "history", "preferred_output")):
        row = data.parse(record)
    else:
        _, result = convert.row_of(record)
        if "id" in record:
            result["id"] = record["id"]
        row = data.parse(result)
    if row.chosen and not row.rejected:
        raise Problem("A preference needs both answers.")
    if row.chosen and row.chosen.strip() == row.rejected.strip():
        raise Problem("Use different chosen and rejected answers.")
    response = row.response or record.get("response")
    if row.chosen and isinstance(response, str) and row.chosen.strip() != response.strip():
        raise Problem("The response and chosen answer disagree.")
    if part == "test" and row.chosen:
        row.response, row.chosen, row.rejected = row.chosen, None, None
    return row


def _check_size(files):
    if sum(selected(file, _EXTENSIONS)[1].st_size for paths in files.values() for file in paths) > _LIMIT:
        raise Problem("Choose a dataset up to 128 MiB.")


def _saved(project, run):
    if project.history.exists():
        _check_size({"history": [project.history]})
    made = project.made(run)
    name, method = made.get("set"), made.get("method")
    if not re.fullmatch("[a-f0-9]{12}", name or "") or method not in ("sft", "dpo"):
        raise Problem("Choose a run with saved SFT or DPO data in this project.")
    root = project.root / "data"
    folder = root / name
    files = {part: [folder / f"{part}.jsonl"] for part in ("train", "practice")}
    tests = project.test_files().get(run)
    if tests:
        test = tests[-1]
        if test != folder / "test.jsonl" and (
            test.parent != root / "tests" or not re.fullmatch("[a-f0-9]{12}", test.stem)
        ):
            raise Problem("The saved test reference is invalid.")
        files["test"] = [test]
    if _linked(root.lstat()) or any(_linked(file.parent.lstat()) for (file,) in files.values()):
        raise Problem("Choose a project with unlinked data directories.")
    _check_size(files)
    parts = {}
    for part, (file,) in files.items():
        rows = []
        for record in _records(file):
            if len(rows) >= data.LIMIT:
                raise Problem("The saved split is too large.")
            rows.append(data.Row(**record))
        parts[part] = rows
    # Older projects included the test split in the dataset fingerprint.
    current = {k: data.stored(parts[k]) for k in ("train", "practice")}
    if tests and test == folder / "test.jsonl":
        current["test"] = data.stored(parts["test"])
    elif tests and digest(data.stored(parts["test"]))[:12] != test.stem:
        raise Problem("The saved test data changed. Restore the original split.")
    if digest(current)[:12] != name:
        raise Problem("The saved data changed. Restore the original splits.")
    return parts, method


def _stage(project, parts, automatic):
    uploads = project.root / "uploads"
    uploads.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _linked(uploads.lstat()):
        raise Problem("Choose a project with an unlinked uploads directory.")
    folder = Path(tempfile.mkdtemp(prefix="source-", dir=uploads))
    files, seen, total = {}, {}, 0
    try:
        for part, rows in parts.items():
            path = folder / f"{part}.jsonl"
            count = 0
            with path.open("xb") as stream:
                path.chmod(0o600)
                for count, row in enumerate(rows, 1):
                    if count > data.LIMIT:
                        raise Problem(f"Use at most {data.LIMIT:,} rows per split.")
                    if seen.setdefault(row.key, part) != part:
                        raise Problem("The same question appears in multiple splits. Keep each question in one split.")
                    item = row.model_dump(exclude_none=True)
                    item["messages"] = item.pop("turns")
                    # convert.split accepts chats ending in an assistant answer.
                    if automatic and not row.chosen:
                        item["messages"].append(dict(role="assistant", content=item.pop("response")))
                    encoded = (json.dumps(item, ensure_ascii=False) + "\n").encode()
                    total += len(encoded)
                    if len(encoded) > _RECORD or total > _LIMIT:
                        raise Problem("Keep normalized data within 128 MiB and each record within 4 MiB.")
                    stream.write(encoded)
            if not count:
                raise Problem(f"The {part} split is empty.")
            files[part] = str(path)
        return dict(file=files["train"]) if automatic else dict(files=files)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _load(paths, part):
    for file in paths:
        empty = True
        for record in _records(file):
            empty = False
            yield _row(record, part)
        if empty:
            raise Problem(f"A file in the {part} split is empty.")


@call
def training_source(project, source):
    """Return private split paths or one file for automatic splitting. Never return example text."""
    if not isinstance(source, dict):
        raise Problem("Choose a saved run, a dataset folder or a Parquet file.")
    kind = source.get("kind")
    try:
        p = Project(project)
        if p.root.exists() and _linked(p.root.lstat()):
            raise Problem("Choose a project directory that is not a link.")
        if kind == "run" and isinstance(source.get("run"), str):
            run = source["run"]
            parts, method = _saved(p, run)
            return dict(name=run, method=method, **_stage(p, parts, False))
        raw = source.get("path")
        if kind not in ("folder", "parquet", "part") or not isinstance(raw, (str, Path)) or not str(raw).strip() or str(raw).startswith(("//", "\\\\")):
            raise Problem("Choose a local or mounted dataset folder or Parquet file.")
        path = Path(raw).expanduser().absolute()
        if kind != "folder" and _linked(path.parent.lstat()):
            raise Problem("Choose a file in a directory that is not a link.")
        if kind == "folder":
            files = _folder(path)
        elif kind == "part":
            if source.get("part") not in ("train", "practice", "test"):
                raise Problem("Choose train, practice or test for this split.")
            files = {source["part"]: [path]}
        elif path.suffix.lower() == ".parquet":
            files = {"train": [path]}
        else:
            raise Problem("Choose a Parquet file.")
        _check_size(files)
        parts = {part: _load(paths, part) for part, paths in files.items()}
        return dict(name=path.name, **_stage(p, parts, kind != "part" and len(files) == 1))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError, csv.Error):
        raise Problem("Could not read the dataset. Check for missing or linked files, invalid records and unsupported columns.") from None
