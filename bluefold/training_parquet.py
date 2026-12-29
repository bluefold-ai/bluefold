"""TRL completion exports. Only the selected local file and requested columns are read."""

import json
import re
from contextlib import contextmanager

from .engine import Problem, data
from .training_files import binary

_REQUIRED = {"prompt", "completion", "step"}
_RESERVED = _REQUIRED | {"advantage", "advantages", "epoch", "global_step", "index", "id"}
_LIMIT = 128 * 2**20


@contextmanager
def completion_file(path):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise Problem("Parquet needs optional PyArrow in the Loopomi runtime. You can also export one reward to JSONL.") from None

    try:
        with binary(path, {".parquet"}, _LIMIT) as (stream, _):
            file = pq.ParquetFile(stream, thrift_string_size_limit=2**20, thrift_container_size_limit=100_000)
            meta = file.metadata
            if not 0 < meta.num_rows <= data.LIMIT or meta.num_columns > 256 or meta.num_row_groups > 1024:
                raise Problem(f"Choose 1 to {data.LIMIT:,} rollouts with up to 256 fields in 1,024 row groups.")
            total = 0
            for i in range(meta.num_row_groups):
                block = meta.row_group(i)
                total += block.total_byte_size
                if block.total_byte_size < 0 or total > _LIMIT or any(
                    block.column(j).file_path for j in range(block.num_columns)
                ):
                    raise Problem("Choose a self-contained Parquet file up to 128 MiB uncompressed.")
            schema = file.schema_arrow
            if not _REQUIRED <= set(schema.names) or len(set(schema.names)) != len(schema):
                raise Problem("Choose a TRL file with step, prompt, completion and uniquely named reward fields.")
            columns = [f.name for f in schema if f.name.lower() not in _RESERVED
                       and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,95}", f.name)
                       and (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))]
            if not columns:
                raise Problem("No numeric reward candidates found. Export one numeric reward per answer.")
            yield columns, stream, file
    except (OSError, TypeError, ValueError, OverflowError, RuntimeError, pa.ArrowException):
        raise Problem("Choose a readable local TRL Parquet file that is not a link.") from None


def _text(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return value


def records(path, reward, compare, content):
    with completion_file(path) as (columns, stream, file):
        if reward not in columns or (compare is not None and (compare not in columns or reward == compare)):
            raise Problem("Choose a numeric reward and optionally a different reward to compare.")
        content.update(json.dumps([reward, compare]).encode())
        stream.seek(0)
        while chunk := stream.read(2**20):
            content.update(chunk)
        fields = [*_REQUIRED, reward] + ([compare] if compare else [])
        for batch in file.iter_batches(batch_size=32, columns=fields, use_threads=False):
            for row in batch.to_pylist():
                prompt, answer = _text(row["prompt"]), _text(row["completion"])
                if isinstance(prompt, str) and isinstance(answer, str) and len(prompt.encode()) + len(answer.encode()) > 4 * 2**20:
                    raise Problem("Choose rollouts with at most 4 MiB of prompt and answer text per record.")
                yield dict(step=row["step"], prompt=prompt, completion=answer,
                           reward=row[reward], other=row[compare] if compare else None)
