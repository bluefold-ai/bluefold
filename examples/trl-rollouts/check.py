"""Exercise the optional converter on a real local Parquet file and inspect the resulting audit."""

import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from loopomi import api


def check(folder):
    table = folder / "completions_00042.parquet"
    target = folder / "rollouts.jsonl"
    rows = [dict(step=42, prompt=[{"role": "user", "content": "2+2"}],
                 completion=[{"role": "assistant", "content": "4"}],
                 accuracy_reward=v, advantage=0.0, extra="PRIVATE") for v in (1.0, 0.0)]
    pq.write_table(pa.Table.from_pylist(rows), table)
    command = [sys.executable, str(Path(__file__).with_name("export.py")), str(table), str(target), "--reward-column"]
    assert subprocess.run([*command, "advantage"], capture_output=True).returncode != 0
    assert not target.exists()
    subprocess.run([*command, "accuracy_reward"], check=True)
    assert "PRIVATE" not in target.read_text()
    assert subprocess.run([*command, "accuracy_reward"], capture_output=True).returncode != 0
    assert target.stat().st_mode & 0o077 == 0 or sys.platform == "win32"
    report = api.training_rollouts(str(target))
    assert report["rows"] == 2 and report["conflicting"] == 1
    group = api.training_rollouts(str(target), group=1, stamp=report["stamp"])
    assert [row["score"] for row in group["answers"]] == [1, 0]
    assert "assistant" in group["answers"][0]["text"]
    rows[1]["accuracy_reward"] = None
    pq.write_table(pa.Table.from_pylist(rows), table)
    failed = folder / "incomplete.jsonl"
    command[3] = str(failed)
    assert subprocess.run([*command, "accuracy_reward"], capture_output=True).returncode != 0
    assert not failed.exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder))
