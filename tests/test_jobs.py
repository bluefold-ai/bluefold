"""A job folder on another computer: its own script, its own environment, and no Loopomi."""

import os
import shutil
import subprocess

import pytest

from .conftest import REVISION

NOTHING = "#!/bin/sh\nexit 0\n"
STARTS_ANOTHER = "#!/bin/sh\nexec accelerate launch\n"
THE_OTHER = '#!/bin/sh\necho "$@" > out/second.txt\n'


@pytest.mark.parametrize("tool, program", [("axolotl", "axolotl"), ("trl", "trl"), ("mlx-lm", "mlx_lm.lora")])
def test_a_tool_finds_the_other_programs_of_its_environment(new, place, tool, program):
    """Axolotl starts `accelerate` by its name. On a real card it stopped at once, because nobody had said where that is."""
    (place / "models--some--model/snapshots" / REVISION / "chat_template.jinja").write_text("{{ messages }}")
    folder = shutil.copytree(new("--tool", tool)["folder"], place / "another computer/run-0001")
    programs = folder / "env/bin"
    programs.mkdir(parents=True)
    (folder / "env/.ready").touch()
    for name, text in (("python", NOTHING), (program, STARTS_ANOTHER), ("accelerate", THE_OTHER)):
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    done = subprocess.run(["bash", "run.sh", "train"], cwd=folder, env={"PATH": "/usr/bin:/bin", "HOME": str(place), "TMPDIR": os.environ.get("TMPDIR", "/tmp")}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (folder / "out/second.txt").read_text() == "launch\n"
