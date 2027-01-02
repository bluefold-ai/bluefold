"""Report TCP listeners belonging to one supervised process group only."""

import os
import re
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path


def _linux(group):
    sockets = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        with suppress(OSError):
            if os.getpgid(int(proc.name)) != group:
                continue
            for fd in (proc / "fd").iterdir():
                with suppress(OSError):
                    target = os.readlink(fd)
                    if target.startswith("socket:["):
                        sockets.add(target[8:-1])
    if sockets:
        for table in ("tcp", "tcp6"):
            with suppress(OSError), (Path("/proc/net") / table).open() as rows:
                for line in rows:
                    fields = line.split()
                    if len(fields) >= 10 and fields[3] == "0A" and fields[9] in sockets:
                        yield int(fields[1].rsplit(":", 1)[1], 16)


def listeners(group):
    try:
        if sys.platform == "linux":
            ports = set(_linux(group))
        elif binary := shutil.which("lsof", path="/usr/sbin:/usr/bin:/sbin:/bin"):
            result = subprocess.run(
                [binary, "-nP", "-a", "-g", str(group), "-iTCP", "-sTCP:LISTEN", "-Fn"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2,
            )
            ports = {int(port) for port in re.findall(rb"^n[^\n]+:(\d{1,5})$", result.stdout, re.M)}
        else:
            return None
        return sorted(port for port in ports if 0 < port <= 65535)[:16]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
