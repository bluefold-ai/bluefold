"""Supervise an approved local command even if the detached job is killed.

The command shares this helper's process group. Only the Yoomi worker holds
the write end of stdin, so EOF means nobody is supervising the command anymore.
Run as an isolated Python script, with no project imports.
"""

import os
import select
import signal
import subprocess
import sys


def main():
    if os.getpid() != os.getpgrp() or os.isatty(0):
        raise SystemExit("Start this helper from an Agent team.")
    # The worker writes one JSON line, then holds the pipe open until done.
    import json

    command = json.loads(sys.stdin.buffer.readline())
    if isinstance(command, list):
        # Keep stdin open for foreground development servers that stop on EOF.
        signal.signal(signal.SIGTERM, lambda *_: None)
        child = subprocess.Popen(command, stdin=subprocess.PIPE)
    else:
        child = subprocess.Popen(["/bin/sh", "-c", command], stdin=subprocess.DEVNULL)
    while child.poll() is None:
        if select.select([0], [], [], .1)[0]:
            os.killpg(os.getpgrp(), signal.SIGKILL)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
