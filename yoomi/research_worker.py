"""Isolated CPU worker for Yoomi's own generated research templates.

Keep this backend private. Never accept a program from a report, a paper, a
model response, or an API caller. Only send examples and settings as JSON data.
"""

import ctypes
import json
import math
import os
import selectors
import subprocess
import sys
import tempfile
import time

from bluefold.engine import Problem

_SOURCE_LIMIT = 64 << 10
_IO_LIMIT = 8 << 20
_RSS_LIMIT = 512 << 20
_UNAVAILABLE = "This experiment needs the macOS research sandbox."
_FAILED = "The isolated experiment could not produce a valid result."
_LIMIT = "The isolated experiment exceeded its time or memory limit."

# Load standard modules first. Activate the system sandbox **before** reading
# stdin, including the template itself. Unlike granting access to Python's
# installation at launch, this also denies file reads in the runtime directory.
_BOOT = """
import collections, ctypes, functools, heapq, itertools, json, math, os
import random, re, resource, statistics, string, sys, time

os.environ.clear()
for key, cap in (
    (resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0),
    (resource.RLIMIT_CPU, int(sys.argv[1])), (resource.RLIMIT_NOFILE, 8),
):
    resource.setrlimit(key, (cap, cap))

lock = ctypes.CDLL("/usr/lib/libsandbox.dylib").sandbox_init
lock.argtypes = (ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p))
error = ctypes.c_char_p()
if lock(b"(version 1)(deny default (with no-log))", 0, ctypes.byref(error)):
    sys.exit(71)

source, payload = json.load(sys.stdin.buffer)
scope = {"__name__": "__research__", "math": math}
exec(compile(source, "<experiment>", "exec"), scope)
result = scope["run"](payload)
if type(result) is not dict:
    sys.exit(72)
json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))
"""


def supported():
    """Check host capability. Every launch must also successfully enter the sandbox."""
    if sys.platform != "darwin" or getattr(sys, "frozen", False):
        return False
    try:
        return callable(
            ctypes.CDLL("/usr/lib/libsandbox.dylib").sandbox_init
        ) and callable(ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage)
    except (AttributeError, OSError):
        return False


def _packet(source, payload):
    if (
        not isinstance(source, str)
        or not source.strip()
        or len(source.encode("utf-8", errors="replace")) > _SOURCE_LIMIT
        or not isinstance(payload, dict)
    ):
        raise Problem("Provide a short generated experiment and a JSON object.")
    try:
        packet = bytearray()
        encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
        for chunk in encoder.iterencode([source, payload]):
            packet.extend(chunk.encode("ascii"))
            if len(packet) > _IO_LIMIT:
                raise Problem("Keep the experiment input within 8 MiB.")
    except (TypeError, ValueError, RecursionError):
        raise Problem("Use finite JSON values for experiment data.") from None
    return memoryview(packet)


def _exchange(process, packet, deadline):
    # Darwin does not provide a reliable address-space rlimit. Sample resident
    # memory from the parent while enforcing separate CPU and wall time caps.
    usage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    # rusage_info_v0 has a 16-byte UUID and ten uint64_t fields. Field 7
    # is ri_resident_size, at byte offset 64.
    info = (ctypes.c_uint64 * 12)()
    result = bytearray()
    with selectors.DefaultSelector() as io:
        io.register(process.stdin, selectors.EVENT_WRITE)
        io.register(process.stdout, selectors.EVENT_READ)
        os.set_blocking(process.stdin.fileno(), False)
        while io.get_map() or process.poll() is None:
            if time.monotonic() >= deadline:
                raise Problem(_LIMIT, "not_ready")
            if process.poll() is None:
                if usage(process.pid, 0, ctypes.byref(info)) and process.poll() is None:
                    raise Problem(_UNAVAILABLE, "not_ready")
                if info[8] > _RSS_LIMIT:
                    raise Problem(_LIMIT, "not_ready")
            for key, _ in io.select(0.025):
                if key.fileobj is process.stdout:
                    data = os.read(key.fd, 16384)
                    if not data:
                        io.unregister(process.stdout)
                    result.extend(data)
                    if len(result) > _IO_LIMIT:
                        raise Problem("Keep the experiment result within 8 MiB.")
                else:
                    try:
                        packet = packet[os.write(key.fd, packet[:4096]) :]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        packet = b""
                    if not packet:
                        io.unregister(process.stdin)
                        process.stdin.close()
    return result


def _run(source, payload, *, timeout=15):
    """Run a trusted generated run(payload) template in an isolated interpreter."""
    if type(timeout) not in (int, float) or not 0 < timeout <= 60:
        raise Problem("Use an experiment timeout between 0 and 60 seconds.")
    packet = _packet(source, payload)
    if not supported():
        raise Problem(_UNAVAILABLE, "not_ready")
    command = [sys.executable, "-I", "-B", "-S", "-c", _BOOT, str(math.ceil(timeout))]
    try:
        with (
            tempfile.TemporaryDirectory() as folder,
            subprocess.Popen(
                command,
                cwd=folder,
                env={},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as process,
        ):
            try:
                output = _exchange(process, packet, time.monotonic() + timeout)
            finally:
                if process.poll() is None:
                    process.kill()
        if process.returncode == 71:
            raise Problem(_UNAVAILABLE, "not_ready")
        if process.returncode:
            raise Problem(_FAILED, "not_ready")
        result = json.loads(output)
        if not isinstance(result, dict):
            raise Problem(_FAILED, "not_ready")
        return result
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError):
        raise Problem(_FAILED, "not_ready") from None
