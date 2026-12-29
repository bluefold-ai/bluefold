"""Host differences shared by the desktop client and the training engine."""

import errno
import os
import time

from .engine import Problem

WINDOWS = os.name == "nt"
WINDOWS_TRAINING = "For training and local models on Windows, open Loopomi in WSL2. The Windows app can prepare data, read logs and compare evaluations."


def require_training():
    if WINDOWS:
        raise Problem(WINDOWS_TRAINING, "not_supported")


def lock_file(stream, *, blocking=True, shared=False):
    """Lock until the stream closes. Windows uses one byte at offset zero, even for an empty lock file."""
    if os.name != "nt":
        import fcntl

        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(stream, mode if blocking else mode | fcntl.LOCK_NB)
        return

    import msvcrt

    stream.seek(0)
    while True:
        try:
            # LK_LOCK stops trying after ten seconds. The caller controls its own timeout.
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBRLCK if shared else msvcrt.LK_NBLCK, 1)
            return
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if not blocking:
                raise BlockingIOError(errno.EAGAIN, "File is in use") from error
            time.sleep(0.05)
