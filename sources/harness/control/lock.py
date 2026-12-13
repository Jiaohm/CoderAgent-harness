"""同一 cwd 的跨进程任务锁。

只约束协作的 Agent 进程，不是 OS 沙箱；外部编辑器仍可改文件。
Windows 用 msvcrt.locking，POSIX 用 fcntl.flock；进程退出时由 OS 释放。
"""
from __future__ import annotations

import hashlib
import os
import time


class WorkspaceBusy(RuntimeError):
    pass


class WorkspaceLock:
    def __init__(self, cwd, timeout=30.0, poll=0.1, on_wait=None):
        self.cwd = os.path.realpath(cwd)
        self.timeout = timeout
        self.poll = poll
        self.on_wait = on_wait
        key = hashlib.sha1(self.cwd.encode("utf-8")).hexdigest()[:16]
        base = os.path.join(self.cwd, ".agent-data", "locks")
        os.makedirs(base, exist_ok=True)
        self.path = os.path.join(base, f"{key}.lock")
        self._file = None
        self._fd = None

    def acquire(self):
        if self._fd is not None:
            return
        self._file = open(self.path, "a+b")
        self._file.seek(0, os.SEEK_END)
        if self._file.tell() == 0:
            self._file.write(b"0")
            self._file.flush()
        self._fd = self._file.fileno()
        deadline = time.monotonic() + max(0.0, float(self.timeout))
        waited = False
        while True:
            try:
                self._file.seek(0)
                self._lock()
                return
            except OSError:
                if not waited and self.on_wait:
                    waited = True
                    self.on_wait()
                if time.monotonic() >= deadline:
                    self._close()
                    raise WorkspaceBusy(
                        f"另一个终端正在使用该工作区：{self.cwd}"
                    )
                time.sleep(self.poll)

    def _lock(self):
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(self):
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._fd, fcntl.LOCK_UN)

    def release(self):
        if self._fd is None:
            return
        try:
            self._file.seek(0)
            self._unlock()
        finally:
            self._close()

    def _close(self):
        if self._file:
            self._file.close()
        self._file = None
        self._fd = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False
