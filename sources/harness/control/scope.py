"""任务文件范围：delete/move 只允许任务点名或本任务创建的文件。"""
from __future__ import annotations

import os

from sources.harness.control.snapshot import ArtifactSnapshot
from sources.harness.core.verify import extract_paths


class TaskScope:
    def __init__(self, cwd: str, task: str):
        self.cwd = os.path.realpath(cwd)
        self.baseline = {
            os.path.normcase(path)
            for path in ArtifactSnapshot(self.cwd).capture()
        }
        self.task_paths = {
            self._normalize(path) for path in extract_paths(task)
        }
        self.task_paths.discard("")
        self.created: set[str] = set()

    def _normalize(self, path: str) -> str:
        if not path:
            return ""
        target = path if os.path.isabs(path) else os.path.join(self.cwd, path)
        try:
            rel = os.path.relpath(os.path.realpath(target), self.cwd)
        except ValueError:
            rel = path
        return os.path.normcase(rel)

    def check(self, name: str, args: dict) -> tuple[bool, str]:
        if name == "delete":
            targets = [("path", (args or {}).get("path", ""))]
        elif name == "move":
            targets = [
                ("source", (args or {}).get("source", "")),
                ("destination", (args or {}).get("destination", "")),
            ]
        else:
            return True, ""
        for label, raw in targets:
            raw = str(raw)
            target = self._normalize(raw)
            if not target:
                return False, "缺少路径"
            # 任务点名的文件或本任务创建的文件，允许删除
            if target in self.task_paths or target in self.created:
                continue
            # 任务点名的文件，在任务开始前已存在，且未被任务点名，不允许删除
            if target in self.baseline:
                return False, f"{raw} 在任务开始前已存在，且未被任务点名"
            if label == "destination":
                # move 的目标路径 → 放行（移到哪都行）
                continue
            return False, f"{raw} 不是本任务创建的，可能是其他进程/终端的改动"
        return True, ""

    def record(self, name: str, args: dict) -> None:
        if name in ("write", "append"):
            raw = (args or {}).get("path", "")
        elif name == "move":
            raw = (args or {}).get("destination", "")
        else:
            return
        target = self._normalize(str(raw))
        # 只有 baseline 里不存在的新文件才算“本任务创建”。
        # 否则先 write 覆盖 baseline 文件、再 delete 就能绕过保护。
        if target and target not in self.baseline:
            self.created.add(target)
