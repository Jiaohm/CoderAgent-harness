"""任务文件范围：delete/move 只允许任务点名或本任务创建的文件。"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass

from sources.harness.control.snapshot import ArtifactSnapshot
from sources.harness.core.verify import extract_paths


@dataclass
class ScopeDecision:
    allowed: bool
    reason: str = ""
    requires_confirmation: bool = False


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

    def decide(self, name: str, args: dict) -> ScopeDecision:
        if name == "delete":
            targets = [("path", (args or {}).get("path", ""))]
        elif name == "move":
            targets = [
                ("source", (args or {}).get("source", "")),
                ("destination", (args or {}).get("destination", "")),
            ]
        else:
            return ScopeDecision(True)
        for label, raw in targets:
            raw = str(raw)
            target = self._normalize(raw)
            if not target:
                return ScopeDecision(False, "缺少路径")
            # 任务点名的文件或本任务创建的文件，允许删除
            if target in self.task_paths or target in self.created:
                continue
            # 任务开始前已存在且未被点名：可由人工确认后放行。
            if target in self.baseline:
                return ScopeDecision(
                    False,
                    f"{raw} 在任务开始前已存在，且未被任务点名",
                    True,
                )
            if label == "destination":
                # move 的目标路径 → 放行（移到哪都行）
                continue
            return ScopeDecision(
                False, f"{raw} 不是本任务创建的，可能是其他进程/终端的改动"
            )
        return ScopeDecision(True)

    def check(self, name: str, args: dict) -> tuple[bool, str]:
        decision = self.decide(name, args)
        return decision.allowed, decision.reason

    def decide_bash(self, command: str) -> ScopeDecision:
        """bash 里的 rm/mv 也走同一套范围检查，堵住绕过 delete/move 的路。"""
        for segment in re.split(r"&&|\|\||[;|]", str(command or "")):
            segment = segment.strip()
            if not segment:
                continue
            try:
                parts = shlex.split(segment, posix=True)
            except ValueError as exc:
                if re.search(r"(?:^|\s)(rm|mv)(?:\s|$)", segment):
                    return ScopeDecision(
                        False, f"无法解析 bash 删除/移动命令：{exc}"
                    )
                continue
            while parts and (
                parts[0] == "sudo"
                or ("=" in parts[0] and not parts[0].startswith("-"))
            ):
                parts = parts[1:]
            if not parts:
                continue
            command_name = os.path.basename(parts[0])
            if command_name in ("bash", "sh"):
                if "-c" in parts:
                    index = parts.index("-c")
                    if index + 1 < len(parts):
                        decision = self.decide_bash(parts[index + 1])
                        if not decision.allowed:
                            return decision
                continue
            if command_name == "rm":
                for path in parts[1:]:
                    if path.startswith("-"):
                        continue
                    decision = self.decide("delete", {"path": path})
                    if not decision.allowed:
                        return ScopeDecision(
                            False,
                            f"bash rm {path} 被拦截：{decision.reason}",
                            decision.requires_confirmation,
                        )
            elif command_name == "mv":
                if any(
                    item in ("-t", "--target-directory")
                    or item.startswith("--target-directory=")
                    for item in parts
                ):
                    return ScopeDecision(
                        False, "暂不支持 mv -t，请改用 move 工具"
                    )
                args = [item for item in parts[1:] if not item.startswith("-")]
                if len(args) < 2:
                    continue
                sources, destination = args[:-1], args[-1]
                for source in sources:
                    decision = self.decide(
                        "move",
                        {"source": source, "destination": destination},
                    )
                    if not decision.allowed:
                        return ScopeDecision(
                            False,
                            f"bash mv {source} 被拦截：{decision.reason}",
                            decision.requires_confirmation,
                        )
        return ScopeDecision(True)

    def check_bash(self, command: str) -> tuple[bool, str]:
        decision = self.decide_bash(command)
        return decision.allowed, decision.reason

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
