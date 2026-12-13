"""破坏性操作的备份与回滚（A 方案）。

只覆盖工具层 delete/move/write/append；bash/MCP 不在本轮。
所有 OSError/ValueError 在公共入口归一为 CheckpointError，registry 据此 block。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time


class CheckpointError(RuntimeError):
    pass


# 中间轮只回滚不可逆操作；write/append 保留给模型修。
DESTRUCTIVE_OPS = {"delete", "move-source", "move-destination"}


class CheckpointStore:
    def __init__(self, cwd: str, task_id: str):
        self.cwd = os.path.realpath(cwd)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(task_id))
        self.base = os.path.join(
            self.cwd, ".agent-data", "checkpoints", safe
        )
        self.manifest_path = os.path.join(self.base, "manifest.jsonl")
        self._seq = 0
        self._seen: set[str] = set()
        self._backups: dict[str, tuple[str, str]] = {}
        self._created_paths: set[str] = set()

    def exists(self) -> bool:
        return os.path.exists(self.manifest_path)

    def prepare(self, name: str, args: dict) -> None:
        try:
            self._prepare(name, args)
        except CheckpointError:
            raise
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"备份失败：{exc}")

    def _prepare(self, name: str, args: dict) -> None:
        args = args or {}
        if name == "delete":
            self._handle("delete", args.get("path", ""), False)
        elif name in ("write", "append"):
            self._handle(name, args.get("path", ""), True)
        elif name == "move":
            source = args.get("source", "")
            if not source:
                raise CheckpointError("缺少路径")
            source_norm = self._normalize(str(source))
            source_full = os.path.join(self.cwd, source_norm)
            if not os.path.exists(source_full):
                return
            self._handle("move-source", source, False)
            self._handle("move-destination", args.get("destination", ""), True)

    def _handle(self, op: str, raw, created_if_missing: bool) -> None:
        target = self._normalize(str(raw))
        if target in self._seen:
            # 已备份过的路径再次被 delete/move：补一条不可逆标记，
            # 中间轮回滚才能用它恢复（write/append 仍然跳过）。
            if op in DESTRUCTIVE_OPS:
                self._record_destructive(target, op)
            return
        full = os.path.join(self.cwd, target)
        if os.path.exists(full):
            self._backup(target, op)
        elif created_if_missing:
            self._seq += 1
            self._record(target, op, None, "created")
            self._created_paths.add(target)
            self._seen.add(target)
        # delete of a missing path: no record; the tool will fail.

    def _record_destructive(self, target: str, op: str) -> None:
        if target in self._backups:
            backup, kind = self._backups[target]
            self._seq += 1
            self._record(target, op, backup, kind)
        elif target in self._created_paths:
            self._seq += 1
            self._record(target, op, None, "created")

    def _backup(self, target: str, op: str) -> None:
        full = os.path.join(self.cwd, target)
        self._seq += 1
        relative = os.path.join("files", f"{self._seq:04d}", target)
        destination = os.path.join(self.base, relative)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        try:
            if os.path.isdir(full) and not os.path.islink(full):
                shutil.copytree(full, destination)
                kind = "dir"
            else:
                shutil.copy2(full, destination)
                kind = "file"
        except OSError as exc:
            raise CheckpointError(f"备份失败：{target}：{exc}")
        self._record(target, op, relative, kind)
        self._backups[target] = (relative, kind)
        self._seen.add(target)

    def _record(self, target: str, op: str, backup, kind: str) -> None:
        os.makedirs(self.base, exist_ok=True)
        record = {
            "seq": self._seq,
            "op": op,
            "path": target,
            "backup": backup,
            "kind": kind,
        }
        with open(self.manifest_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def rollback(self, only_destructive: bool = False) -> list[str]:
        try:
            return self._rollback(only_destructive)
        except CheckpointError:
            raise
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"回滚失败：{exc}")

    def _rollback(self, only_destructive: bool = False) -> list[str]:
        if not self.exists():
            return []
        records = []
        with open(self.manifest_path, encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        restored = []
        for record in reversed(records):
            # 中间轮只恢复 delete/move，保留 write/append 的正确改动。
            if (
                only_destructive
                and record.get("op") not in DESTRUCTIVE_OPS
            ):
                continue
            # 不信任 manifest：路径重新归一化，备份路径必须在 base 内。
            relative = self._normalize(record.get("path", ""))
            full = os.path.join(self.cwd, relative)
            backup = record.get("backup")
            if backup:
                source = self._backup_source(backup)
                self._restore(full, source, record.get("kind"))
            else:
                self._remove(full)
            restored.append(relative)
        return restored

    def _backup_source(self, backup: str) -> str:
        source = os.path.realpath(os.path.join(self.base, backup))
        root = os.path.realpath(self.base)
        try:
            inside = os.path.commonpath([root, source]) == root
        except ValueError:
            inside = False
        if not inside:
            raise CheckpointError("备份路径非法")
        return source

    def _restore(self, full: str, source: str, kind) -> None:
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        temp = f"{full}.rollback-{os.getpid()}-{time.time_ns()}"
        if kind == "dir":
            # 先复制成功，再动当前路径；复制失败时当前目录不受影响。
            shutil.copytree(source, temp)
            self._remove(full)
            os.replace(temp, full)
        else:
            # 先复制到临时文件，再原子替换；复制失败时当前文件保留。
            shutil.copy2(source, temp)
            os.replace(temp, full)

    @staticmethod
    def _remove(path: str) -> None:
        if os.path.islink(path) or os.path.isfile(path):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        elif os.path.isdir(path):
            shutil.rmtree(path)

    def _normalize(self, raw: str) -> str:
        if not raw:
            raise CheckpointError("缺少路径")
        target = raw if os.path.isabs(raw) else os.path.join(self.cwd, raw)
        target = os.path.realpath(target)
        try:
            relative = os.path.relpath(target, self.cwd)
        except ValueError:
            raise CheckpointError(f"路径超出工作区：{raw}")
        if (
            relative in ("", ".")
            or relative == ".."
            or relative.startswith(".." + os.sep)
            or os.path.isabs(relative)
        ):
            raise CheckpointError(f"路径超出工作区：{raw}")
        return os.path.normcase(relative)
