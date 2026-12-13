"""执行前后文件快照：只给审查者看真正变了的文件。"""
from __future__ import annotations

import os
from dataclasses import dataclass

SKIP_DIRS = {
    ".git", ".venv", ".venv-mem0", ".agent-data", "node_modules",
    "__pycache__", ".models", ".datasets", ".pytest_cache", ".idea",
    ".ruff_cache", ".mypy_cache", ".tox", ".nox",
}
# 原实现上限 200：仓库根目录（CLI 默认 --cwd .）轻松超过 200 个文件，
# 新增文件可能把边界上的文件挤出快照，产生一对虚假的 added/deleted。
# 现在提高到 5000，并跳过缓存目录；仍保留上限避免超大工作区拖慢审查。
MAX_FILES = 5000
MAX_CONTENT_CHARS = 4000


@dataclass
class FileChange:
    path: str
    kind: str  # added | modified | deleted
    content: str = ""


class ArtifactSnapshot:
    def __init__(self, cwd: str):
        self.cwd = cwd

    # 负责采集工作目录下所有文件的指纹快照，作为执行任务前后的对比基线
    def capture(self) -> dict[str, tuple[int, int]]:
        # 原实现用 sha256 且跳过 >1MB 文件：900KB 文件 append 到 1.1MB 后，
        # 前一次有、后一次没有，diff 会误报 deleted。现在用 (size, mtime_ns)
        # 覆盖所有大小，大文件也能检测到修改；内容渲染仍由 _content 截断。
        snapshot: dict[str, tuple[int, int]] = {}
        for root, dirs, files in os.walk(self.cwd):
            dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
            for name in files:
                path = os.path.join(root, name)
                try:
                    stat = os.stat(path)
                except OSError:
                    continue
                snapshot[os.path.relpath(path, self.cwd)] = (
                    stat.st_size,
                    stat.st_mtime_ns,
                )
                if len(snapshot) >= MAX_FILES:
                    return snapshot
        return snapshot

    def diff(
        self,
        before: dict[str, tuple[int, int]],
        after: dict[str, tuple[int, int]],
    ) -> list[FileChange]:
        changes = []
        for path in sorted(after.keys() - before.keys()):
            changes.append(FileChange(path, "added", self._content(path)))
        for path in sorted(before.keys() & after.keys()):
            if before[path] != after[path]:
                changes.append(FileChange(path, "modified", self._content(path)))
        for path in sorted(before.keys() - after.keys()):
            changes.append(FileChange(path, "deleted", ""))
        return changes

    def _content(self, path: str) -> str:
        full = os.path.join(self.cwd, path)
        try:
            with open(full, "rb") as file:
                raw = file.read(MAX_CONTENT_CHARS * 4)
        except OSError:
            return "(无法读取)"
        if b"\x00" in raw[:1024]:
            return "(二进制文件)"
        return raw.decode("utf-8", errors="replace")[:MAX_CONTENT_CHARS]


def render_changes(
    changes: list[FileChange], max_chars: int = 20000
) -> str:
    if not changes:
        return "(无变更)"
    parts = []
    for change in changes:
        if change.kind == "deleted":
            parts.append(f"- {change.path} (deleted)")
        else:
            parts.append(
                f"- {change.path} ({change.kind})\n{change.content}"
            )
    text = "\n\n".join(parts)
    return text[:max_chars]
