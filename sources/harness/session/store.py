"""跨任务会话存储（D3）。

借鉴：
- pi：历史只 append，不重写；恢复时按顺序重建 messages。
- 业界实践：压缩摘要作为一条消息写回历史，而不是删原记录。
- dsh：记录会话开始时的 cwd，恢复时提示环境变化。

与 trace 的区别：
- trace：单任务审计，按事件回放。
- session：跨任务上下文，用于恢复对话。
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime

SESSION_DIR = os.environ.get(
    "HARNESS_SESSION_DIR",
    os.path.join(".agent-data", "sessions", "harness"),
)


def new_session_id() -> str:
    # 原实现只有随机 id，文件名看不出创建时间；现在把时间放进 session id，
    # 文件名（{session_id}.jsonl）自然带时间，便于审计。
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    return f"s_{stamp}_{uuid.uuid4().hex[:8]}"


class SessionStore:
    def __init__(self, session_id: str | None = None, base_dir: str = SESSION_DIR):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)
        self.session_id = session_id or new_session_id()
        self.path = os.path.join(base_dir, f"{self.session_id}.jsonl")

    def append(
        self,
        role: str,
        content: str,
        task_id: str = "",
        kind: str = "message",
        **meta,
    ) -> None:
        record = {
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": self.session_id,
            "task_id": task_id,
            "role": role,
            "content": content,
            "kind": kind,
            **meta,
        }
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        records = []
        with open(self.path, encoding="utf-8") as file:
            for line in file:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def messages(self, limit: int = 60) -> list[dict]:
        """最近的消息与压缩摘要，按写入顺序还原成 LLM messages。"""
        records = [
            record
            for record in self.load()
            if record.get("kind") in ("message", "summary")
        ]
        if limit:
            records = records[-limit:]
        return [
            {
                "role": record.get("role", "user"),
                "content": record.get("content", ""),
            }
            for record in records
        ]

    def summaries(self, limit: int = 2) -> list[dict]:
        # 只保留“压缩”过的部分
        records = [
            record
            for record in self.load()
            if record.get("kind") == "summary"
        ]
        records = records[-limit:]
        return [
            {"role": "user", "content": record.get("content", "")}
            for record in records
        ]

    def recent_messages(
        self, max_tasks: int = 2, limit: int = 60
    ) -> list[dict]:
        """只带最近 N 个任务的历史。
        原实现带整个会话最近 60 条，很久以前的任务会污染当前问题
        """
        records = [
            record
            for record in self.load()
            if record.get("kind") in ("message", "summary")
        ]
        task_ids: list[str] = []
        for record in reversed(records):
            task_id = record.get("task_id") or ""
            if task_id and task_id not in task_ids:
                task_ids.append(task_id)
                if len(task_ids) >= max_tasks:
                    break
        if task_ids:
            records = [
                record
                for record in records
                if (record.get("task_id") or "") in task_ids
            ]
        if limit:
            records = records[-limit:]
        return [
            {
                "role": record.get("role", "user"),
                "content": record.get("content", ""),
            }
            for record in records
        ]

    def cwd(self) -> str | None:
        for record in self.load():
            if record.get("kind") == "session_start":
                return record.get("cwd")
        return None

    def touch_latest(self) -> None:
        os.makedirs(self.base_dir, exist_ok=True)
        with open(
            os.path.join(self.base_dir, "latest"), "w", encoding="utf-8"
        ) as file:
            file.write(self.session_id)

    @classmethod
    def latest_id(cls, base_dir: str = SESSION_DIR) -> str | None:
        path = os.path.join(base_dir, "latest")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as file:
            value = file.read().strip()
        return value or None

    @classmethod
    def open_latest(cls, base_dir: str = SESSION_DIR) -> "SessionStore | None":
        # 读 .agent-data/sessions/harness/latest 这个指针文件，
        # 内容是上次 touch_latest() 写进去的 session_id
        session_id = cls.latest_id(base_dir)
        if not session_id:
            return None
        # latest 可能指向未落盘的空会话（例如锁冲突提前退出）；
        # 此时回退到最近一个真实存在的 session，而不是直接新建。
        if os.path.exists(
            os.path.join(base_dir, f"{session_id}.jsonl")
        ):
            return cls(session_id, base_dir)
        candidates = []
        for name in os.listdir(base_dir):
            if name.startswith("s_") and name.endswith(".jsonl"):
                path = os.path.join(base_dir, name)
                candidates.append(
                    (os.path.getmtime(path), name[: -len(".jsonl")])
                )
        if candidates:
            return cls(max(candidates)[1], base_dir)
        return None
