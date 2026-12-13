"""JSONL Trace：每个任务一个文件，按发生顺序追加。"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

from sources.harness.core.contracts import now_str
from sources.harness.core.workspace import runtime_subdir


class TraceWriter:
    def __init__(self, task_id: str, trace_dir: Optional[str] = None):
        self.task_id = task_id
        self.trace_dir = trace_dir or runtime_subdir("traces")
        os.makedirs(self.trace_dir, exist_ok=True)
        # 原实现用 {task_id}.jsonl，复跑同名任务会覆盖/追加，无法按时间审计。
        # 现在文件名前缀当前时间（毫秒），每次运行独立，便于回放和清理。
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        self.path = os.path.join(
            self.trace_dir, f"{stamp}_{task_id}.jsonl"
        )
        self._seq = 0

    def write(self, event: str, payload: Optional[Dict[str, Any]] = None) -> None:
        record = {
            "seq": self._seq,
            "ts": now_str(),
            "task_id": self.task_id,
            "event": event,
            **(payload or {}),
        }
        self._seq += 1
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
