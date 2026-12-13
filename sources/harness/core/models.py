
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Step:
    """一次工具调用及其观察结果。"""

    index: int
    action: str
    observation: str
    ok: bool
    latency_ms: int


@dataclass
class TaskState:
    """任务状态"""

    task_id: str
    task: str
    cwd: str
    max_steps: int = 12
    max_tokens: int = 60000
    steps: List[Step] = field(default_factory=list)
    tokens: int = 0
    status: str = "running"  # running | done | failed
    stop_reason: str = ""
    result: str = ""
    prior_context: str = ""
    wrote: bool = False
    compactions: int = 0
    last_prompt_tokens: int = 0
    review_rounds: int = 0     # 实际跑了几轮审查
    review_tokens: int = 0   # 审查者累计成本
    review_steps: int = 0
    review_approved: bool | None = None
    changed_files: List[str] = field(default_factory=list)  # 快照出的变更清单
