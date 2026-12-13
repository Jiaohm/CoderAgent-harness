"""D1 数据契约：任务、步骤、终止原因。"""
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
    """任务状态。轨迹 = steps，messages 由 loop 持有，不在这里复制。"""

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
    # 上一轮任务的摘要：只用于构造模型上下文，不参与验收。
    prior_context: str = ""
    # 是否发生过成功的写操作（write 工具或带重定向的 bash）。
    wrote: bool = False
    # 上下文压缩次数，用于观测与评测。
    compactions: int = 0
    # 最近一次请求的真实 prompt_tokens；0 表示拿不到，退回字符估算。
    last_prompt_tokens: int = 0
    # D6 审查结果；review_approved=None 表示未触发审查。
    review_rounds: int = 0     # 实际跑了几轮审查
    review_tokens: int = 0   # 审查者累计成本（不并入 state.tokens）
    review_steps: int = 0
    review_approved: bool | None = None
    changed_files: List[str] = field(default_factory=list)  # 快照出的变更清单
