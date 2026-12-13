"""v0.2 业务契约：任务、路由、工具调用、证据、验收结果。"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Intent(str, Enum):
    LOGISTICS_EXCEPTION = "logistics_exception"
    RETURN_REFUND = "return_refund"
    POLICY_QUERY = "policy_query"
    OTHER = "other"


class RiskLevel(str, Enum):
    READ = "read"
    WRITE_LOW = "write_low"
    WRITE_HIGH = "write_high"


class TaskStatus(str, Enum):
    RECEIVED = "received"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ToolCallStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"


class ApprovalStatus(str, Enum):
    PENDING = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


class QueryUnderstanding(BaseModel):
    """意图识别结果。LLM 输出和规则输出都落到这个模型上校验。"""

    intent: Intent = Intent.OTHER
    order_id: Optional[str] = None
    issue: Optional[str] = None


class AgentSpec(BaseModel):
    """能力注册表条目：路由只能在 handles 声明的意图里选它。"""

    name: str
    description: str
    handles: List[Intent] = Field(default_factory=list)


class RouteDecision(QueryUnderstanding):
    """规则/LLM/级联路由的统一输出；v0.3 换 Laya/JEV 时接口不变。"""

    choice: Optional[str] = None  # 选中的 AgentSpec.name
    # 原实现默认 1.0：规则从没赋值，却表现为“完全确定”，无法做阈值/弃权。
    # 现在默认 0.0，由路由实现显式给出。
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    risk: Optional[RiskLevel] = None  # 预判风险；最终风险由 Supervisor 按证据复核
    need_human: bool = False
    reason: str = ""
    source: str = "rules"


class TaskState(BaseModel):
    task_id: str
    user_query: str
    intent: Intent = Intent.OTHER
    slots: Dict[str, Any] = Field(default_factory=dict)
    status: TaskStatus = TaskStatus.RECEIVED
    step_count: int = 0
    idempotency_key: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str = Field(default_factory=now_str)
    updated_at: str = Field(default_factory=now_str)


class ToolCallRecord(BaseModel):
    call_id: str
    task_id: str
    tool_name: str
    arguments: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None
    status: ToolCallStatus = ToolCallStatus.SUCCESS
    latency_ms: int = 0
    created_at: str = Field(default_factory=now_str)


class Artifact(BaseModel):
    artifact_id: str
    task_id: str
    kind: str
    payload: Dict[str, Any]
    created_at: str = Field(default_factory=now_str)


class Evidence(BaseModel):
    """一次任务的可审计证据。

    原实现用裸 dict 在各角色和 Verifier 之间传，字段拼错只有运行时才报；
    现在四种模式共用这一个结构，`model_dump()` 后仍可直接落库/写 trace。
    """

    logistics_result: Optional[Dict[str, Any]] = None
    is_exception: Optional[bool] = None
    reasons: List[str] = Field(default_factory=list)
    ticket_result: Optional[Dict[str, Any]] = None
    order_result: Optional[Dict[str, Any]] = None
    policy_hits: Optional[Dict[str, Any]] = None
    eligibility: Optional[Dict[str, Any]] = None
    refund_request: Optional[Dict[str, Any]] = None


class VerificationResult(BaseModel):
    """Verifier 的验收结果；passed=False 时任务失败并保留原因。"""

    passed: bool
    reasons: List[str] = Field(default_factory=list)
    evidence_ok: bool = True
    risk_ok: bool = True
