"""Harness 演示服务器：FastAPI + SSE。

启动：
    python -m sources.harness.entry.server --port 8011
打开 http://127.0.0.1:8011

设计取舍：
- 不复用原前端（React API），因为数据结构不匹配；
  这里用单页 HTML + SSE，改动面最小。
- AgentLoop 是同步的，放在后台线程跑，事件通过 queue 推给 SSE。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import threading
import uuid

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from sources.harness.core.embedding import get_embedder
from sources.harness.control.checkpoint import CheckpointStore
from sources.harness.session.console import configure_console
from sources.harness.core.llm import DeepSeekLLM
from sources.harness.control.lock import WorkspaceBusy, WorkspaceLock
from sources.harness.core.loop import AgentLoop
from sources.harness.integrations.mcp_client import load_mcp_servers
from sources.harness.memory.service import (
    PostgresMemoryRepository,
    build_memory_service,
)
from sources.harness.core.models import TaskState
from sources.harness.review.reviewer import DualAgentRunner, Reviewer
from sources.harness.control.scope import TaskScope
from sources.harness.session.store import SessionStore
from sources.harness.integrations.skill import SkillRegistry
from sources.harness.control.tools import build_registry
from sources.harness.core.trace import TraceWriter

app = FastAPI(title="Harness Agent")

CWD = os.path.abspath(os.getcwd())
TRACE_DIR = os.path.join(".agent-data", "traces", "harness")
# 原实现是 dirname(__file__)/web；server 移入 entry/ 后该路径失效，
# 静态页面在 harness/web，需上溯一层。
WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")

SKILLS = SkillRegistry()
NO_MCP = os.environ.get("HARNESS_NO_MCP") == "1"
MCP = None if NO_MCP else load_mcp_servers(os.path.join(CWD, "mcp.json"), CWD)
REGISTRY = build_registry(CWD, 60, SKILLS, MCP)
# 新增：网页端接入长期记忆（原实现 AgentLoop 不传 memory，网页端完全没有记忆）。
# 存储与 CLI 一致：默认 postgres，连不上回退 SQLite；HARNESS_NO_MEMORY=1 可关。
#
# 注意：任务跑在后台线程，而 sqlite3 连接默认禁止跨线程使用
# （check_same_thread=True），主线程建好的连接在任务线程里一用就抛异常，
# 且被 loop 里的 try/except 静默吞掉——网页端会表现为“记忆完全不生效”。
# 因此这里只在启动时探测一次后端类型，真正的 MemoryService 在每个任务
# 自己的线程里创建、用完关闭。
NO_MEMORY = os.environ.get("HARNESS_NO_MEMORY") == "1"
MEMORY_TENANT = os.environ.get("HARNESS_MEMORY_TENANT", "default")
MEMORY_BACKEND = None
if not NO_MEMORY:
    _probe = build_memory_service(tenant_id=MEMORY_TENANT)
    MEMORY_BACKEND = (
        "postgres" if isinstance(_probe.repo, PostgresMemoryRepository)
        else "sqlite"
    )
    _probe.close()
# 新增：审查者专用只读 registry（不传 MCP，理由同 cli.py）。
REVIEW_REGISTRY = build_registry(CWD, 60, SKILLS, None, read_only=True)
LLM = DeepSeekLLM()
TASKS: dict[str, dict] = {}


class RunRequest(BaseModel):
    task: str
    max_steps: int = 12
    observe: bool = False
    # 新增：双 Agent 审查与上下文窗口；不传时与原行为一致。
    review: bool = False
    review_max_rounds: int = 2
    context_window: int = 60000
    # 新增：会话 id。前端首次不传，之后回传同一个 id，
    # 任务之间共享对话历史（原实现每个任务都是全新会话）。
    session_id: str | None = None


class QueueTrace:
    """写文件的同时把每条 trace 推给 SSE。"""

    def __init__(self, task_id: str, events: queue.Queue):
        self.writer = TraceWriter(task_id, trace_dir=TRACE_DIR)
        self.path = self.writer.path
        self.events = events

    def write(self, event: str, payload=None):
        record = self.writer.write(event, payload)
        self.events.put({"type": "event", "record": record})
        return record


def _run(
    request: RunRequest, task_id: str, events: queue.Queue,
    session: SessionStore | None = None,
) -> None:
    # session 放在最后并保底新建：旧调用方（测试）按旧顺序传参仍可用。
    session = session or SessionStore()
    session.touch_latest()
    trace = QueueTrace(task_id, events)
    state = TaskState(task_id=task_id, task=request.task, cwd=CWD)
    # 连接必须在任务线程里创建（见上方 MEMORY_BACKEND 的说明）。
    memory = (
        None
        if MEMORY_BACKEND is None
        else build_memory_service(
            backend=MEMORY_BACKEND,
            embedder=get_embedder(),
            tenant_id=MEMORY_TENANT,
        )
    )
    try:
        with WorkspaceLock(
            CWD,
            30,
            on_wait=lambda: events.put(
                {"type": "waiting", "message": "另一个终端正在使用该工作区，等待..."}
            ),
        ):
            REGISTRY.scope = TaskScope(CWD, request.task)
            REGISTRY.checkpoint = CheckpointStore(CWD, task_id)
            try:
                executor = AgentLoop(
                    LLM,
                    REGISTRY,
                    trace,
                    max_steps=request.max_steps,
                    context_window=request.context_window,
                    verbose=False,
                    observe=request.observe,
                    session=session,
                    skills=SKILLS,
                    mcp=MCP,
                    # 新增：网页端从此走长期记忆（注入 + 任务结束抽取）。
                    memory=memory,
                )
                # 新增：--review 等价能力；审查事件经 QueueTrace 推给 SSE。
                if request.review:
                    reviewer = Reviewer(LLM, REVIEW_REGISTRY, trace)
                    DualAgentRunner(
                        executor, reviewer, trace,
                        max_rounds=request.review_max_rounds,
                    ).run(state)
                else:
                    executor.run(state)
            finally:
                # scope/checkpoint 必须在锁内清理；锁外的 busy 请求
                # 不能碰它们，否则会清掉正在运行任务的保护。
                REGISTRY.scope = None
                REGISTRY.checkpoint = None
    except WorkspaceBusy as exc:
        state.status = "failed"
        state.stop_reason = "workspace_busy"
        events.put({"type": "error", "error": str(exc)})
    except Exception as exc:  # 服务端异常也要推给前端，不能静默
        events.put({"type": "error", "error": str(exc)})
    finally:
        # 任务线程自己建的记忆连接，任务结束线程内关闭。
        if memory:
            memory.close()
    events.put(
        {
            "type": "finished",
            "status": state.status,
            "reason": state.stop_reason,
            "tokens": state.tokens,
            "steps": len(state.steps),
            "result": state.result,
            "trace": trace.path,
            "session_id": session.session_id,
            # 新增：把审查结论一并返回，页面 stats 行展示。
            "review": (
                {
                    "approved": state.review_approved,
                    "rounds": state.review_rounds,
                    "tokens": state.review_tokens,
                }
                if request.review
                else None
            ),
        }
    )


@app.post("/api/run")
def run(request: RunRequest):
    task_id = "hz_" + uuid.uuid4().hex[:12]
    events: queue.Queue = queue.Queue()
    # 新增：带 session_id 就续用同一会话，否则新建；id 随响应返回给前端。
    session = (
        SessionStore(request.session_id)
        if request.session_id
        else SessionStore()
    )
    TASKS[task_id] = {"events": events}
    threading.Thread(
        target=_run, args=(request, task_id, events, session), daemon=True
    ).start()
    return {"task_id": task_id, "session_id": session.session_id}


@app.get("/api/events/{task_id}")
def events(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        return PlainTextResponse("unknown task", status_code=404)

    def stream():
        while True:
            try:
                item = task["events"].get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            if item.get("type") == "finished":
                break

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/trace/{task_id}")
def trace(task_id: str):
    # 原实现按 {task_id}.jsonl 精确查找；TraceWriter 现在文件名带时间，
    # 改为找最新的 *_{task_id}.jsonl，并兼容旧的无时间前缀文件。
    matches = sorted(
        glob.glob(os.path.join(TRACE_DIR, f"*_{task_id}.jsonl"))
    )
    if not matches:
        matches = [os.path.join(TRACE_DIR, f"{task_id}.jsonl")]
    path = matches[-1]
    if not os.path.exists(path):
        return PlainTextResponse("not found", status_code=404)
    with open(path, encoding="utf-8") as file:
        return PlainTextResponse(file.read(), media_type="application/jsonl")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(WEB_DIR, "harness.html"), encoding="utf-8") as file:
        return file.read()


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="Harness 演示服务器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
