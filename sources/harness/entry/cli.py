"""python -m sources.harness.entry.cli --task "..." [--dry-run] [--cwd .]

不带 --task 时进入交互模式：
输入任务 -> 实时看每一步 -> 完成后再输入下一个，exit 退出。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

from sources.harness.core.embedding import get_embedder
from sources.harness.control.checkpoint import CheckpointStore
from sources.harness.session.console import (
    ProgressLLM,
    configure_console,
    style,
)
from sources.harness.core.llm import DeepSeekLLM, FakeLLM
from sources.harness.control.lock import WorkspaceBusy, WorkspaceLock
from sources.harness.memory.service import build_memory_service
from sources.harness.core.loop import AgentLoop
from sources.harness.integrations.mcp_client import load_mcp_servers
from sources.harness.core.models import TaskState
from sources.harness.review.reviewer import DualAgentRunner, Reviewer
from sources.harness.control.scope import TaskScope
from sources.harness.session.store import SessionStore
from sources.harness.integrations.skill import SkillRegistry
from sources.harness.control.tools import build_registry
from sources.harness.core.trace import TraceWriter

DRY_RUN_REPLIES = [
    "```bash\necho hello from harness\npwd\n```",
    "```done\n演示完成\n```",
]

EXIT_WORDS = {"exit", "quit", "q", "退出"}


def _display_path(path: str) -> str:
    """把绝对路径转成相对当前目录的显示路径；失败时原样返回。"""
    try:
        return os.path.relpath(path, os.getcwd())
    except ValueError:
        return path


def _display_trace(path: str) -> str:
    return os.path.basename(path)


class ApprovalPolicy:
    """交互式人工确认；非 TTY 默认拒绝，避免后台任务卡住。"""

    def __init__(self):
        self._always: set[str] = set()

    @staticmethod
    def _signature(name: str, args: dict) -> str:
        return f"{name}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"

    def ask(self, name: str, args: dict, reason: str) -> bool:
        signature = self._signature(name, args)
        if signature in self._always:
            return True
        if not sys.stdin.isatty():
            return False
        print(style("⚠ 需要确认", "yellow"))
        print(f"  工具: {name}")
        detail = (
            str(args.get("command", ""))
            if name == "bash"
            else json.dumps(args, ensure_ascii=False)
        )
        if detail:
            print(f"  参数: {detail}")
        print(f"  原因: {reason}")
        try:
            answer = input("允许执行？[y/N/a] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if answer in ("a", "always"):
            self._always.add(signature)
            return True
        return answer in ("y", "yes", "是")


def _make_confirm(trace, policy: ApprovalPolicy):
    def confirm(name: str, args: dict, reason: str) -> bool:
        trace.write(
            "approval_required",
            {"tool": name, "args": args, "reason": reason},
        )
        approved = policy.ask(name, args, reason)
        trace.write(
            "approval_decision",
            {"tool": name, "args": args, "approved": approved},
        )
        return approved

    return confirm


def _run_task(args, runtime: dict, task: str, interactive: bool) -> None:
    """执行一个任务；单任务模式与交互模式共用这一条流程。
    """
    cwd = runtime["cwd"]
    lock = WorkspaceLock(
        cwd,
        args.lock_timeout,
        on_wait=lambda: print("另一个终端正在使用该工作区，等待..."),
    )
    try:
        lock.acquire()
    except WorkspaceBusy as exc:
        if interactive:
            print(f"错误：{exc}，本次任务跳过")
            return
        print(f"错误：{exc}")
        raise SystemExit(2)

    # 拿到锁、真正开始任务后才更新 latest；锁冲突/提前退出不应污染会话指针。
    runtime["session"].touch_latest()
    task_id = "hz_" + uuid.uuid4().hex[:12]
    trace = TraceWriter(
        task_id, trace_dir=os.path.join(".agent-data", "traces", "harness")
    )
    scope = TaskScope(cwd, task)
    checkpoint = CheckpointStore(cwd, task_id)
    runtime["registry"].scope = scope
    runtime["registry"].checkpoint = checkpoint
    approval = runtime.get("approval")
    if approval:
        runtime["registry"].confirm = _make_confirm(trace, approval)
    try:
        state = TaskState(task_id=task_id, task=task, cwd=cwd)
        base_llm = runtime["make_llm"]()
        llm = ProgressLLM(base_llm)
        executor = AgentLoop(
            llm,
            runtime["registry"],
            trace,
            max_steps=args.max_steps,
            context_window=args.context_window,
            verbose=args.verbose,
            display=True,
            observe=args.observe,
            session=runtime["session"],
            skills=runtime["skills"],
            mcp=runtime["mcp"],
            memory=runtime["memory"],
        )
        if args.review:
            reviewer = Reviewer(
                ProgressLLM(base_llm, "Reviewing"),
                runtime["review_registry"],
                trace,
            )
            runner = DualAgentRunner(
                executor, reviewer, trace, max_rounds=args.review_max_rounds
            )
            runner.run(state)
            print(
                f"review: approved={state.review_approved} "
                f"rounds={state.review_rounds} "
                f"tokens={state.review_tokens}"
            )
        else:
            executor.run(state)
    finally:
        # 任务级状态不跨任务保留，避免下一个任务误用上一个的 scope/checkpoint。
        runtime["registry"].scope = None
        runtime["registry"].checkpoint = None
        runtime["registry"].confirm = None
        lock.release()

    if interactive:
        print(style(f"trace: {_display_trace(trace.path)}", "dim"))
        return
    print(style(f"task:   {task_id}", "dim"))
    print(style(f"session: {runtime['session'].session_id}", "dim"))
    print(style(f"trace:  {_display_trace(trace.path)}", "dim"))


def main() -> None:
    configure_console()

    parser = argparse.ArgumentParser(description="D1 CoderAgent")
    parser.add_argument(
        "--task", default=None,
        help="要完成的任务；不传则进入交互模式",
    )
    parser.add_argument("--cwd", default=".", help="工作目录")
    parser.add_argument("--max-steps", type=int, default=12)
    # 演示/测试上下文压缩时需要调小窗口才能快速触发；生产保持默认即可。
    parser.add_argument(
        "--context-window", type=int, default=60000,
        help="上下文窗口 token 数（60%% 时触发压缩）",
    )
    parser.add_argument("--timeout", type=int, default=60, help="单条命令超时秒数")
    parser.add_argument("--dry-run", action="store_true", help="用 FakeLLM，不调用真实模型")
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="模型温度；评测建议固定 0",
    )
    parser.add_argument("--verbose", action="store_true", help="实时打印每一步")
    parser.add_argument("--observe", action="store_true", help="只记录不执行")
    parser.add_argument("--resume", action="store_true", help="恢复最近一次会话")
    parser.add_argument("--session", default=None, help="指定会话 id")
    parser.add_argument(
        "--new-session", action="store_true", help="交互模式强制新会话",
    )
    parser.add_argument("--no-skills", action="store_true", help="关闭 skill 加载")
    parser.add_argument("--no-mcp", action="store_true", help="关闭 MCP")
    parser.add_argument("--no-memory", action="store_true", help="关闭长期记忆")
    parser.add_argument(
        "--memory-tenant", default="default", help="长期记忆租户"
    )
    parser.add_argument(
        "--review", action="store_true", help="开启执行者+审查者双 Agent"
    )
    parser.add_argument(
        "--review-max-rounds", type=int, default=2,
        help="最多审查轮次（默认 2）",
    )
    parser.add_argument(
        "--lock-timeout", type=float, default=30.0,
        help="等待同一工作区锁的秒数；0 表示立即失败",
    )
    args = parser.parse_args()

    cwd = os.path.abspath(args.cwd)
    interactive = args.task is None

    real_llm = None if args.dry_run else DeepSeekLLM(temperature=args.temperature)

    def make_llm():
        return FakeLLM(list(DRY_RUN_REPLIES)) if args.dry_run else real_llm

    skills = None if args.no_skills else SkillRegistry()
    mcp = None if args.no_mcp else load_mcp_servers("mcp.json", cwd)
    memory = (
        None
        if args.no_memory
        else build_memory_service(
            embedder=get_embedder(),
            tenant_id=args.memory_tenant,
        )
    )
    registry = build_registry(cwd, args.timeout, skills, mcp)
    review_registry = (
        build_registry(cwd, args.timeout, skills, None, read_only=True)
        if args.review
        else None
    )

    if args.task is not None:
        # 单任务模式：会话选择与原实现一致。
        if args.resume:
            session = SessionStore.open_latest() or SessionStore()
        elif args.session:
            session = SessionStore(args.session)
        else:
            session = SessionStore()
    else:
        # --new-session 强制新开，--session 固定到指定会话。
        if args.session:
            session = SessionStore(args.session)
            session_mode = "pinned"
        elif args.new_session:
            session = SessionStore()
            session_mode = "new"
        else:
            latest = SessionStore.open_latest()
            session = latest or SessionStore()
            session_mode = "resumed" if latest else "new"
        print(
            f"CoderAgent | cwd={_display_path(cwd)} | "
            f"session={session.session_id} ({session_mode}) | "
            f"输入任务，exit 退出"
        )
    runtime = {
        "cwd": cwd,
        "make_llm": make_llm,
        "skills": skills,
        "mcp": mcp,
        "memory": memory,
        "registry": registry,
        "review_registry": review_registry,
        "session": session,
        "approval": ApprovalPolicy(),
    }

    try:
        if args.task is not None:
            _run_task(args, runtime, args.task, interactive=False)
        else:
            while True:
                try:
                    task = input("\n任务> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not task:
                    continue
                if task.lower() in EXIT_WORDS:
                    break
                try:
                    _run_task(args, runtime, task, interactive=True)
                except KeyboardInterrupt:
                    print("\n[已中断]")
    finally:
        if mcp:
            mcp.close()
        if memory:
            memory.close()

    if interactive:
        session_tokens = sum(
            record.get("tokens", 0)
            for record in session.load()
            if record.get("kind") == "task_end"
        )
        print(f"session tokens: {session_tokens}")
        print("bye")


if __name__ == "__main__":
    main()
