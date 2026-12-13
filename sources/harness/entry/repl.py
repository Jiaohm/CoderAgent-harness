"""交互式终端 Agent：输入任务 -> 实时看每一步 -> 继续下一个。

兼容入口：交互模式已合并进 cli.py（不带 --task 即进入），且支持
--review / --context-window / --session 等全部参数。本入口保留原实现
供旧命令继续使用，新用法以 cli 为准：
    python -m sources.harness.entry.cli --cwd .          # 交互模式
    python -m sources.harness.entry.repl --dry-run       # 旧入口（能力为其子集）

启动：
    python -m sources.harness.entry.repl
    python -m sources.harness.entry.repl --dry-run
"""
from __future__ import annotations

import argparse
import os
import uuid

from sources.harness.core.embedding import get_embedder
from sources.harness.control.checkpoint import CheckpointStore
from sources.harness.session.console import configure_console
from sources.harness.core.llm import DeepSeekLLM, FakeLLM
from sources.harness.control.lock import WorkspaceBusy, WorkspaceLock
from sources.harness.memory.service import build_memory_service
from sources.harness.core.loop import AgentLoop
from sources.harness.integrations.mcp_client import load_mcp_servers
from sources.harness.core.models import TaskState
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


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="交互式终端 Agent")
    parser.add_argument("--cwd", default=".", help="工作目录")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true", help="不调用真实模型")
    parser.add_argument("--observe", action="store_true", help="只记录不执行")
    parser.add_argument("--new-session", action="store_true", help="强制新会话")
    parser.add_argument("--no-skills", action="store_true", help="关闭 skill 加载")
    parser.add_argument("--no-mcp", action="store_true", help="关闭 MCP")
    parser.add_argument("--no-memory", action="store_true", help="关闭长期记忆")
    parser.add_argument(
        "--lock-timeout", type=float, default=30.0,
        help="等待同一工作区锁的秒数；0 表示立即失败",
    )
    args = parser.parse_args()

    cwd = os.path.abspath(args.cwd)
    real_llm = None if args.dry_run else DeepSeekLLM()
    skills = None if args.no_skills else SkillRegistry()
    mcp = None if args.no_mcp else load_mcp_servers("mcp.json", cwd)
    memory = (
        None
        if args.no_memory
        # 默认repo = PostgresMemoryRepository()
        else build_memory_service(embedder=get_embedder())
    )
    registry = build_registry(cwd, args.timeout, skills, mcp)
    # D3：默认恢复最近会话，跨重启保留完整历史；--new-session 强制新开。
    if args.new_session:
        session = SessionStore()
    else:
        session = SessionStore.open_latest() or SessionStore()
    session.touch_latest()
    print(
        f"终端 Agent | cwd={cwd} | session={session.session_id} | "
        f"输入任务，exit 退出"
    )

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
            with WorkspaceLock(
                cwd,
                args.lock_timeout,
                on_wait=lambda: print("另一个终端正在使用该工作区，等待..."),
            ):
                task_id = "hz_" + uuid.uuid4().hex[:12]
                registry.scope = TaskScope(cwd, task)
                registry.checkpoint = CheckpointStore(cwd, task_id)
                trace = TraceWriter(
                    task_id,
                    trace_dir=os.path.join(".agent-data", "traces", "harness"),
                )
                state = TaskState(task_id=task_id, task=task, cwd=cwd)
                # dry-run 每个任务重建脚本，否则第二个任务会直接拿到上一个的 done。
                llm = FakeLLM(DRY_RUN_REPLIES) if args.dry_run else real_llm
                AgentLoop(
                    llm,
                    registry,
                    trace,
                    max_steps=args.max_steps,
                    verbose=True,
                    observe=args.observe,
                    session=session,
                    skills=skills,
                    mcp=mcp,
                    memory=memory,
                ).run(state)
                print(f"trace: {trace.path}")
        except WorkspaceBusy as exc:
            print(f"错误：{exc}，本次任务跳过")
            continue
        except KeyboardInterrupt:
            print("\n[已中断]")
        finally:
            registry.scope = None
            registry.checkpoint = None

    if mcp:
        mcp.close()
    if memory:
        memory.close()
    session_tokens = sum(
        record.get("tokens", 0)
        for record in session.load()
        if record.get("kind") == "task_end"
    )
    print(f"session tokens: {session_tokens}")
    print("bye")


if __name__ == "__main__":
    main()
