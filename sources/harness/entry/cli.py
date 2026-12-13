"""python -m sources.harness.entry.cli --task "..." [--dry-run] [--cwd .]

不带 --task 时进入交互模式（原 repl.py 的流程合并到这里）：
输入任务 -> 实时看每一步 -> 完成后再输入下一个，exit 退出。
两个模式共用同一套参数与运行环境；交互模式额外支持 --review /
--context-window / --session，不再需要单独维护两份入口逻辑。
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

    原实现：cli.py 的 main() 直接写死单任务流程（锁、trace、scope 都在
    main 里），repl.py 另有一份几乎相同的循环体。合并后：
    - registry 只在启动时构建一次，scope/checkpoint 按任务替换
      （沿用 repl.py 的做法；cli.py 原来是在构建时传入，等价）；
    - 锁、trace、task_id 每个任务重新获取/创建（repl.py 的做法）。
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
            # 新增：把 --context-window 透传给 AgentLoop；不传时与原实现等价（默认 60000）。
            context_window=args.context_window,
            # --verbose 只控制工具输出是否全量；默认由 display 渲染紧凑进度。
            verbose=args.verbose,
            display=True,
            observe=args.observe,
            session=runtime["session"],
            skills=runtime["skills"],
            mcp=runtime["mcp"],
            memory=runtime["memory"],
        )
        # 原实现只有单 Agent：执行者自己说完成就结束。
        # 新实现保留原路径；--review 时才多跑一个只读审查者。
        if args.review:
            # 审查者只给 read/list/search；MCP server 可能暴露 exec/apply_patch
            # 这类名字看不出写操作的工具，所以不把 MCP 传给审查者。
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
        # 交互模式沿用 repl.py 的简洁输出：每步由 verbose 打印，这里只报 trace。
        print(style(f"trace: {_display_trace(trace.path)}", "dim"))
        return
    print(style(f"task:   {task_id}", "dim"))
    print(style(f"session: {runtime['session'].session_id}", "dim"))
    print(style(f"trace:  {_display_trace(trace.path)}", "dim"))


def main() -> None:
    # 原实现：只把 sys.stdout 改成 UTF-8。Git Bash 按 UTF-8 解释所以正常，
    # 但 cmd / PowerShell 的控制台代码页仍是 GBK，UTF-8 字节被当 GBK 解码，
    # 中文依旧乱码。现在先切控制台代码页到 65001，再统一 UTF-8 输出。
    configure_console()

    parser = argparse.ArgumentParser(description="D1 CoderAgent")
    # 新增：--task 改为可选。不传时进入交互模式（原 repl.py 的能力），
    # 传了就是原来的单任务模式，行为不变。
    parser.add_argument(
        "--task", default=None,
        help="要完成的任务；不传则进入交互模式",
    )
    parser.add_argument("--cwd", default=".", help="工作目录")
    parser.add_argument("--max-steps", type=int, default=12)
    # 新增：上下文窗口大小。原实现写死 60000（AgentLoop 默认值），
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
    # 新增：交互模式下强制新开会话（原 repl.py 的 --new-session）；
    # 单任务模式本来就是新会话，此参数无影响。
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
    # 用 is None 判断：--task ""（空字符串）仍按单任务执行，与原行为一致。
    interactive = args.task is None

    # 原实现：cli.py 与 repl.py 各自重复构建一遍这些组件。
    # 合并后只在启动时构建一次，两个模式共享。
    real_llm = None if args.dry_run else DeepSeekLLM(temperature=args.temperature)

    def make_llm():
        # dry-run 每个任务重建脚本化回复（原 repl.py 的做法），
        # 否则交互模式下第二个任务会直接拿到上一个的 done。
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
    # --review 的只读 registry 与任务无关，启动时建一次即可。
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
        # 交互模式：默认恢复最近会话（原 repl.py 行为）；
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
        # 交互退出汇总（原 repl.py 行为）。
        session_tokens = sum(
            record.get("tokens", 0)
            for record in session.load()
            if record.get("kind") == "task_end"
        )
        print(f"session tokens: {session_tokens}")
        print("bye")


if __name__ == "__main__":
    main()
