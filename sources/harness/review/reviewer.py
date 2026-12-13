"""D6 审查者：独立上下文、只读工具、最多 3 步。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from sources.harness.core.loop import AgentLoop, parse_actions
from sources.harness.core.models import TaskState
from sources.harness.control.snapshot import (
    ArtifactSnapshot,
    FileChange,
    render_changes,
)
from sources.harness.control.tools import is_side_effecting_call

REVIEW_SYSTEM_PROMPT = """你是独立审查者。你只能读取文件，不能修改任何东西。

你会收到：原任务、执行者结果、变更文件清单与内容、最近执行输出。
请判断：
1. 任务要求是否真的完成；
2. 是否改错文件、改错值、漏改；
3. 是否破坏了无关内容。

可用只读工具（需要时输出 tool 块）：
```tool
{"tool": "read", "args": {"path": "a.txt", "start": 1, "end": 200}}
```
可用工具：read / list / search。禁止 bash、write、append、delete、move。

判断后只输出一个 done 块：
```done
APPROVED: 一句话理由
```
或：
```done
REJECTED: 具体问题；指出文件与期望值
```
只审查任务目标文件；不要要求执行者删除任务范围外的文件。变更清单里可能是
其他进程的改动，忽略它，不要把它当作本任务的错误。
不要输出其他内容。"""

_VERDICT_RE = re.compile(r"(APPROVED|REJECTED)\s*[:：]\s*(.*)", re.S)


@dataclass
class ReviewDecision:
    approved: bool
    reasons: str
    tokens: int = 0
    steps: int = 0


def parse_review_verdict(text: str) -> ReviewDecision | None:
    # 只接受明确的 "APPROVED:" / "REJECTED:"。
    # 原实现见 "APPROVED" 就通过，导致 "NOT APPROVED" / "无法判断是否
    # APPROVED" 被当成通过；设计 §4.2 要求解析失败按拒绝处理，所以这里
    # 返回 None，由调用方保守地判为拒绝。
    match = _VERDICT_RE.search(text)
    if not match:
        return None
    return ReviewDecision(
        match.group(1) == "APPROVED", match.group(2).strip()
    )


class TraceProxy:
    """给 trace 记录加 actor，并保留内存副本供副作用判定。"""

    def __init__(self, writer, actor: str):
        self.writer = writer
        self.actor = actor
        self.records: list[dict] = []

    @property
    def path(self):
        return self.writer.path

    @property
    def task_id(self):
        return self.writer.task_id

    def write(self, event: str, payload=None):
        record = self.writer.write(
            event, {**(payload or {}), "actor": self.actor}
        )
        self.records.append(record)
        return record


class Reviewer:
    def __init__(self, llm, registry, trace, max_steps: int = 3):
        self.llm = llm
        self.registry = registry
        self.trace = TraceProxy(trace, "reviewer")
        self.max_steps = max_steps

    def review(
        self,
        task: str,
        result: str,
        changes: list[FileChange],
        recent_steps: list[str],
    ) -> ReviewDecision:
        recent = "\n\n".join(recent_steps) or "(无)"
        context = (
            f"[原任务]\n{task}\n\n"
            f"[执行者结果]\n{result}\n\n"
            f"[变更文件]\n{render_changes(changes)}\n\n"
            f"[最近执行]\n{recent}"
        )
        messages = [
            {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ]
        tokens = 0
        steps = 0
        for _ in range(self.max_steps):
            reply = self.llm.complete(messages)
            tokens += reply.tokens
            steps += 1
            self.trace.write(
                "review_llm_reply",
                {"text": reply.text[:1000], "tokens": reply.tokens},
            )
            kind, content = parse_actions(reply.text)[0]
            if kind in ("done", "answer"):
                # 解析 APPROVED/REJECTED → 返回结论
                decision = parse_review_verdict(content)
                if decision is None:
                    return ReviewDecision(
                        False, "审查者未给出明确结论", tokens, steps
                    )
                decision.tokens, decision.steps = tokens, steps
                return decision

            if kind == "bash":
                observation = (
                    "审查者禁止执行 bash。请用 read/list/search，"
                    "或直接给出 APPROVED / REJECTED。"
                )
            else:
                action, name, args = AgentLoop._decode_action(kind, content)
                if action is None:
                    observation = name
                else:
                    tool_result = self.registry.call(name, args)
                    observation = (
                        f"exit_code={tool_result.exit_code}\n"
                        f"{tool_result.output}"
                    )
                    self.trace.write(
                        "review_tool_call",
                        {"tool": name, "args": args, "ok": tool_result.ok},
                    )
            messages.append({"role": "assistant", "content": reply.text})
            messages.append({"role": "user", "content": observation})

        return ReviewDecision(
            False, "审查者未在步数内给出结论", tokens, steps
        )

#  判断它有没有成功执行过会改动工作区的工具调用。
def has_side_effects(records: list[dict]) -> bool:
    for record in records:
        if record.get("event") != "tool_call" or not record.get("ok"):
            continue
        if is_side_effecting_call(
            str(record.get("tool", "")), record.get("args") or {}
        ):
            return True
    return False


class DualAgentRunner:
    def __init__(self, executor, reviewer, trace, max_rounds: int = 2):
        self.executor = executor
        self.reviewer = reviewer
        self.trace = trace
        self.max_rounds = max(1, int(max_rounds))

    @staticmethod
    def _sync(origin, current):
        """把最终轮的状态回写到调用方持有的对象
        重试会新建 TaskState；CLI / eval / 测试都检查最初传入的 state，
        不回写的话它们只看到第一轮结果。
        """
        if origin is current:
            return origin
        origin.status = current.status
        origin.stop_reason = current.stop_reason
        origin.result = current.result
        origin.tokens = current.tokens
        origin.steps = current.steps
        origin.wrote = current.wrote
        origin.review_rounds = current.review_rounds
        origin.review_tokens = current.review_tokens
        origin.review_steps = current.review_steps
        origin.review_approved = current.review_approved
        origin.changed_files = current.changed_files
        return origin

    def run(self, state):
        origin = state
        snapshot = ArtifactSnapshot(state.cwd)
        baseline = snapshot.capture()   # 初始状态
        executor_trace = TraceProxy(self.trace, "executor")
        self.executor.trace = executor_trace   # 也就是在原本的TraceWriter上加一个角色“executor”
        self.executor.run(state)
        # 标记修改、删除、增加
        changes = snapshot.diff(baseline, snapshot.capture())

        # 快照是权威触发：git apply / python build.py / npm install 这类
        # 不命中写命令正则、也不置 state.wrote 的真实修改也能被捕获。
        # state.wrote / trace 只作兜底（写后又还原、或快照跳过的路径）。
        if not changes and not (
            # 从内存 trace 里找“成功的写操作证据”，比文件快照比对多一种触发审查的依据，
                # 防止“改了又还原”或快照盲区被漏审。
            state.wrote or has_side_effects(executor_trace.records)
        ):
            # 工作区没改，跳过审查
            return origin

        review_tokens = 0
        review_steps = 0
        review_rounds = 0
        current = state
        executor_registry = getattr(self.executor, "registry", None)
        checkpoint = getattr(executor_registry, "checkpoint", None)
        for round_index in range(1, self.max_rounds + 1):
            # 第一轮复用执行后刚拍的变化；重试后再重新拍一次。
            if round_index > 1:
                changes = snapshot.diff(baseline, snapshot.capture())
            current.changed_files = [change.path for change in changes]
            self.trace.write(
                "review_started",
                {
                    "actor": "orchestrator",
                    "round": round_index,
                    "changed_files": current.changed_files,
                },
            )
            recent = [
                f"{step.action}\n{step.observation[:500]}"
                for step in current.steps[-5:]
            ]
            try:
                decision = self.reviewer.review(
                    current.task, current.result, changes, recent
                )
            except Exception as exc:
                # 审查者自身失败不能把执行者的结果一起吞掉；
                # 按“拒绝”处理并记录原因，评测仍按最终文件状态判分。
                decision = ReviewDecision(False, f"审查异常：{exc}", 0, 0)
                self.trace.write(
                    "review_error",
                    {"actor": "orchestrator", "error": str(exc)},
                )
            review_tokens += decision.tokens
            review_steps += decision.steps
            review_rounds = round_index
            self.trace.write(
                "review_decision",
                {
                    "actor": "orchestrator",
                    "round": round_index,
                    "approved": decision.approved,
                    "reasons": decision.reasons,
                    "tokens": decision.tokens,
                },
            )
            if decision.approved:
                # 设计 §4.4：审查通过即 done/review_approved。
                # 原实现直接返回执行者状态；执行者 max_steps 耗尽但产物
                # 被审查者认可时，CLI 仍会显示 failed，与最终结论矛盾。
                current.status = "done"
                current.stop_reason = "review_approved"
                current.review_rounds = review_rounds
                current.review_tokens = review_tokens
                current.review_steps = review_steps
                current.review_approved = True
                self.trace.write(
                    "review_final",
                    {
                        "actor": "orchestrator",
                        "status": "approved",
                        "round": round_index,
                    },
                )
                return self._sync(origin, current)
            # 中间轮只回滚 delete/move，保留 write/append 的正确改动；
            # 最终轮才全量回滚。这样重试提示“只修复”才成立。
            final_round = round_index >= self.max_rounds
            if checkpoint and checkpoint.exists():
                try:
                    restored = checkpoint.rollback(
                        only_destructive=not final_round
                    )
                    self.trace.write(
                        "checkpoint_rollback",
                        {
                            "round": round_index,
                            "mode": (
                                "full" if final_round else "destructive"
                            ),
                            "restored": restored[:50],
                        },
                    )
                except Exception as exc:
                    self.trace.write(
                        "checkpoint_error",
                        {"round": round_index, "error": str(exc)},
                    )
                    current.status = "failed"
                    current.stop_reason = "checkpoint_error"
                    current.result = f"回滚失败：{exc}"
                    return self._sync(origin, current)
            if final_round:
                break
            self.trace.write(
                "review_retry",
                {
                    "actor": "orchestrator",
                    "round": round_index,
                    "feedback": decision.reasons,
                },
            )
            # 重试
            next_state = TaskState(
                task_id=f"{current.task_id}_r{round_index + 1}",
                task=current.task,
                cwd=current.cwd,
                prior_context=(
                    f"上一轮结果：{current.result}\n"
                    f"审查意见：{decision.reasons}\n"
                    "已恢复被删除/移动的文件；其他已完成改动保留。\n"
                    "请只修复审查指出的问题，不要重做已完成部分。"
                ),
            )
            next_state.tokens = current.tokens
            next_state.steps = list(current.steps)
            next_state.wrote = current.wrote
            # 执行者在新 state 上运行，current = next_state，循环继续
            self.executor.run(next_state)
            current = next_state
        # 循环结束，审查未通过
        current.status = "failed"
        current.stop_reason = "review_rejected"
        current.result = (
            f"{current.result}\n\n[审查未通过] {decision.reasons}"
        )
        current.review_rounds = review_rounds
        current.review_tokens = review_tokens
        current.review_steps = review_steps
        current.review_approved = False
        self.trace.write(
            "review_final",
            {
                "actor": "orchestrator",
                "status": "rejected",
                "round": review_rounds,
                "reasons": decision.reasons,
            },
        )
        return self._sync(origin, current)
