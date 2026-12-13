"""上下文压缩（D3）。

借鉴业界分层压缩做法：
1) 无损剪枝：把过长的旧工具输出压成一行，不丢事件顺序；
2) 有损摘要：把较早的对话交给 LLM 压成事实摘要；
3) 熔断：两次处理后仍超限就终止，避免无限压缩。

不做 pi 的 session 树 / 分支：当前是线性任务，分支没有使用场景。
"""
from __future__ import annotations

CHARS_PER_TOKEN = 3
MAX_TOOL_OUTPUT = 400


class ContextOverflow(Exception):
    pass


class ContextManager:
    def __init__(
        self,
        llm,
        max_tokens: int,
        keep_recent: int = 8,
        threshold: float = 0.6,
    ):
        self.llm = llm
        self.max_tokens = max_tokens
        self.keep_recent = max(2, keep_recent)
        self.threshold = threshold

    def estimate(self, messages: list[dict]) -> int:
        total = sum(len(message.get("content", "")) for message in messages)
        return total // CHARS_PER_TOKEN

    def maybe_compress(
        self, messages: list[dict], state, force: bool = False
    ) -> tuple[list[dict], str | None]:
        """返回 (可能压缩后的 messages, 摘要文本或 None)。
        有真实 prompt_tokens 就用它；字符估算在长列表输出下会明显偏低，
        导致上下文已经接近窗口却迟迟不压缩（模型会自己输出 system_warning）。
        """
        # force=True 跳过这层判断:模型自己吐出上下文警告时，不再看阈值，直接强制压缩
        limit = int(self.max_tokens * self.threshold) # 0.6 × 窗口
        actual = state.last_prompt_tokens or self.estimate(messages)
        if not force and actual <= limit:
            return messages, None
        # 剪枝：把以 exit_code= 开头的旧工具输出压到 400 字符
        pruned = self._prune(messages)
        if self.estimate(pruned) <= limit:
            state.compactions += 1
            return pruned, None

        # 只有中间段足够多，才值得调用 LLM 摘要。
        # 原实现消息太少时直接抛 ContextOverflow，任务会无谓失败；
        # 现在跳过摘要，交给下面的强制截断兜底。
        if len(pruned) > self.keep_recent + 2:
            summarized, summary = self._summarize(pruned, state)
            if self.estimate(summarized) <= self.max_tokens:
                state.compactions += 1
                return summarized, summary

        # 兜底：按预算强制截断，保留 system 和最近的消息。
        fitted = self._force_fit(pruned)
        if self.estimate(fitted) > self.max_tokens:
            raise ContextOverflow("强制截断后仍超过 token 上限")
        state.compactions += 1
        return fitted, None

    def _force_fit(self, messages: list[dict]) -> list[dict]:
        """最后兜底：从最新往回保留，超长内容截头留尾。
        只有 system 本身就超过窗口时才无法兜底，此时才熔断。
        """
        if not messages:
            return messages
        budget = int(self.max_tokens * CHARS_PER_TOKEN * 0.8)
        system = messages[0]
        budget -= len(system.get("content", ""))
        kept: list[dict] = []
        used = 0
        for message in reversed(messages[1:]):
            content = message.get("content", "")
            remaining = budget - used
            if remaining <= 0:
                break
            if len(content) > remaining:
                content = content[:remaining] + "\n...[已强制截断]"
            kept.append({"role": message.get("role"), "content": content})
            used += len(content)
        kept.reverse()
        return [system] + kept

    @staticmethod
    def _prune(messages: list[dict]) -> list[dict]:
        pruned = []
        """
        role=user 且内容以 exit_code= 开头的消息（也就是工具或 bash 的执行结果），超过 400 字符就截到 400 字符，末尾加上“...[旧工具输出已剪枝]”。
        设计要点是保留消息的条数和顺序，只压缩最占体积的部分。剪枝后如果已经低于阈值，就直接返回，还不用花钱做摘要。
        """
        for message in messages:
            content = message.get("content", "")
            if message.get("role") == "user" and content.startswith("exit_code="):
                if len(content) > MAX_TOOL_OUTPUT:
                    content = (
                        content[:MAX_TOOL_OUTPUT] + "\n...[旧工具输出已剪枝]"
                    )
            pruned.append({"role": message.get("role"), "content": content})
        return pruned

    def _summarize(
        self, messages: list[dict], state
    ) -> tuple[list[dict], str]:
        """
        ：messages[0]（system）+ 中间段交给 LLM 压成 200 字事实摘要（变成一条 user 消息）+ 最近 8 条原样保留
        """
        # 确保有足够的历史可摘要
        if len(messages) <= self.keep_recent + 2:
            raise ContextOverflow("没有足够的历史可摘要")

        system = messages[0]
        body = messages[1 : -self.keep_recent]   # 较早的历史 → 交给 LLM 摘要
        recent = messages[-self.keep_recent :]  # 最近 8 条 → 原样保留
        prompt = (
            "把下面的执行历史压缩成不超过 200 字的事实摘要。"
            "保留任务目标、已执行的关键命令、关键结果、未完成事项。"
            "不要编造，不要评价。\n\n"
            + "\n\n".join(
                f"{message.get('role')}: {message.get('content', '')[:800]}"
                for message in body
            )
        )
        reply = self.llm.complete(
            [
                {
                    "role": "system",
                    "content": "你是上下文压缩器，只输出摘要正文。",
                },
                {"role": "user", "content": prompt},
            ]
        )
        state.tokens += reply.tokens
        summary = f"[历史摘要]\n{reply.text.strip()}"
        return [system, {"role": "user", "content": summary}] + recent, summary
