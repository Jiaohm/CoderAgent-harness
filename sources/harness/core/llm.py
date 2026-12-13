"""LLM 接口：协议 + DeepSeek 实现 + 测试用 Fake。

为什么不用项目里的 Provider：Provider 只返回字符串，
这里需要统一的 token 计数，且测试要能完全离线。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol


@dataclass
class LLMReply:
    text: str
    tokens: int = 0
    # 本次请求的上下文大小；用于压缩判断，比字符估算准。
    prompt_tokens: int = 0


class LLM(Protocol):
    def complete(self, messages: List[dict]) -> LLMReply:
        ...


class DeepSeekLLM:
    """OpenAI 兼容接口；依赖在构造时懒加载，避免测试环境缺包。"""

    def __init__(
        self, model: str = "deepseek-chat", temperature: float | None = None
    ):
        import os

        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY 未配置")
        self.client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        self.model = model
        self.temperature = temperature

    def complete(self, messages: List[dict]) -> LLMReply:
        kwargs = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self.client.chat.completions.create(**kwargs)
        usage = resp.usage
        return LLMReply(
            text=resp.choices[0].message.content or "",
            tokens=usage.total_tokens if usage else 0,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
        )


class FakeLLM:
    """按预设脚本顺序返回，用于单测与 --dry-run。"""

    def __init__(self, replies: List[str], tokens_per_call: int = 100):
        self.replies = list(replies)
        self.tokens_per_call = tokens_per_call
        self.calls = 0

    def complete(self, messages: List[dict]) -> LLMReply:
        idx = min(self.calls, len(self.replies) - 1)
        self.calls += 1
        return LLMReply(text=self.replies[idx], tokens=self.tokens_per_call)
