"""记忆 A/B 的判分与输出解析。"""
from __future__ import annotations

import unittest

import pytest

pytest.importorskip("eval.memory_ab")

from eval.memory_ab import parse_output, score


class TestMemoryAB(unittest.TestCase):
    def test_score_all_keywords(self):
        self.assertTrue(score("工位 A-317", ["A-317"]))
        self.assertTrue(
            score("12 月 12 日，Kestrel", ["12月12", "Kestrel"])
        )
        self.assertFalse(score("不知道", ["A-317"]))
        self.assertFalse(score("A-317", ["A-317", "B-217"]))

    def test_parse_output(self):
        text = (
            "task:   hz_1\n"
            "status: done (answer)\n"
            "steps:  0  tokens: 123\n"
            "result: 我的工位号是 A-317。\n"
            "session: s_1\n"
            "trace:  x.jsonl\n"
        )
        answer, tokens = parse_output(text)
        self.assertEqual(answer, "我的工位号是 A-317。")
        self.assertEqual(tokens, 123)

    def test_parse_new_cli_output(self):
        text = (
            "✻ Thinking…\n"
            "⏺ bash echo hi\n"
            "  ✓ 0ms · exit 0\n"
            "✓ done · 1 step · 123 tokens · 0.2s\n"
            "我的工位号是 A-317。\n"
            "task:   hz_1\n"
            "session: s_1\n"
            "trace:  x.jsonl\n"
        )
        answer, tokens = parse_output(text)
        self.assertEqual(answer, "我的工位号是 A-317。")
        self.assertEqual(tokens, 123)


if __name__ == "__main__":
    unittest.main()
