"""D4：Skill 渐进加载（MCP 测试单独追加）。"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sources.harness.core.llm import FakeLLM
from sources.harness.core.loop import AgentLoop
from sources.harness.core.models import TaskState
from sources.harness.integrations.skill import SkillRegistry
from sources.harness.control.tools import build_registry
from sources.harness.core.trace import TraceWriter


class RecordingLLM(FakeLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.last_messages = []

    def complete(self, messages):
        self.last_messages = messages
        return super().complete(messages)


def _make_skills(root: Path) -> SkillRegistry:
    fix = root / "fix-tests"
    fix.mkdir(parents=True)
    (fix / "SKILL.md").write_text(
        "---\nname: fix-tests\ndescription: 修复测试流程。\n---\n"
        "# 步骤\n1. 先跑测试\n",
        encoding="utf-8",
    )
    conv = root / "conventions"
    conv.mkdir()
    (conv / "SKILL.md").write_text(
        "---\nname: conventions\ndescription: 项目约定。\n---\n"
        "# 约定\n- 用 unittest\n",
        encoding="utf-8",
    )
    return SkillRegistry([str(root)])


class TestSkillRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.registry = _make_skills(Path(self.tmp.name) / "skills")

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_and_prompt(self):
        prompt = self.registry.prompt()
        self.assertIn("fix-tests", prompt)
        self.assertIn("修复测试流程", prompt)
        self.assertNotIn("先跑测试", prompt)

    def test_load_body(self):
        self.assertIn("先跑测试", self.registry.load("fix-tests"))

    def test_unknown_skill(self):
        text = self.registry.load("nope")
        self.assertIn("未知 skill", text)
        self.assertIn("fix-tests", text)


class TestSkillLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.skills = _make_skills(Path(self.tmp.name) / "skills")
        self.trace_dir = os.path.join(self.tmp.name, "traces")

    def tearDown(self):
        self.tmp.cleanup()

    def test_prompt_has_skill_without_body(self):
        llm = RecordingLLM(["好的"])
        state = TaskState("t", "你好", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name, skills=self.skills),
            TraceWriter("t", trace_dir=self.trace_dir),
            skills=self.skills,
        ).run(state)
        system = llm.last_messages[0]["content"]
        self.assertIn("fix-tests", system)
        self.assertNotIn("先跑测试", system)

    def test_skill_tool_loads_body(self):
        llm = FakeLLM(
            [
                '```tool\n{"tool": "skill", "args": {"name": "fix-tests"}}\n```',
                "```answer\n按 skill 执行\n```",
            ]
        )
        state = TaskState("t", "按修复测试流程做", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name, skills=self.skills),
            TraceWriter("t", trace_dir=self.trace_dir),
            skills=self.skills,
        ).run(state)
        self.assertEqual(len(state.steps), 1)
        self.assertIn("先跑测试", state.steps[0].observation)


class TestMCPRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.bundle = SimpleNamespace(
            tools={
                "mcp__fs__echo": {
                    "description": "回显",
                    "schema": {},
                    "call": lambda args: "echo:" + str(args.get("text", "")),
                },
                "mcp__fs__read_file": {
                    "description": "读文件",
                    "schema": {},
                    "call": lambda args: "content",
                },
            },
            prompt=lambda: "- mcp__fs__echo: 回显",
        )
        self.registry = build_registry(self.cwd, mcp=self.bundle)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mcp_call(self):
        result = self.registry.call("mcp__fs__echo", {"text": "hi"})
        self.assertTrue(result.ok)
        self.assertIn("echo:hi", result.output)

    def test_mcp_path_guard(self):
        result = self.registry.call(
            "mcp__fs__read_file", {"path": "../outside.txt"}
        )
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)

    def test_mcp_prompt_in_system(self):
        llm = RecordingLLM(["好的"])
        state = TaskState("t", "你好", self.cwd)
        trace = TraceWriter("t", trace_dir=os.path.join(self.cwd, "traces"))
        AgentLoop(llm, self.registry, trace, mcp=self.bundle).run(state)
        self.assertIn("MCP", llm.last_messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
