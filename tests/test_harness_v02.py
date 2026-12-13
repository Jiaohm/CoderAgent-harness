"""D3：上下文压缩与会话持久化。"""
from __future__ import annotations

import os
import tempfile
import unittest

from sources.harness.core.context import ContextManager, ContextOverflow
from sources.harness.core.llm import FakeLLM
from sources.harness.core.loop import AgentLoop
from sources.harness.core.models import TaskState
from sources.harness.session.store import SessionStore
from sources.harness.control.tools import build_registry
from sources.harness.core.trace import TraceWriter


class RecordingLLM(FakeLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.last_messages = []

    def complete(self, messages):
        self.last_messages = messages
        return super().complete(messages)


class TestSessionStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_and_messages(self):
        session = SessionStore("s1", base_dir=self.base)
        session.append("user", "任务 A", task_id="t1")
        session.append("assistant", "回复", task_id="t1")
        session.append("system", "", kind="task_end", status="done")
        messages = session.messages()
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "任务 A")

    def test_latest_session(self):
        first = SessionStore("s1", base_dir=self.base)
        first.append("user", "任务 A")
        first.touch_latest()
        second = SessionStore("s2", base_dir=self.base)
        second.append("user", "任务 B")
        second.touch_latest()
        self.assertEqual(SessionStore.latest_id(self.base), "s2")
        reopened = SessionStore.open_latest(self.base)
        self.assertEqual(reopened.session_id, "s2")

    def test_open_latest_falls_back_to_valid_file(self):
        valid = SessionStore("s_valid", base_dir=self.base)
        valid.append("user", "任务 A")
        with open(
            os.path.join(self.base, "latest"), "w", encoding="utf-8"
        ) as file:
            file.write("missing")
        reopened = SessionStore.open_latest(self.base)
        self.assertEqual(reopened.session_id, "s_valid")

    def test_open_latest_without_any_file_returns_none(self):
        with open(
            os.path.join(self.base, "latest"), "w", encoding="utf-8"
        ) as file:
            file.write("missing")
        self.assertIsNone(SessionStore.open_latest(self.base))

    def test_cwd_roundtrip(self):
        session = SessionStore("s1", base_dir=self.base)
        session.append("system", "", kind="session_start", cwd="D:/work")
        self.assertEqual(session.cwd(), "D:/work")


class TestContextManager(unittest.TestCase):
    def test_no_compress_below_threshold(self):
        manager = ContextManager(FakeLLM(["摘要"]), max_tokens=1000)
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hi"},
        ]
        state = TaskState("t", "x", ".")
        out, summary = manager.maybe_compress(messages, state)
        self.assertEqual(out, messages)
        self.assertIsNone(summary)

    def test_prune_old_tool_output(self):
        manager = ContextManager(FakeLLM(["摘要"]), max_tokens=300)
        long_output = "exit_code=0\n" + ("x" * 2000)
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "任务"},
            {"role": "assistant", "content": "```bash\nls\n```"},
            {"role": "user", "content": long_output},
            {"role": "assistant", "content": "```bash\npwd\n```"},
            {"role": "user", "content": "exit_code=0\n/work"},
        ]
        state = TaskState("t", "任务", ".")
        out, summary = manager.maybe_compress(messages, state)
        self.assertIn("旧工具输出已剪枝", out[3]["content"])
        self.assertIsNone(summary)

    def test_summarize_when_still_too_large(self):
        manager = ContextManager(
            FakeLLM(["压缩后的摘要"]), max_tokens=200, keep_recent=2
        )
        messages = [{"role": "system", "content": "s" * 100}]
        for i in range(10):
            messages.append(
                {"role": "user", "content": f"消息{i}" + "x" * 100}
            )
            messages.append(
                {"role": "assistant", "content": f"回复{i}" + "y" * 100}
            )
        state = TaskState("t", "任务", ".")
        out, summary = manager.maybe_compress(messages, state)
        self.assertIsNotNone(summary)
        self.assertTrue(any("历史摘要" in m["content"] for m in out))

    def test_compress_uses_real_prompt_tokens(self):
        # 字符估算会低估长列表输出；有真实 prompt_tokens 时应优先用它。
        manager = ContextManager(FakeLLM(["摘要"]), max_tokens=1000)
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hi"},
        ]
        state = TaskState("t", "任务", ".")
        state.last_prompt_tokens = 900
        manager.maybe_compress(messages, state)
        self.assertGreaterEqual(state.compactions, 1)

    def test_force_fit_when_too_few_messages(self):
        # 消息很少但单条很大：不能因为没法摘要就失败，要强制截断。
        manager = ContextManager(
            FakeLLM(["短"]), max_tokens=200, keep_recent=20
        )
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "x" * 5000},
        ]
        state = TaskState("t", "任务", ".")
        out, summary = manager.maybe_compress(messages, state)
        self.assertIsNone(summary)
        self.assertIn("已强制截断", out[-1]["content"])
        self.assertLessEqual(manager.estimate(out), manager.max_tokens)

    def test_overflow_when_system_alone_exceeds(self):
        # 只有 system 本身放不下才熔断。
        manager = ContextManager(FakeLLM(["短"]), max_tokens=10)
        messages = [
            {"role": "system", "content": "s" * 1000},
            {"role": "user", "content": "x"},
        ]
        state = TaskState("t", "任务", ".")
        with self.assertRaises(ContextOverflow):
            manager.maybe_compress(messages, state)


class TestSessionLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "sessions")
        self.trace_dir = os.path.join(self.tmp.name, "traces")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, session, task, replies, task_id="t", **kwargs):
        trace = TraceWriter(task_id, trace_dir=self.trace_dir)
        state = TaskState(task_id, task, self.tmp.name)
        AgentLoop(
            FakeLLM(replies),
            build_registry(self.tmp.name),
            trace,
            session=session,
            **kwargs,
        ).run(state)
        return state

    def test_session_records_task(self):
        session = SessionStore("s1", base_dir=self.base)
        self._run(session, "你好", ["你好，我是助手。"])
        records = session.load()
        self.assertEqual(records[0].get("kind"), "session_start")
        self.assertIn("task_end", [r.get("kind") for r in records])
        messages = session.messages()
        self.assertEqual(messages[0]["content"], "你好")

    def test_recent_messages_limits_tasks(self):
        session = SessionStore("s1", base_dir=self.base)
        for task_id, text in (
            ("t1", "第一轮"),
            ("t2", "第二轮"),
            ("t3", "第三轮"),
        ):
            session.append("user", text, task_id=task_id)
            session.append("assistant", "回复" + text, task_id=task_id)
        messages = session.recent_messages(max_tasks=2)
        texts = [m["content"] for m in messages]
        self.assertNotIn("第一轮", texts)
        self.assertIn("第二轮", texts)
        self.assertIn("第三轮", texts)

    def test_only_recent_tasks_injected(self):
        session = SessionStore("s1", base_dir=self.base)
        self._run(session, "第一轮任务", ["第一轮回答"], task_id="t1")
        self._run(session, "第二轮任务", ["第二轮回答"], task_id="t2")
        self._run(session, "第三轮任务", ["第三轮回答"], task_id="t3")
        llm = RecordingLLM(["第四轮回答"])
        trace = TraceWriter("t4", trace_dir=self.trace_dir)
        state = TaskState("t4", "第四轮任务", self.tmp.name)
        AgentLoop(
            llm, build_registry(self.tmp.name), trace, session=session
        ).run(state)
        contents = [m["content"] for m in llm.last_messages]
        # 带最近 2 轮（第二、第三轮），更早的不注入。
        self.assertFalse(any("第一轮任务" in c for c in contents))
        self.assertTrue(any("第二轮任务" in c for c in contents))
        self.assertTrue(any("第三轮任务" in c for c in contents))

    def test_session_summary_generated(self):
        session = SessionStore("s1", base_dir=self.base)
        for index in range(12):
            session.append("user", f"消息{index}", task_id=f"t{index % 3}")
        llm = FakeLLM(["好的", "摘要内容"])
        trace = TraceWriter("t9", trace_dir=self.trace_dir)
        state = TaskState("t9", "你好", self.tmp.name)
        AgentLoop(
            llm, build_registry(self.tmp.name), trace, session=session
        ).run(state)
        summaries = [
            record
            for record in session.load()
            if record.get("kind") == "summary"
        ]
        self.assertTrue(summaries)
        self.assertIn("摘要内容", summaries[-1]["content"])

    def test_summary_injected(self):
        session = SessionStore("s1", base_dir=self.base)
        session.append(
            "user",
            "[会话摘要]\n项目测试命令是 pytest",
            kind="summary",
            task_id="t0",
        )
        llm = RecordingLLM(["好的"])
        trace = TraceWriter("t1", trace_dir=self.trace_dir)
        state = TaskState("t1", "你好", self.tmp.name)
        AgentLoop(
            llm, build_registry(self.tmp.name), trace, session=session
        ).run(state)
        contents = [m["content"] for m in llm.last_messages]
        self.assertTrue(any("会话摘要" in content for content in contents))

    def test_capability_question_skips_history(self):
        # 能力询问不应被历史里的旧任务带偏。
        session = SessionStore("s1", base_dir=self.base)
        self._run(session, "测试命令是 pytest tests/", ["收到"])
        llm = RecordingLLM(["可以，但 Gate 会拦截工作区外访问。"])
        trace = TraceWriter("t2", trace_dir=self.trace_dir)
        state = TaskState(
            "t2", "你可以查找工作区外的文件吗", self.tmp.name
        )
        AgentLoop(
            llm, build_registry(self.tmp.name), trace, session=session
        ).run(state)
        contents = [m["content"] for m in llm.last_messages]
        # 只有 system + 当前任务；system prompt 自带的 pytest 示例不算历史。
        self.assertEqual(len(contents), 2)
        self.assertFalse(any("测试命令是" in c for c in contents))
        self.assertTrue(any("工作区外" in c for c in contents))

    def test_resume_uses_history(self):
        session = SessionStore("s1", base_dir=self.base)
        self._run(session, "第一轮任务", ["第一轮回答"])
        llm = RecordingLLM(["第二轮回答"])
        trace = TraceWriter("t2", trace_dir=self.trace_dir)
        state = TaskState("t2", "第二轮任务", self.tmp.name)
        AgentLoop(
            llm, build_registry(self.tmp.name), trace, session=session
        ).run(state)
        contents = [m["content"] for m in llm.last_messages]
        self.assertTrue(any("第一轮任务" in c for c in contents))
        self.assertTrue(any("第二轮任务" in c for c in contents))


if __name__ == "__main__":
    unittest.main()
