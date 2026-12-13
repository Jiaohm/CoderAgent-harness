"""D5 记忆：SQLite/Postgres 双适配器与写入治理。"""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from sources.harness.core.llm import FakeLLM
from sources.harness.core.loop import AgentLoop
from sources.harness.memory.service import (
    MemoryService,
    PostgresMemoryRepository,
    SQLiteMemoryRepository,
)
from sources.harness.core.models import TaskState
from sources.harness.control.tools import build_registry
from sources.harness.core.trace import TraceWriter


class FakeEmbedder:
    """所有文本返回同一向量：用于验证余弦兜底逻辑。"""

    def encode_one(self, text, is_query=False):
        return np.ones(8, dtype=np.float32)


class ColdEmbedder:
    """模拟首次使用时的 BGE：未加载时不能阻塞检索。"""

    def __init__(self):
        self.encoded = 0
        self.warmup_called = False
        self._loaded = False
        self.warmup_event = __import__("threading").Event()

    @property
    def is_loaded(self):
        return self._loaded

    def warmup(self):
        self.warmup_called = True
        self.warmup_event.set()

    def encode_one(self, text, is_query=False):
        self.encoded += 1
        return np.ones(8, dtype=np.float32)


class TestColdEmbedderPath(unittest.TestCase):
    def test_retrieve_uses_keyword_when_embedder_cold(self):
        from sources.harness.memory.service import MemoryItem

        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteMemoryRepository(os.path.join(tmp, "memory.db"))
            repo.upsert(
                MemoryItem(
                    tenant_id="t1",
                    kind="project_fact",
                    key="code",
                    value="项目代号 Falcon",
                )
            )
            embedder = ColdEmbedder()
            service = MemoryService(repo, tenant_id="t1", embedder=embedder)
            items = service.retrieve("Falcon", top_k=3)
            repo.close()
            self.assertTrue(items)
            self.assertEqual(embedder.encoded, 0)
            self.assertTrue(embedder.warmup_event.wait(1))


class TestSQLiteMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = SQLiteMemoryRepository(
            os.path.join(self.tmp.name, "memory.db")
        )
        self.service = MemoryService(self.repo, tenant_id="t1")

    def tearDown(self):
        self.repo.close()
        self.tmp.cleanup()

    def test_write_and_list(self):
        self.assertTrue(
            self.service.write("project_fact", "test_cmd", "pytest tests/")
        )
        items = self.service.list()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["value"], "pytest tests/")

    def test_upsert_keeps_one_and_history(self):
        self.service.write("project_fact", "test_cmd", "pytest tests/")
        self.service.write("project_fact", "test_cmd", "unittest discover")
        items = self.service.list()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["value"], "unittest discover")
        history = self.repo.conn.execute(
            "SELECT old_value FROM memory_history"
        ).fetchall()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0][0], "pytest tests/")

    def test_tenant_isolation(self):
        self.service.write("user_pref", "lang", "回答用中文")
        other = MemoryService(self.repo, tenant_id="t2")
        self.assertEqual(other.list(), [])
        self.assertEqual(other.retrieve("语言"), [])

    def test_expired_items_not_returned(self):
        self.service.write("failure_note", "old", "旧失败", ttl_days=0)
        self.assertEqual(self.service.list(), [])
        self.assertEqual(self.service.retrieve("旧失败"), [])

    def test_retrieve_keyword(self):
        self.service.write("project_fact", "test_cmd", "测试命令是 pytest tests/")
        self.service.write("user_pref", "lang", "回答用中文")
        hits = self.service.retrieve("测试命令", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["key"], "test_cmd")

    def test_rejects_secret_and_long_values(self):
        self.assertFalse(
            self.service.write("user_pref", "key", "api_key: sk-123")
        )
        self.assertFalse(
            self.service.write("project_fact", "long", "x" * 300)
        )
        self.assertEqual(self.service.list(), [])

    def test_rejects_unknown_kind(self):
        self.assertFalse(self.service.write("random", "k", "v"))

    def test_six_kinds(self):
        for kind in (
            "identity",
            "preference",
            "constraint",
            "project_fact",
            "goal",
            "event",
        ):
            self.assertTrue(
                self.service.write(kind, f"k_{kind}", f"value_{kind}")
            )
        self.assertEqual(len(self.service.list()), 6)

    def test_add_does_not_overwrite(self):
        self.service.write("identity", "edu", "研一", operation="ADD")
        self.service.write("identity", "edu", "研二", operation="ADD")
        items = {item["key"]: item for item in self.service.list()}
        self.assertEqual(items["edu"]["value"], "研一")

    def test_update_overwrites(self):
        self.service.write("identity", "edu", "研一", operation="UPDATE")
        self.service.write("identity", "edu", "研二", operation="UPDATE")
        items = {item["key"]: item for item in self.service.list()}
        self.assertEqual(items["edu"]["value"], "研二")

    def test_delete_operation(self):
        self.service.write("goal", "intern", "12 月投递")
        self.assertTrue(
            self.service.write("goal", "intern", "", operation="DELETE")
        )
        self.assertEqual(self.service.list(), [])

    def test_noop_does_not_write(self):
        self.assertFalse(
            self.service.write(
                "identity", "edu", "研二", operation="NOOP"
            )
        )
        self.assertEqual(self.service.list(), [])

    def test_rejects_phone_and_id(self):
        self.assertFalse(
            self.service.write("identity", "phone", "13800138000")
        )
        self.assertFalse(
            self.service.write(
                "identity", "id", "110101199001011234"
            )
        )

    def test_alias_key_merge(self):
        self.service.write("identity", "年级专业", "研二计算机专业学生")
        self.service.write("identity", "education", "研二计算机专业学生")
        items = [
            item
            for item in self.service.list()
            if item["kind"] == "identity"
        ]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["key"], "education")

    def test_similar_value_merges(self):
        self.service.write("identity", "edu_a", "研二计算机专业学生")
        self.service.write("identity", "edu_b", "研二计算机专业的学生")
        items = [
            item
            for item in self.service.list()
            if item["kind"] == "identity"
        ]
        self.assertEqual(len(items), 1)

    def test_similar_value_uses_embedding_fallback(self):
        # Jaccard 0.7895 差一点，用 BGE 余弦兜底应合并。
        service = MemoryService(
            self.repo, tenant_id="t_fallback", embedder=FakeEmbedder()
        )
        service.write(
            "goal", "goal_a", "计划一周后投递大厂 Agent 开发岗实习"
        )
        service.write(
            "goal", "goal_b", "计划一周后投递 agent 开发岗实习"
        )
        items = [
            item
            for item in service.list()
            if item["kind"] == "goal"
        ]
        self.assertEqual(len(items), 1)

    def test_rejects_self_noise(self):
        self.assertFalse(
            self.service.write(
                "event", "noise", "助手无法定位记忆存储位置"
            )
        )
        self.assertEqual(self.service.list(), [])

    def test_delete_and_clear(self):
        self.service.write("project_fact", "a", "alpha")
        self.service.write("project_fact", "b", "beta")
        self.assertTrue(self.service.delete("a"))
        self.assertEqual(len(self.service.list()), 1)
        self.assertEqual(self.service.clear(), 1)
        self.assertEqual(self.service.list(), [])


class TestPostgresMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.repo = PostgresMemoryRepository()
        except Exception as exc:  # 没有 Postgres 时跳过
            raise unittest.SkipTest(f"postgres unavailable: {exc}")

    @classmethod
    def tearDownClass(cls):
        cls.repo.clear("pg_test")
        cls.repo.close()

    def setUp(self):
        self.service = MemoryService(self.repo, tenant_id="pg_test")
        self.service.clear()

    def test_write_search_update(self):
        self.assertTrue(
            self.service.write(
                "project_fact", "test_cmd", "测试命令是 pytest tests/"
            )
        )
        hits = self.service.retrieve("测试命令", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["key"], "test_cmd")
        self.service.write("project_fact", "test_cmd", "unittest discover")
        items = self.service.list()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["value"], "unittest discover")

    def test_tenant_isolation(self):
        self.service.write("user_pref", "lang", "回答用中文")
        other = MemoryService(self.repo, tenant_id="pg_other")
        self.assertEqual(other.list(), [])
        self.assertEqual(other.retrieve("语言"), [])


class RecordingLLM(FakeLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.last_messages = []
        self.calls_messages = []

    def complete(self, messages):
        self.last_messages = messages
        self.calls_messages.append(list(messages))
        return super().complete(messages)


class TestMemoryLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = SQLiteMemoryRepository(
            os.path.join(self.tmp.name, "memory.db")
        )
        self.service = MemoryService(self.repo, tenant_id="loop")
        self.service.write(
            "project_fact", "test_cmd", "测试命令是 pytest tests/"
        )
        self.trace_dir = os.path.join(self.tmp.name, "traces")

    def tearDown(self):
        self.repo.close()
        self.tmp.cleanup()

    def test_memory_injected_into_prompt(self):
        llm = RecordingLLM(["好的"])
        state = TaskState("t", "测试命令是什么？", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        system = llm.calls_messages[0][0]["content"]
        self.assertIn("已知记忆", system)
        self.assertIn("pytest tests/", system)

    def test_model_extracts_memories(self):
        llm = FakeLLM(
            [
                "好的",
                '{"memories": [{"kind": "project_fact", "key": "cmd", '
                '"value": "测试命令是 pytest"}]}',
            ]
        )
        state = TaskState("t", "你好", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t3", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        values = [item["value"] for item in self.service.list()]
        self.assertIn("测试命令是 pytest", values)

    def test_extraction_respects_operation_and_confidence(self):
        llm = FakeLLM(
            [
                "好的",
                '{"memories": ['
                '{"kind":"identity","key":"edu","value":"研二计算机",'
                '"operation":"ADD","confidence":0.9},'
                '{"kind":"identity","key":"city","value":"西安",'
                '"operation":"ADD","confidence":0.3}'
                "]}",
            ]
        )
        state = TaskState("t", "你好", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t6", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        items = {item["key"]: item for item in self.service.list()}
        self.assertEqual(items["edu"]["value"], "研二计算机")
        self.assertNotIn("city", items)

    def test_extraction_receives_existing_memories(self):
        self.service.write(
            "goal", "goal_a", "计划一周后投递大厂 Agent 开发岗实习"
        )
        llm = RecordingLLM(
            [
                "好的",
                '{"memories": [{"kind": "goal", "key": "goal_a", '
                '"value": "计划一周后投递大厂 Agent 开发岗实习", '
                '"operation": "UPDATE", "confidence": 0.9}]}',
            ]
        )
        state = TaskState(
            "t", "我计划一周后投递大厂 Agent 开发岗实习", self.tmp.name
        )
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t8", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        prompt = llm.calls_messages[1][1]["content"]
        self.assertIn("已有记忆", prompt)
        self.assertIn("计划一周后投递", prompt)

    def test_extraction_rejects_non_six_kinds(self):
        llm = FakeLLM(
            [
                "好的",
                '{"memories": [{"kind":"task_outcome","key":"x",'
                '"value":"完成了任务","operation":"ADD","confidence":0.9}]}',
            ]
        )
        state = TaskState("t", "你好", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t7", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        keys = [item["key"] for item in self.service.list()]
        self.assertNotIn("x", keys)

    def test_extraction_ignores_invalid_json(self):
        before = len(self.service.list())
        llm = FakeLLM(["好的", "这不是 JSON"])
        state = TaskState("t", "你好", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t4", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        self.assertEqual(len(self.service.list()), before)

    def test_extraction_filters_secrets(self):
        llm = FakeLLM(
            [
                "好的",
                '{"memories": [{"kind": "user_pref", "key": "k", '
                '"value": "api_key: sk-123"}]}',
            ]
        )
        state = TaskState("t", "你好", self.tmp.name)
        AgentLoop(
            llm,
            build_registry(self.tmp.name),
            TraceWriter("t5", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        values = [item["value"] for item in self.service.list()]
        self.assertNotIn("api_key: sk-123", values)

    def test_explicit_memory_persisted(self):
        state = TaskState("t", "记住：回答用中文", self.tmp.name)
        AgentLoop(
            FakeLLM(["好的"]),
            build_registry(self.tmp.name),
            TraceWriter("t2", trace_dir=self.trace_dir),
            memory=self.service,
        ).run(state)
        values = [item["value"] for item in self.service.list()]
        self.assertIn("回答用中文", values)


if __name__ == "__main__":
    unittest.main()
