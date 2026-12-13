"""破坏性操作备份 + 回滚。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from sources.harness.control import rollback as rollback_module
from sources.harness.control.checkpoint import CheckpointError, CheckpointStore
from sources.harness.core.llm import FakeLLM
from sources.harness.core.loop import AgentLoop
from sources.harness.core.models import TaskState
from sources.harness.review.reviewer import DualAgentRunner, Reviewer
from sources.harness.control.scope import TaskScope
from sources.harness.control.tools import build_registry
from sources.harness.core.trace import TraceWriter


class RecordingLLM(FakeLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.history = []

    def complete(self, messages):
        self.history.append([dict(message) for message in messages])
        return super().complete(messages)


class TestCheckpointStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.store = CheckpointStore(self.cwd, "t1")

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        path = os.path.join(self.cwd, name)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    def _read(self, name):
        with open(os.path.join(self.cwd, name), encoding="utf-8") as file:
            return file.read()

    def test_delete_restore(self):
        self._write("a.txt", "old")
        self.store.prepare("delete", {"path": "a.txt"})
        os.remove(os.path.join(self.cwd, "a.txt"))
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "old")

    def test_write_overwrite_restore(self):
        self._write("a.txt", "old")
        self.store.prepare("write", {"path": "a.txt", "content": "new"})
        self._write("a.txt", "new")
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "old")

    def test_write_new_removed(self):
        self.store.prepare("write", {"path": "new.txt", "content": "x"})
        self._write("new.txt", "x")
        self.store.rollback()
        self.assertFalse(os.path.exists(os.path.join(self.cwd, "new.txt")))

    def test_move_restore(self):
        self._write("a.txt", "a")
        self.store.prepare(
            "move", {"source": "a.txt", "destination": "b.txt"}
        )
        shutil.move(
            os.path.join(self.cwd, "a.txt"),
            os.path.join(self.cwd, "b.txt"),
        )
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "a")
        self.assertFalse(os.path.exists(os.path.join(self.cwd, "b.txt")))

    def test_dedupe_restores_original(self):
        self._write("a.txt", "original")
        self.store.prepare("write", {"path": "a.txt", "content": "one"})
        self._write("a.txt", "one")
        self.store.prepare("write", {"path": "a.txt", "content": "two"})
        self._write("a.txt", "two")
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "original")

    def test_outside_path_rejected(self):
        with self.assertRaises(CheckpointError):
            self.store.prepare("delete", {"path": "../outside.txt"})

    def test_append_restore(self):
        self._write("a.txt", "old")
        self.store.prepare("append", {"path": "a.txt"})
        self._write("a.txt", "oldnew")
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "old")

    def test_move_over_existing_restore(self):
        self._write("a.txt", "a")
        self._write("b.txt", "b")
        self.store.prepare(
            "move", {"source": "a.txt", "destination": "b.txt"}
        )
        os.replace(
            os.path.join(self.cwd, "a.txt"),
            os.path.join(self.cwd, "b.txt"),
        )
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "a")
        self.assertEqual(self._read("b.txt"), "b")

    def test_rollback_rejects_manifest_escape(self):
        victim = os.path.join(
            os.path.dirname(self.cwd), f"victim_{os.getpid()}.txt"
        )
        with open(victim, "w", encoding="utf-8") as file:
            file.write("safe")
        try:
            os.makedirs(self.store.base, exist_ok=True)
            with open(self.store.manifest_path, "w", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        {
                            "seq": 1,
                            "op": "x",
                            "path": f"../{os.path.basename(victim)}",
                            "backup": None,
                            "kind": "created",
                        }
                    )
                    + "\n"
                )
            with self.assertRaises(CheckpointError):
                self.store.rollback()
            self.assertTrue(os.path.exists(victim))
        finally:
            if os.path.exists(victim):
                os.remove(victim)

    def test_rollback_copy_failure_keeps_current(self):
        self._write("a.txt", "old")
        self.store.prepare("delete", {"path": "a.txt"})
        os.remove(os.path.join(self.cwd, "a.txt"))
        self._write("a.txt", "current")
        with open(self.store.manifest_path, encoding="utf-8") as file:
            records = [json.loads(line) for line in file if line.strip()]
        os.remove(os.path.join(self.store.base, records[0]["backup"]))
        with self.assertRaises(CheckpointError):
            self.store.rollback()
        self.assertEqual(self._read("a.txt"), "current")

    def test_destructive_only_restores_write_then_delete(self):
        self._write("a.txt", "old")
        self.store.prepare("write", {"path": "a.txt", "content": "new"})
        self._write("a.txt", "new")
        self.store.prepare("delete", {"path": "a.txt"})
        os.remove(os.path.join(self.cwd, "a.txt"))
        self.store.rollback(only_destructive=True)
        self.assertEqual(self._read("a.txt"), "old")

    def test_destructive_only_keeps_writes(self):
        self._write("a.txt", "old")
        self.store.prepare("write", {"path": "a.txt", "content": "new"})
        self._write("a.txt", "new")
        self.store.rollback(only_destructive=True)
        self.assertEqual(self._read("a.txt"), "new")
        self.store.rollback()
        self.assertEqual(self._read("a.txt"), "old")


class TestRegistryCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.store = CheckpointStore(self.cwd, "t2")
        for name, text in (("target.txt", "old"), ("keep.txt", "keep")):
            with open(os.path.join(self.cwd, name), "w", encoding="utf-8") as file:
                file.write(text)
        self.scope = TaskScope(self.cwd, "删除 target.txt")
        self.registry = build_registry(
            self.cwd, scope=self.scope, checkpoint=self.store
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_delete_backed_up_and_restored(self):
        self.assertTrue(
            self.registry.call("delete", {"path": "target.txt"}).ok
        )
        self.assertFalse(os.path.exists(os.path.join(self.cwd, "target.txt")))
        self.store.rollback()
        with open(os.path.join(self.cwd, "target.txt"), encoding="utf-8") as file:
            self.assertEqual(file.read(), "old")

    def test_scope_block_does_not_backup(self):
        result = self.registry.call("delete", {"path": "keep.txt"})
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)
        self.assertFalse(self.store.exists())

    def test_write_overwrite_backed_up_and_restored(self):
        result = self.registry.call(
            "write", {"path": "target.txt", "content": "new"}
        )
        self.assertTrue(result.ok)
        self.store.rollback()
        with open(os.path.join(self.cwd, "target.txt"), encoding="utf-8") as file:
            self.assertEqual(file.read(), "old")

    def test_backup_failure_blocks_tool(self):
        with open(
            os.path.join(self.cwd, ".agent-data"), "w", encoding="utf-8"
        ) as file:
            file.write("not a dir")
        result = self.registry.call(
            "write", {"path": "target.txt", "content": "new"}
        )
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)
        self.assertIn("[checkpoint]", result.output)
        with open(os.path.join(self.cwd, "target.txt"), encoding="utf-8") as file:
            self.assertEqual(file.read(), "old")


class TestRunnerRollback(unittest.TestCase):
    def test_rejection_restores_file(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as trace_dir:
            with open(
                os.path.join(cwd, "target.txt"), "w", encoding="utf-8"
            ) as file:
                file.write("old")
            store = CheckpointStore(cwd, "t3")
            registry = build_registry(
                cwd,
                scope=TaskScope(cwd, "删除 target.txt"),
                checkpoint=store,
            )
            executor = AgentLoop(
                FakeLLM(
                    [
                        '```tool\n{"tool": "delete", "args": {"path": "target.txt"}}\n```',
                        "```done\n已删除\n```",
                    ]
                ),
                registry,
                TraceWriter("t3", trace_dir=trace_dir),
                max_steps=3,
            )
            reviewer = Reviewer(
                FakeLLM(["```done\nREJECTED: 不应该删除\n```"]),
                build_registry(cwd, read_only=True),
                TraceWriter("t3r", trace_dir=trace_dir),
            )
            runner_trace = TraceWriter("t3x", trace_dir=trace_dir)
            runner = DualAgentRunner(
                executor, reviewer, runner_trace, max_rounds=1
            )
            state = TaskState("t3", "删除 target.txt", cwd)
            runner.run(state)
            self.assertEqual(state.status, "failed")
            self.assertEqual(state.stop_reason, "review_rejected")
            with open(
                os.path.join(cwd, "target.txt"), encoding="utf-8"
            ) as file:
                self.assertEqual(file.read(), "old")
            records = [
                json.loads(line)
                for line in open(runner_trace.path, encoding="utf-8")
            ]
            self.assertIn(
                "checkpoint_rollback",
                {record["event"] for record in records},
            )

    def test_rejection_rolls_back_before_retry(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as trace_dir:
            with open(
                os.path.join(cwd, "target.txt"), "w", encoding="utf-8"
            ) as file:
                file.write("old")
            store = CheckpointStore(cwd, "t3b")
            registry = build_registry(
                cwd,
                scope=TaskScope(cwd, "修改 target.txt 为 hello"),
                checkpoint=store,
            )
            executor = AgentLoop(
                FakeLLM(
                    [
                        '```tool\n{"tool": "delete", "args": {"path": "target.txt"}}\n```',
                        "```done\n已删除\n```",
                        '```tool\n{"tool": "read", "args": {"path": "target.txt"}}\n```',
                        '```tool\n{"tool": "write", "args": {"path": "target.txt", "content": "hello"}}\n```',
                        "```done\n已修改\n```",
                    ]
                ),
                registry,
                TraceWriter("t3b", trace_dir=trace_dir),
                max_steps=5,
            )
            reviewer = Reviewer(
                FakeLLM(
                    [
                        "```done\nREJECTED: 不要删除，应改为 hello\n```",
                        "```done\nAPPROVED: 现在是 hello\n```",
                    ]
                ),
                build_registry(cwd, read_only=True),
                TraceWriter("t3br", trace_dir=trace_dir),
            )
            runner = DualAgentRunner(
                executor,
                reviewer,
                TraceWriter("t3bx", trace_dir=trace_dir),
                max_rounds=2,
            )
            state = TaskState("t3b", "修改 target.txt 为 hello", cwd)
            runner.run(state)
            self.assertTrue(state.review_approved)
            read_steps = [
                step
                for step in state.steps
                if step.action.startswith("read")
            ]
            self.assertTrue(read_steps)
            self.assertIn("old", read_steps[-1].observation)
            with open(
                os.path.join(cwd, "target.txt"), encoding="utf-8"
            ) as file:
                self.assertEqual(file.read(), "hello")

    def test_checkpoint_error_fails_task(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as trace_dir:
            with open(
                os.path.join(cwd, "target.txt"), "w", encoding="utf-8"
            ) as file:
                file.write("old")
            store = CheckpointStore(cwd, "t3c")
            registry = build_registry(
                cwd,
                scope=TaskScope(cwd, "删除 target.txt"),
                checkpoint=store,
            )
            executor = AgentLoop(
                FakeLLM(
                    [
                        '```tool\n{"tool": "delete", "args": {"path": "target.txt"}}\n```',
                        "```done\n已删除\n```",
                    ]
                ),
                registry,
                TraceWriter("t3c", trace_dir=trace_dir),
                max_steps=3,
            )
            reviewer = Reviewer(
                FakeLLM(["```done\nREJECTED: 不应该删除\n```"]),
                build_registry(cwd, read_only=True),
                TraceWriter("t3cr", trace_dir=trace_dir),
            )
            runner = DualAgentRunner(
                executor,
                reviewer,
                TraceWriter("t3cx", trace_dir=trace_dir),
                max_rounds=1,
            )
            state = TaskState("t3c", "删除 target.txt", cwd)
            with patch.object(
                store, "rollback", side_effect=CheckpointError("boom")
            ):
                runner.run(state)
            self.assertEqual(state.status, "failed")
            self.assertEqual(state.stop_reason, "checkpoint_error")

    def test_approved_keeps_changes(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as trace_dir:
            with open(
                os.path.join(cwd, "target.txt"), "w", encoding="utf-8"
            ) as file:
                file.write("old")
            store = CheckpointStore(cwd, "t3d")
            registry = build_registry(
                cwd,
                scope=TaskScope(cwd, "删除 target.txt"),
                checkpoint=store,
            )
            executor = AgentLoop(
                FakeLLM(
                    [
                        '```tool\n{"tool": "delete", "args": {"path": "target.txt"}}\n```',
                        "```done\n已删除\n```",
                    ]
                ),
                registry,
                TraceWriter("t3d", trace_dir=trace_dir),
                max_steps=3,
            )
            reviewer = Reviewer(
                FakeLLM(["```done\nAPPROVED: 允许删除\n```"]),
                build_registry(cwd, read_only=True),
                TraceWriter("t3dr", trace_dir=trace_dir),
            )
            runner = DualAgentRunner(
                executor,
                reviewer,
                TraceWriter("t3dx", trace_dir=trace_dir),
                max_rounds=1,
            )
            state = TaskState("t3d", "删除 target.txt", cwd)
            runner.run(state)
            self.assertTrue(state.review_approved)
            self.assertFalse(
                os.path.exists(os.path.join(cwd, "target.txt"))
            )
            self.assertTrue(store.exists())
            store.rollback()
            with open(
                os.path.join(cwd, "target.txt"), encoding="utf-8"
            ) as file:
                self.assertEqual(file.read(), "old")

    def test_intermediate_rollback_keeps_correct_writes(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as trace_dir:
            for name, text in (("a.txt", "a-old"), ("b.txt", "b-old")):
                with open(
                    os.path.join(cwd, name), "w", encoding="utf-8"
                ) as file:
                    file.write(text)
            store = CheckpointStore(cwd, "t3e")
            registry = build_registry(
                cwd,
                scope=TaskScope(cwd, "修改 a.txt 和 b.txt 为 hello"),
                checkpoint=store,
            )
            executor_llm = RecordingLLM(
                [
                    '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "a-new"}}\n```',
                    '```tool\n{"tool": "write", "args": {"path": "b.txt", "content": "b-wrong"}}\n```',
                    "```done\n已修改\n```",
                    '```tool\n{"tool": "write", "args": {"path": "b.txt", "content": "b-correct"}}\n```',
                    "```done\n已修复\n```",
                ]
            )
            executor = AgentLoop(
                executor_llm,
                registry,
                TraceWriter("t3e", trace_dir=trace_dir),
                max_steps=5,
            )
            reviewer = Reviewer(
                FakeLLM(
                    [
                        "```done\nREJECTED: b.txt 内容不对\n```",
                        "```done\nAPPROVED: 现在正确\n```",
                    ]
                ),
                build_registry(cwd, read_only=True),
                TraceWriter("t3er", trace_dir=trace_dir),
            )
            runner = DualAgentRunner(
                executor,
                reviewer,
                TraceWriter("t3ex", trace_dir=trace_dir),
                max_rounds=2,
            )
            state = TaskState("t3e", "修改 a.txt 和 b.txt 为 hello", cwd)
            runner.run(state)
            self.assertTrue(state.review_approved)
            with open(os.path.join(cwd, "a.txt"), encoding="utf-8") as file:
                self.assertEqual(file.read(), "a-new")
            with open(os.path.join(cwd, "b.txt"), encoding="utf-8") as file:
                self.assertEqual(file.read(), "b-correct")
            user_texts = [
                message["content"]
                for call in executor_llm.history
                for message in call
                if message["role"] == "user"
            ]
            self.assertTrue(
                any("已恢复被删除/移动的文件" in text for text in user_texts)
            )
            self.assertTrue(
                any("其他已完成改动保留" in text for text in user_texts)
            )

    def test_final_rejection_rolls_back_all_writes(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as trace_dir:
            for name, text in (("a.txt", "a-old"), ("b.txt", "b-old")):
                with open(
                    os.path.join(cwd, name), "w", encoding="utf-8"
                ) as file:
                    file.write(text)
            store = CheckpointStore(cwd, "t3f")
            registry = build_registry(
                cwd,
                scope=TaskScope(cwd, "修改 a.txt 和 b.txt 为 hello"),
                checkpoint=store,
            )
            executor = AgentLoop(
                FakeLLM(
                    [
                        '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "a-new"}}\n```',
                        '```tool\n{"tool": "write", "args": {"path": "b.txt", "content": "b-wrong"}}\n```',
                        "```done\n已修改\n```",
                    ]
                ),
                registry,
                TraceWriter("t3f", trace_dir=trace_dir),
                max_steps=4,
            )
            reviewer = Reviewer(
                FakeLLM(["```done\nREJECTED: b.txt 内容不对\n```"]),
                build_registry(cwd, read_only=True),
                TraceWriter("t3fr", trace_dir=trace_dir),
            )
            runner = DualAgentRunner(
                executor,
                reviewer,
                TraceWriter("t3fx", trace_dir=trace_dir),
                max_rounds=1,
            )
            state = TaskState("t3f", "修改 a.txt 和 b.txt 为 hello", cwd)
            runner.run(state)
            self.assertEqual(state.status, "failed")
            self.assertEqual(state.stop_reason, "review_rejected")
            with open(os.path.join(cwd, "a.txt"), encoding="utf-8") as file:
                self.assertEqual(file.read(), "a-old")
            with open(os.path.join(cwd, "b.txt"), encoding="utf-8") as file:
                self.assertEqual(file.read(), "b-old")


class TestManualRollback(unittest.TestCase):
    def test_rollback_module_restores(self):
        with tempfile.TemporaryDirectory() as cwd:
            with open(
                os.path.join(cwd, "a.txt"), "w", encoding="utf-8"
            ) as file:
                file.write("old")
            store = CheckpointStore(cwd, "t4")
            store.prepare("delete", {"path": "a.txt"})
            os.remove(os.path.join(cwd, "a.txt"))
            old_argv = sys.argv
            sys.argv = ["rollback", "--task-id", "t4", "--cwd", cwd]
            try:
                rollback_module.main()
            finally:
                sys.argv = old_argv
            with open(
                os.path.join(cwd, "a.txt"), encoding="utf-8"
            ) as file:
                self.assertEqual(file.read(), "old")
