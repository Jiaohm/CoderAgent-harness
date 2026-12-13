"""D6：执行者 + 审查者。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("eval.runner")

from eval.metrics import summarize
from eval.runner import run_task
from eval.tasks import TaskSpec
from sources.harness.core.llm import FakeLLM
from sources.harness.core.loop import AgentLoop
from sources.harness.core.models import TaskState
from sources.harness.review.reviewer import (
    DualAgentRunner,
    Reviewer,
    has_side_effects,
    parse_review_verdict,
)
from sources.harness.session.store import SessionStore
from sources.harness.control.snapshot import ArtifactSnapshot, FileChange, render_changes
from sources.harness.control.tools import build_registry, is_side_effecting_call
from sources.harness.core.trace import TraceWriter


class TestSideEffectDetection(unittest.TestCase):
    def test_write_tools_trigger(self):
        for name in ("write", "append", "delete", "move"):
            self.assertTrue(is_side_effecting_call(name, {}))

    def test_read_tools_do_not_trigger(self):
        for name in ("read", "list", "search", "skill"):
            self.assertFalse(is_side_effecting_call(name, {}))

    def test_bash_modification_triggers(self):
        self.assertTrue(
            is_side_effecting_call("bash", {"command": "echo hi > a.txt"})
        )
        self.assertTrue(
            is_side_effecting_call("bash", {"command": "sed -i 's/a/b/' a.txt"})
        )
        self.assertTrue(is_side_effecting_call("bash", {"command": "rm a.txt"}))
        self.assertFalse(is_side_effecting_call("bash", {"command": "pytest -q"}))

    def test_mcp_side_effect_by_name(self):
        self.assertTrue(is_side_effecting_call("mcp__fs__write_file", {}))
        self.assertTrue(is_side_effecting_call("mcp__fs__edit_file", {}))
        self.assertFalse(is_side_effecting_call("mcp__fs__read_file", {}))

    def test_read_only_bash_with_write_words_does_not_trigger(self):
        for command in ("cat rm.txt", "grep -rn rm src/", "ls touch/"):
            with self.subTest(command=command):
                self.assertFalse(
                    is_side_effecting_call("bash", {"command": command})
                )


class TestReadOnlyRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.registry = build_registry(self.cwd, read_only=True)
        with open(os.path.join(self.cwd, "a.txt"), "w", encoding="utf-8") as file:
            file.write("hello")

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_allowed(self):
        result = self.registry.call("read", {"path": "a.txt"})
        self.assertTrue(result.ok)
        self.assertIn("hello", result.output)

    def test_write_append_delete_move_blocked(self):
        for name, args in (
            ("write", {"path": "a.txt", "content": "x"}),
            ("append", {"path": "a.txt", "content": "x"}),
            ("delete", {"path": "a.txt"}),
            ("move", {"source": "a.txt", "destination": "b.txt"}),
        ):
            with self.subTest(name=name):
                result = self.registry.call(name, args)
                self.assertFalse(result.ok)
                self.assertTrue(result.blocked)

    def test_bash_blocked_even_read_only_command(self):
        result = self.registry.call("bash", {"command": "pytest -q"})
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)

    def test_mcp_all_tools_blocked_in_read_only_mode(self):
        bundle = SimpleNamespace(
            tools={
                "mcp__fs__write_file": {
                    "description": "",
                    "schema": {},
                    "call": lambda args: "written",
                },
                "mcp__fs__read_file": {
                    "description": "",
                    "schema": {},
                    "call": lambda args: "content",
                },
                "mcp__x__exec": {
                    "description": "",
                    "schema": {},
                    "call": lambda args: "executed",
                },
            },
            prompt=lambda: "",
        )
        registry = build_registry(self.cwd, mcp=bundle, read_only=True)
        for name in (
            "mcp__fs__write_file",
            "mcp__fs__read_file",
            "mcp__x__exec",
        ):
            with self.subTest(name=name):
                result = registry.call(name, {"path": "a.txt"})
                self.assertFalse(result.ok)
                self.assertTrue(result.blocked)


class TestArtifactSnapshot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.snapshot = ArtifactSnapshot(self.cwd)
        self._write("keep.txt", "same")
        self._write("change.txt", "old")
        self._write("delete.txt", "bye")

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        path = os.path.join(self.cwd, name)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)

    def test_diff_added_modified_deleted(self):
        before = self.snapshot.capture()
        self._write("change.txt", "new")
        os.remove(os.path.join(self.cwd, "delete.txt"))
        self._write("added.txt", "hi")
        changes = {
            change.path: change.kind
            for change in self.snapshot.diff(before, self.snapshot.capture())
        }
        self.assertEqual(changes["change.txt"], "modified")
        self.assertEqual(changes["delete.txt"], "deleted")
        self.assertEqual(changes["added.txt"], "added")
        self.assertNotIn("keep.txt", changes)

    def test_render_contains_content_and_delete_marker(self):
        before = self.snapshot.capture()
        self._write("change.txt", "new")
        os.remove(os.path.join(self.cwd, "delete.txt"))
        changes = self.snapshot.diff(before, self.snapshot.capture())
        text = render_changes(changes)
        self.assertIn("change.txt", text)
        self.assertIn("new", text)
        self.assertIn("delete.txt", text)
        self.assertIn("(deleted)", text)

    def test_skip_dirs_are_ignored(self):
        skip_dirs = (
            ".git", ".venv", "__pycache__", ".ruff_cache",
            ".mypy_cache", ".venv-mem0",
        )
        for name in skip_dirs:
            os.makedirs(os.path.join(self.cwd, name), exist_ok=True)
            self._write(os.path.join(name, "config"), "secret")
        captured = self.snapshot.capture()
        for name in skip_dirs:
            self.assertNotIn(os.path.join(name, "config"), captured)

    def test_large_file_modification_not_reported_deleted(self):
        big = os.path.join(self.cwd, "big.txt")
        with open(big, "wb") as file:
            file.write(b"a" * (900 * 1024))
        before = self.snapshot.capture()
        with open(big, "ab") as file:
            file.write(b"b" * (300 * 1024))
        changes = {
            change.path: change.kind
            for change in self.snapshot.diff(before, self.snapshot.capture())
        }
        self.assertEqual(changes["big.txt"], "modified")

    def test_more_than_200_files_are_captured(self):
        for index in range(210):
            self._write(f"file_{index}.txt", "x")
        self.assertGreaterEqual(len(self.snapshot.capture()), 213)


class RecordingLLM(FakeLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.last_messages = []

    def complete(self, messages):
        self.last_messages = messages
        return super().complete(messages)


class TestReviewVerdict(unittest.TestCase):
    def test_approved(self):
        decision = parse_review_verdict("APPROVED: 改对了")
        self.assertIsNotNone(decision)
        self.assertTrue(decision.approved)
        self.assertIn("改对", decision.reasons)

    def test_rejected(self):
        decision = parse_review_verdict("REJECTED: timeout 还是 80")
        self.assertIsNotNone(decision)
        self.assertFalse(decision.approved)
        self.assertIn("80", decision.reasons)

    def test_unknown_returns_none(self):
        self.assertIsNone(parse_review_verdict("看起来不错"))

    def test_not_approved_is_not_accepted(self):
        self.assertIsNone(parse_review_verdict("NOT APPROVED"))
        self.assertIsNone(parse_review_verdict("无法判断是否 APPROVED"))


class TestReviewer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.trace_tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.registry = build_registry(self.cwd, read_only=True)
        self.trace = TraceWriter("r", trace_dir=self.trace_tmp.name)

    def tearDown(self):
        self.trace_tmp.cleanup()
        self.tmp.cleanup()

    def _changes(self):
        return [FileChange("a.txt", "modified", "hello")]

    def test_done_approved(self):
        llm = FakeLLM(["```done\nAPPROVED: 内容正确\n```"])
        decision = Reviewer(llm, self.registry, self.trace).review(
            "修改 a.txt", "done", self._changes(), []
        )
        self.assertTrue(decision.approved)
        self.assertEqual(decision.steps, 1)
        self.assertGreater(decision.tokens, 0)

    def test_bare_approved_is_accepted(self):
        llm = FakeLLM(["APPROVED: 没问题"])
        decision = Reviewer(llm, self.registry, self.trace).review(
            "修改 a.txt", "done", self._changes(), []
        )
        self.assertTrue(decision.approved)

    def test_invalid_output_rejected(self):
        llm = FakeLLM(["看起来不错"])
        decision = Reviewer(llm, self.registry, self.trace).review(
            "修改 a.txt", "done", self._changes(), []
        )
        self.assertFalse(decision.approved)
        self.assertIn("明确结论", decision.reasons)

    def test_read_tool_then_approve(self):
        with open(os.path.join(self.cwd, "a.txt"), "w", encoding="utf-8") as file:
            file.write("hello")
        llm = RecordingLLM(
            [
                '```tool\n{"tool": "read", "args": {"path": "a.txt"}}\n```',
                "```done\nAPPROVED: 内容正确\n```",
            ]
        )
        decision = Reviewer(llm, self.registry, self.trace).review(
            "修改 a.txt", "done", [], []
        )
        self.assertTrue(decision.approved)
        self.assertEqual(decision.steps, 2)
        self.assertIn("hello", llm.last_messages[-1]["content"])

    def test_max_steps_rejected(self):
        llm = FakeLLM(['```tool\n{"tool": "list", "args": {}}\n```'])
        decision = Reviewer(
            llm, self.registry, self.trace, max_steps=2
        ).review("修改 a.txt", "done", [], [])
        self.assertFalse(decision.approved)
        self.assertEqual(decision.steps, 2)
        self.assertIn("步数", decision.reasons)

    def test_reviewer_write_blocked_workspace_unchanged(self):
        llm = RecordingLLM(
            [
                '```tool\n{"tool": "write", "args": {"path": "x.txt", "content": "bad"}}\n```',
                "```done\nAPPROVED: 已检查\n```",
            ]
        )
        reviewer = Reviewer(llm, self.registry, self.trace)
        decision = reviewer.review(
            "修改 a.txt", "done", self._changes(), []
        )
        self.assertFalse(
            os.path.exists(os.path.join(self.cwd, "x.txt"))
        )
        self.assertTrue(decision.approved)
        self.assertTrue(
            any(
                record.get("event") == "review_tool_call"
                and record.get("ok") is False
                for record in reviewer.trace.records
            )
        )

    def test_reviewer_bash_blocked_workspace_unchanged(self):
        llm = RecordingLLM(
            [
                "```bash\necho bad > x.txt\n```",
                "```done\nREJECTED: 不能执行 bash\n```",
            ]
        )
        reviewer = Reviewer(llm, self.registry, self.trace)
        decision = reviewer.review(
            "修改 a.txt", "done", self._changes(), []
        )
        self.assertFalse(
            os.path.exists(os.path.join(self.cwd, "x.txt"))
        )
        self.assertFalse(decision.approved)
        self.assertEqual(decision.steps, 2)


class TestHasSideEffects(unittest.TestCase):
    def test_write_record(self):
        records = [
            {"event": "tool_call", "ok": True, "tool": "write", "args": {}}
        ]
        self.assertTrue(has_side_effects(records))

    def test_read_record(self):
        records = [
            {"event": "tool_call", "ok": True, "tool": "read", "args": {}}
        ]
        self.assertFalse(has_side_effects(records))

    def test_failed_write(self):
        records = [
            {"event": "tool_call", "ok": False, "tool": "write", "args": {}}
        ]
        self.assertFalse(has_side_effects(records))

    def test_bash_sed(self):
        records = [
            {
                "event": "tool_call",
                "ok": True,
                "tool": "bash",
                "args": {"command": "sed -i 's/a/b/' a.txt"},
            }
        ]
        self.assertTrue(has_side_effects(records))


class TestDualAgentRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.trace_tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.trace = TraceWriter("d", trace_dir=self.trace_tmp.name)

    def tearDown(self):
        self.trace_tmp.cleanup()
        self.tmp.cleanup()

    def _runner(self, executor_replies, reviewer_replies, max_rounds=2):
        executor_llm = FakeLLM(executor_replies)
        reviewer_llm = FakeLLM(reviewer_replies)
        executor = AgentLoop(
            executor_llm,
            build_registry(self.cwd),
            self.trace,
            max_steps=5,
        )
        reviewer = Reviewer(
            reviewer_llm,
            build_registry(self.cwd, read_only=True),
            self.trace,
        )
        return DualAgentRunner(
            executor, reviewer, self.trace, max_rounds=max_rounds
        )

    def test_write_and_approve(self):
        runner = self._runner(
            [
                '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "hello"}}\n```',
                "```done\n已写入\n```",
            ],
            ["```done\nAPPROVED: 内容正确\n```"],
        )
        state = TaskState("d", "创建 a.txt 并写入 hello", self.cwd)
        runner.run(state)
        self.assertEqual(state.status, "done")
        self.assertEqual(state.stop_reason, "review_approved")
        self.assertTrue(state.review_approved)
        self.assertEqual(state.review_rounds, 1)
        self.assertIn("a.txt", state.changed_files)

    def test_read_only_task_skips_reviewer(self):
        runner = self._runner(
            ["```answer\n这是解释\n```"],
            ["```done\nAPPROVED: 不应调用\n```"],
        )
        state = TaskState("d", "解释一下 grep", self.cwd)
        runner.run(state)
        self.assertEqual(state.review_rounds, 0)
        self.assertIsNone(state.review_approved)
        self.assertEqual(runner.reviewer.trace.records, [])

    def test_reject_then_retry_then_approve(self):
        runner = self._runner(
            [
                '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "80"}}\n```',
                "```done\n已写入\n```",
                '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "90"}}\n```',
                "```done\n已修复\n```",
            ],
            [
                "```done\nREJECTED: 应该是 90\n```",
                "```done\nAPPROVED: 现在是 90\n```",
            ],
        )
        state = TaskState("d", "修改 a.txt 为 90", self.cwd)
        runner.run(state)
        self.assertTrue(state.review_approved)
        self.assertEqual(state.stop_reason, "review_approved")
        self.assertEqual(state.review_rounds, 2)
        with open(os.path.join(self.cwd, "a.txt"), encoding="utf-8") as file:
            self.assertEqual(file.read(), "90")
        records = [
            json.loads(line)
            for line in open(self.trace.path, encoding="utf-8")
        ]
        self.assertIn(
            "review_retry", {record["event"] for record in records}
        )

    def test_reject_twice_fails(self):
        runner = self._runner(
            [
                '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "80"}}\n```',
                "```done\n已写入\n```",
            ],
            [
                "```done\nREJECTED: 值不对\n```",
                "```done\nREJECTED: 还是不对\n```",
            ],
            max_rounds=2,
        )
        state = TaskState("d", "修改 a.txt 为 90", self.cwd)
        runner.run(state)
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.stop_reason, "review_rejected")
        self.assertFalse(state.review_approved)

    def test_trace_has_actor_and_review_events(self):
        runner = self._runner(
            [
                '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "hello"}}\n```',
                "```done\n已写入\n```",
            ],
            ["```done\nAPPROVED: 内容正确\n```"],
        )
        state = TaskState("d", "创建 a.txt 并写入 hello", self.cwd)
        runner.run(state)
        records = [
            json.loads(line)
            for line in open(self.trace.path, encoding="utf-8")
        ]
        events = {record["event"] for record in records}
        self.assertIn("review_started", events)
        self.assertIn("review_decision", events)
        self.assertIn("review_final", events)
        self.assertTrue(any(r.get("actor") == "reviewer" for r in records))
        self.assertTrue(any(r.get("actor") == "executor" for r in records))

    def test_read_only_command_with_rm_in_name_skips_review(self):
        with open(os.path.join(self.cwd, "rm.txt"), "w", encoding="utf-8") as file:
            file.write("hello")
        runner = self._runner(
            [
                "```bash\ncat rm.txt\n```",
                "```answer\n内容是 hello\n```",
            ],
            ["```done\nAPPROVED: 不应调用\n```"],
        )
        state = TaskState("d", "读取 rm.txt 并报告内容", self.cwd)
        runner.run(state)
        self.assertEqual(state.review_rounds, 0)
        self.assertIsNone(state.review_approved)
        self.assertEqual(runner.reviewer.trace.records, [])

    def test_script_side_effect_triggers_review(self):
        class ScriptExecutor:
            def __init__(self, cwd):
                self.cwd = cwd
                self.trace = None

            def run(self, state):
                with open(
                    os.path.join(self.cwd, "script_out.txt"),
                    "w",
                    encoding="utf-8",
                ) as file:
                    file.write("made by script")
                state.status = "done"
                state.stop_reason = "model_done"
                state.result = "done"

        executor = ScriptExecutor(self.cwd)
        reviewer = Reviewer(
            FakeLLM(["```done\nAPPROVED: 文件已生成\n```"]),
            build_registry(self.cwd, read_only=True),
            self.trace,
        )
        runner = DualAgentRunner(
            executor, reviewer, self.trace, max_rounds=1
        )
        state = TaskState("d", "运行脚本生成文件", self.cwd)
        runner.run(state)
        self.assertTrue(state.review_approved)
        self.assertEqual(state.review_rounds, 1)
        self.assertIn("script_out.txt", state.changed_files)

    def test_reviewer_exception_is_rejected(self):
        class FailingReviewer:
            def review(self, *args, **kwargs):
                raise RuntimeError("boom")

        executor = AgentLoop(
            FakeLLM(
                [
                    '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "hello"}}\n```',
                    "```done\n已写入\n```",
                ]
            ),
            build_registry(self.cwd),
            self.trace,
            max_steps=5,
        )
        runner = DualAgentRunner(
            executor, FailingReviewer(), self.trace, max_rounds=1
        )
        state = TaskState("d", "创建 a.txt 并写入 hello", self.cwd)
        runner.run(state)
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.stop_reason, "review_rejected")
        self.assertIn("审查异常", state.result)


class TestReviewSummary(unittest.TestCase):
    def test_review_sub_summary(self):
        results = [
            {
                "category": "file_ops",
                "passed": True,
                "steps": 2,
                "tokens": 150,
                "review_rounds": 1,
                "review_tokens": 50,
                "review_steps": 2,
                "review_rejected": False,
            },
            {
                "category": "file_ops",
                "passed": False,
                "steps": 1,
                "tokens": 120,
                "review_rounds": 1,
                "review_tokens": 40,
                "review_steps": 1,
                "review_rejected": True,
            },
        ]
        summary = summarize(results)
        review = summary["categories"]["file_ops"]["review"]
        self.assertEqual(review["n"], 2)
        self.assertEqual(review["rejected"], 1)
        self.assertEqual(review["avg_tokens"], 45)
        self.assertEqual(review["avg_rounds"], 1.0)

    def test_no_review_fields_has_no_review_subtable(self):
        summary = summarize(
            [
                {
                    "category": "file_ops",
                    "passed": True,
                    "steps": 1,
                    "tokens": 100,
                }
            ]
        )
        self.assertNotIn("review", summary["categories"]["file_ops"])


class TestEvalReviewIntegration(unittest.TestCase):
    def test_run_task_review_with_fake_llm(self):
        def setup(workdir):
            return None

        def verify(workdir, state, records):
            target = workdir / "a.txt"
            ok = (
                target.exists()
                and target.read_text(encoding="utf-8") == "hello"
            )
            return ok, "" if ok else "内容不对"

        task = TaskSpec(
            "fake_review",
            "file_ops",
            "创建 a.txt 并写入 hello",
            setup,
            verify,
            max_steps=3,
        )
        llm = FakeLLM(
            [
                '```tool\n{"tool": "write", "args": {"path": "a.txt", "content": "hello"}}\n```',
                "```done\n已写入\n```",
                "```done\nAPPROVED: 内容正确\n```",
            ]
        )
        with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as traces:
            with patch("eval.runner.WORK_DIR", Path(work)), patch(
                "eval.runner.TRACE_DIR", Path(traces)
            ):
                result = run_task(task, llm, review=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["review_rounds"], 1)
        self.assertGreater(result["review_tokens"], 0)
        self.assertIn("a.txt", result["changed_files"])


class TestStorageFilenames(unittest.TestCase):
    def test_trace_filename_has_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceWriter("task1", trace_dir=tmp)
            name = os.path.basename(trace.path)
            self.assertRegex(
                name, r"^\d{8}-\d{6}-\d{3}_task1\.jsonl$"
            )

    def test_session_filename_has_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = SessionStore(base_dir=tmp)
            name = os.path.basename(session.path)
            self.assertRegex(
                name, r"^s_\d{8}-\d{6}-\d{3}_[0-9a-f]{8}\.jsonl$"
            )
