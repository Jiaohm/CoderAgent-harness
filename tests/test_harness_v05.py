"""工作区锁 + 删除保护。"""
from __future__ import annotations

import importlib
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from sources.harness.control.lock import WorkspaceBusy, WorkspaceLock
from sources.harness.core.loop import SYSTEM_PROMPT
from sources.harness.review.reviewer import REVIEW_SYSTEM_PROMPT
from sources.harness.control.scope import TaskScope
from sources.harness.control.tools import build_registry
from sources.harness.core.verify import extract_paths


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestWorkspaceLock(unittest.TestCase):
    def test_lock_file_and_release(self):
        with tempfile.TemporaryDirectory() as cwd:
            lock = WorkspaceLock(cwd, timeout=0)
            lock.acquire()
            self.assertTrue(os.path.exists(lock.path))
            lock.release()
            again = WorkspaceLock(cwd, timeout=0)
            again.acquire()
            again.release()

    def test_second_process_gets_busy(self):
        with tempfile.TemporaryDirectory() as cwd:
            lock = WorkspaceLock(cwd, timeout=0)
            lock.acquire()
            try:
                code = (
                    "import sys\n"
                    "from sources.harness.control.lock import WorkspaceLock, WorkspaceBusy\n"
                    "try:\n"
                    "    WorkspaceLock(sys.argv[1], timeout=0.3).acquire()\n"
                    "except WorkspaceBusy:\n"
                    "    sys.exit(3)\n"
                    "sys.exit(0)\n"
                )
                env = {**os.environ, "PYTHONPATH": PROJECT_ROOT}
                child = subprocess.run(
                    [sys.executable, "-c", code, cwd],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                self.assertEqual(child.returncode, 3, child.stderr)
            finally:
                lock.release()
            child = subprocess.run(
                [sys.executable, "-c", code, cwd],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self.assertEqual(child.returncode, 0, child.stderr)


class TestTaskScope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        for name in ("keep.txt", "target.txt"):
            with open(os.path.join(self.cwd, name), "w", encoding="utf-8") as file:
                file.write("x")
        self.scope = TaskScope(self.cwd, "删除 target.txt")

    def tearDown(self):
        self.tmp.cleanup()

    def test_delete_baseline_unmentioned_blocked(self):
        ok, reason = self.scope.check("delete", {"path": "keep.txt"})
        self.assertFalse(ok)
        self.assertIn("任务开始前", reason)

    def test_delete_task_path_allowed(self):
        ok, _ = self.scope.check("delete", {"path": "target.txt"})
        self.assertTrue(ok)

    def test_created_file_allowed(self):
        self.scope.record("write", {"path": "new.txt"})
        ok, _ = self.scope.check("delete", {"path": "new.txt"})
        self.assertTrue(ok)

    def test_write_baseline_then_delete_blocked(self):
        self.scope.record("write", {"path": "keep.txt"})
        ok, _ = self.scope.check("delete", {"path": "keep.txt"})
        self.assertFalse(ok)

    def test_external_new_file_blocked(self):
        with open(os.path.join(self.cwd, "external.txt"), "w", encoding="utf-8") as file:
            file.write("x")
        ok, reason = self.scope.check("delete", {"path": "external.txt"})
        self.assertFalse(ok)
        self.assertIn("其他进程", reason)

    def test_move_source_checked(self):
        ok, _ = self.scope.check(
            "move", {"source": "keep.txt", "destination": "x.txt"}
        )
        self.assertFalse(ok)
        ok, _ = self.scope.check(
            "move", {"source": "target.txt", "destination": "x.txt"}
        )
        self.assertTrue(ok)

    def test_move_destination_baseline_blocked(self):
        self.scope.record("write", {"path": "new.txt"})
        ok, _ = self.scope.check(
            "move", {"source": "new.txt", "destination": "keep.txt"}
        )
        self.assertFalse(ok)
        ok, _ = self.scope.check(
            "move", {"source": "new.txt", "destination": "other.txt"}
        )
        self.assertTrue(ok)

    def test_extract_paths(self):
        self.assertEqual(extract_paths("删除 target.txt"), {"target.txt"})
        self.assertIn(
            "demo2.txt", extract_paths("创建 demo2.txt 并写入 hello")
        )


class TestRegistryScope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        for name in ("keep.txt", "target.txt"):
            with open(os.path.join(self.cwd, name), "w", encoding="utf-8") as file:
                file.write("x")
        self.scope = TaskScope(self.cwd, "删除 target.txt")
        self.registry = build_registry(self.cwd, scope=self.scope)

    def tearDown(self):
        self.tmp.cleanup()

    def test_delete_blocked_by_scope(self):
        result = self.registry.call("delete", {"path": "keep.txt"})
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)
        self.assertIn("[scope]", result.output)

    def test_task_delete_allowed(self):
        self.assertTrue(
            self.registry.call("delete", {"path": "target.txt"}).ok
        )

    def test_write_then_delete_allowed(self):
        self.assertTrue(
            self.registry.call(
                "write", {"path": "new.txt", "content": "x"}
            ).ok
        )
        self.assertTrue(
            self.registry.call("delete", {"path": "new.txt"}).ok
        )

    def test_prompts_have_scope_rule(self):
        self.assertIn("不要删除或修改与当前任务无关的文件", SYSTEM_PROMPT)
        self.assertIn("不要要求执行者删除任务范围外", REVIEW_SYSTEM_PROMPT)


class TestCliLock(unittest.TestCase):
    def test_cli_reports_busy_workspace(self):
        with tempfile.TemporaryDirectory() as cwd:
            lock = WorkspaceLock(cwd, timeout=0)
            lock.acquire()
            try:
                env = {**os.environ, "PYTHONPATH": PROJECT_ROOT}
                child = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "sources.harness.entry.cli",
                        "--task",
                        "你好",
                        "--cwd",
                        cwd,
                        "--lock-timeout",
                        "0",
                        "--dry-run",
                        "--no-memory",
                        "--no-mcp",
                        "--no-skills",
                    ],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                self.assertEqual(child.returncode, 2, child.stderr)
                self.assertIn(
                    "另一个终端", child.stdout + child.stderr
                )
            finally:
                lock.release()


class TestServerScopeLifecycle(unittest.TestCase):
    def test_busy_request_does_not_clear_running_scope(self):
        with tempfile.TemporaryDirectory() as cwd:
            with patch.dict(
                os.environ,
                {"HARNESS_NO_MCP": "1", "DEEPSEEK_API_KEY": "test"},
            ):
                server = importlib.import_module("sources.harness.entry.server")
            started = threading.Event()
            release = threading.Event()

            class FakeAgentLoop:
                def __init__(self, *args, **kwargs):
                    pass

                def run(self, state):
                    started.set()
                    release.wait(5)
                    state.status = "done"
                    state.stop_reason = "model_done"

            class FakeSession:
                def __init__(self, *args, **kwargs):
                    pass

                def touch_latest(self):
                    pass

            with patch.object(server, "CWD", cwd), patch.object(
                server, "TRACE_DIR", os.path.join(cwd, "traces")
            ), patch.object(
                server, "AgentLoop", FakeAgentLoop
            ), patch.object(
                server, "SessionStore", FakeSession
            ), patch.object(
                server,
                "WorkspaceLock",
                lambda *a, **k: WorkspaceLock(cwd, timeout=0.2),
            ):
                events_a = queue.Queue()
                thread_a = threading.Thread(
                    target=server._run,
                    args=(server.RunRequest(task="创建 x.txt"), "a", events_a),
                )
                thread_a.start()
                thread_b = None
                try:
                    self.assertTrue(started.wait(2))
                    self.assertIsNotNone(server.REGISTRY.checkpoint)
                    events_b = queue.Queue()
                    thread_b = threading.Thread(
                        target=server._run,
                        args=(server.RunRequest(task="创建 y.txt"), "b", events_b),
                    )
                    thread_b.start()
                    thread_b.join(5)
                    self.assertFalse(thread_b.is_alive())
                    self.assertIsNotNone(server.REGISTRY.scope)
                    self.assertIsNotNone(server.REGISTRY.checkpoint)
                finally:
                    release.set()
                    thread_a.join(5)
                    if thread_b is not None:
                        thread_b.join(5)
                self.assertFalse(thread_a.is_alive())
                self.assertIsNone(server.REGISTRY.scope)
                self.assertIsNone(server.REGISTRY.checkpoint)


class TestReplLock(unittest.TestCase):
    def test_repl_releases_lock(self):
        with tempfile.TemporaryDirectory() as cwd:
            env = {**os.environ, "PYTHONPATH": PROJECT_ROOT}
            child = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sources.harness.entry.repl",
                    "--dry-run",
                    "--no-memory",
                    "--no-mcp",
                    "--no-skills",
                    "--cwd",
                    cwd,
                    "--lock-timeout",
                    "0",
                ],
                cwd=cwd,
                input="你好\nexit\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=30,
            )
            self.assertEqual(child.returncode, 0, child.stderr)
            lock = WorkspaceLock(cwd, timeout=0)
            lock.acquire()
            lock.release()
