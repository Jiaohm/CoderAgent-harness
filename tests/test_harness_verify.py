import os
import tempfile
import unittest

from sources.harness.core.models import Step, TaskState
from sources.harness.core.verify import verify_done


class TestVerifyDone(unittest.TestCase):
    def test_delete_without_path_rejected(self):
        state = TaskState("t", "把示例文件删除", ".")
        ok, reason = verify_done(state, "把示例文件删除")
        self.assertFalse(ok)
        self.assertIn("未指明", reason)

    def test_delete_without_path_confirmed_by_step(self):
        state = TaskState("t", "把示例文件删除", ".")
        state.steps.append(
            Step(0, 'delete {"path": "example.md"}', "ok", True, 0)
        )
        ok, _ = verify_done(state, "把示例文件删除")
        self.assertTrue(ok)

    def test_delete_missing_named_file_passes(self):
        with tempfile.TemporaryDirectory() as cwd:
            state = TaskState("t", "删除 target.txt", cwd)
            ok, _ = verify_done(state, "删除 target.txt")
            self.assertTrue(ok)

    def test_delete_moved_file_rejected(self):
        with tempfile.TemporaryDirectory() as cwd:
            source = os.path.join(cwd, "target.txt")
            destination = source + ".bak"
            with open(source, "w", encoding="utf-8") as file:
                file.write("x")
            os.replace(source, destination)
            state = TaskState("t", "删除 target.txt", cwd)
            state.steps.append(
                Step(
                    0,
                    'move {"source": "target.txt", '
                    '"destination": "target.txt.bak"}',
                    "",
                    True,
                    0,
                )
            )
            ok, reason = verify_done(state, "删除 target.txt")
            self.assertFalse(ok)
            self.assertIn("移动", reason)


if __name__ == "__main__":
    unittest.main()
