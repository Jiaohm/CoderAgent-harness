import unittest
from unittest.mock import patch

from sources.harness.entry.cli import ApprovalPolicy


class TestApprovalPolicy(unittest.TestCase):
    def test_yes_allows(self):
        policy = ApprovalPolicy()
        with patch("sys.stdin.isatty", return_value=True), patch(
            "builtins.input", return_value="y"
        ):
            self.assertTrue(
                policy.ask("bash", {"command": "rm x"}, "原因")
            )

    def test_empty_denies(self):
        policy = ApprovalPolicy()
        with patch("sys.stdin.isatty", return_value=True), patch(
            "builtins.input", return_value=""
        ):
            self.assertFalse(
                policy.ask("bash", {"command": "rm x"}, "原因")
            )

    def test_always_caches_signature(self):
        policy = ApprovalPolicy()
        with patch("sys.stdin.isatty", return_value=True), patch(
            "builtins.input", return_value="a"
        ):
            self.assertTrue(
                policy.ask("delete", {"path": "x"}, "原因")
            )
        with patch("sys.stdin.isatty", return_value=True), patch(
            "builtins.input", side_effect=AssertionError("不该再次询问")
        ):
            self.assertTrue(
                policy.ask("delete", {"path": "x"}, "原因")
            )

    def test_non_tty_denies(self):
        policy = ApprovalPolicy()
        with patch("sys.stdin.isatty", return_value=False):
            self.assertFalse(
                policy.ask("delete", {"path": "x"}, "原因")
            )


if __name__ == "__main__":
    unittest.main()
