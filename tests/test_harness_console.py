import io
import os

from sources.harness.session import console


def test_truncate_output_keeps_three_lines(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    text = console.truncate_output("a\nb\nc\nd\ne")
    assert "a\nb\nc" in text
    assert "(+2 lines)" in text


def test_render_tool_call_success():
    text = console.render_tool_call(
        "list", {"path": "."}, True, 0, 12, "d .agent-data/\nf x.txt\n"
    )
    assert "⏺ list ." in text
    assert "✓" in text
    assert "2 items" in text
    assert "d .agent-data/" in text


def test_render_tool_call_failure():
    text = console.render_tool_call(
        "bash", {"command": "false"}, False, 1, 30, "boom"
    )
    assert "⏺ bash false" in text
    assert "✗" in text


def test_render_tool_call_verbose_keeps_output():
    text = console.render_tool_call(
        "bash", {"command": "x"}, True, 0, 1, "a\nb\nc\nd\ne", verbose=True
    )
    assert "e" in text
    assert "(+2 lines)" not in text


def test_render_finish_formats_tokens():
    text = console.render_finish("done", 3, 6405, 2100)
    assert "✓ done" in text
    assert "3 steps" in text
    assert "6.4k tokens" in text
    assert "2.1s" in text


def test_supports_color_disabled_by_no_color(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert console.supports_color() is False


def test_spinner_non_tty_prints_once():
    stream = io.StringIO()
    with console.Spinner("Thinking", stream=stream):
        pass
    out = stream.getvalue()
    assert "Thinking" in out
    assert "\r" not in out


def test_progress_llm_delegates():
    class Fake:
        def complete(self, messages):
            return "ok"

    assert console.ProgressLLM(Fake()).complete([]) == "ok"


def test_render_tool_call_single_item():
    text = console.render_tool_call(
        "list", {"path": "."}, True, 0, 0, "d x\n"
    )
    assert "1 item" in text
    assert "1 items" not in text


def test_render_finish_single_step():
    text = console.render_finish("done", 1, 200, 200)
    assert "1 step" in text
    assert "1 steps" not in text


def test_supports_color_requires_vt_on_windows(monkeypatch):
    monkeypatch.setattr(console.os, "name", "nt")
    monkeypatch.setattr(console.sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(console, "_VT_ENABLED", False, raising=False)
    assert console.supports_color() is False


def test_supports_color_true_when_vt_enabled(monkeypatch):
    monkeypatch.setattr(console.os, "name", "nt")
    monkeypatch.setattr(console.sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(console, "_VT_ENABLED", True, raising=False)
    assert console.supports_color() is True


def test_render_finish_includes_failure_reason():
    text = console.render_finish(
        "failed", 0, 0, 200, reason="context_overflow"
    )
    assert "failed (context_overflow)" in text


def test_render_finish_omits_zero_steps():
    text = console.render_finish("done", 0, 4200, 22400)
    assert "0 steps" not in text
    assert "4.2k tokens" in text


def test_agent_loop_notice_prints_in_display_mode(capsys):
    from sources.harness.core.loop import AgentLoop

    loop = object.__new__(AgentLoop)
    loop.display = True
    loop.verbose = False
    loop._notice("hello")
    assert "hello" in capsys.readouterr().out


def test_print_markdown_non_tty_keeps_markdown(monkeypatch, capsys):
    monkeypatch.setattr(console.sys.stdout, "isatty", lambda: False)
    console.print_markdown("## 标题\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert "## 标题" in capsys.readouterr().out


def test_print_markdown_left_aligns_headings(monkeypatch, capsys):
    import re

    monkeypatch.setattr(console, "supports_color", lambda: True)
    monkeypatch.setattr(console, "_is_tty", lambda stream: True)
    console.print_markdown("## 结果\n\n正文")
    out = capsys.readouterr().out
    clean = re.sub(r"\x1b\[[0-9;]*m", "", out)
    line = next(line for line in clean.splitlines() if "结果" in line)
    assert line.startswith("结果")


def test_print_markdown_tty_renders_table(monkeypatch, capsys):
    monkeypatch.setattr(console, "supports_color", lambda: True)
    monkeypatch.setattr(console, "_is_tty", lambda stream: True)
    console.print_markdown(
        "## 标题\n\n| A | B |\n|---|---|\n| 1 | 2 |"
    )
    out = capsys.readouterr().out
    assert "标题" in out
    assert "─" in out


def test_display_trace_only_filename():
    from sources.harness.entry.cli import _display_trace

    assert _display_trace(
        os.path.join(".agent-data", "traces", "harness", "x.jsonl")
    ) == "x.jsonl"


def test_display_cwd_relative(monkeypatch, tmp_path):
    from sources.harness.entry.cli import _display_path

    monkeypatch.chdir(tmp_path)
    assert _display_path(str(tmp_path / "sub")) == os.path.join("sub")


def test_cli_renders_tool_and_summary(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sources.harness",
            "--dry-run",
            "--no-mcp",
            "--no-memory",
            "--no-skills",
            "--cwd",
            str(tmp_path),
            "--task",
            "列出当前目录",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "HARNESS_SESSION_DIR": str(tmp_path / "sessions"),
        },
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "⏺ bash" in output
    assert "✓ done" in output
    assert "Thinking" in output
