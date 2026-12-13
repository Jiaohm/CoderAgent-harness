"""控制台编码：让 cmd / PowerShell / Git Bash 都能正常显示中文。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time


def _enable_vt() -> None:
    """Windows 控制台开启 ANSI 处理；失败时由 style 降级为无色。"""
    global _VT_ENABLED
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # stdout / stderr
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                if kernel32.SetConsoleMode(handle, mode.value | 0x0004):
                    _VT_ENABLED = True
    except Exception:
        pass


def configure_console() -> None:
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)
            kernel32.SetConsoleCP(65001)
            _enable_vt()
        except Exception:
            # 非真实控制台（IDE、重定向）没有代码页，忽略即可。
            pass

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


_ANSI = {
    "dim": "\033[2m",
    "green": "\033[32m",
    "red": "\033[31m",
    "yellow": "\033[33m",
    "cyan": "\033[36m",
    "reset": "\033[0m",
}
_VT_ENABLED = False


def supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.name == "nt" and not _VT_ENABLED:
        return False
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def style(text: str, color: str) -> str:
    if not supports_color() or color not in _ANSI:
        return text
    return f"{_ANSI[color]}{text}{_ANSI['reset']}"


def truncate_output(
    output: str, max_lines: int = 3, max_chars: int = 300
) -> str:
    text = (output or "").strip()
    if not text:
        return "(无输出)"
    lines = text.splitlines()
    kept = lines[:max_lines]
    text_out = "\n".join(kept)
    if len(text_out) > max_chars:
        text_out = text_out[:max_chars].rstrip() + "…"
    if len(lines) > max_lines:
        text_out += f"\n… (+{len(lines) - max_lines} lines)"
    return text_out


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


def _left_headings(text: str) -> str:
    """rich 默认把标题居中并给 h1 加边框；终端里改成左对齐加粗。"""
    return _HEADING_RE.sub(
        lambda match: f"**{match.group(2).strip()}**", text
    )


def print_markdown(text: str) -> None:
    """TTY 下渲染 Markdown；管道/非 TTY 保持原文，避免日志里出现控制符。"""
    if not text:
        return
    if not _is_tty(sys.stdout) or not supports_color():
        print(text)
        return
    try:
        from rich.console import Console
        from rich.markdown import Markdown

        width = min(shutil.get_terminal_size((100, 20)).columns, 100)
        Console(force_terminal=True, width=width).print(
            Markdown(_left_headings(text))
        )
    except Exception:
        print(text)


def compact_args(name: str, args: dict) -> str:
    args = args or {}
    if name == "bash":
        command = str(args.get("command", ""))
        return command.splitlines()[0][:120] if command else ""
    if name == "move":
        return f'{args.get("source", "")} -> {args.get("destination", "")}'[:120]
    if name == "search":
        return f'{args.get("pattern", "")} in {args.get("path", ".")}'[:120]
    if name in ("list", "read", "write", "append", "delete"):
        return str(args.get("path", ""))[:120]
    return json.dumps(args, ensure_ascii=False)[:120]


def render_tool_call(
    name: str,
    args: dict,
    ok: bool,
    exit_code: int,
    latency_ms: int,
    output: str,
    verbose: bool = False,
) -> str:
    mark = style("✓", "green") if ok else style("✗", "red")
    header = style(
        f"⏺ {name} {compact_args(name, args)}".rstrip(), "dim"
    )
    if name == "list" and ok:
        count = len([line for line in (output or "").splitlines() if line.strip()])
        unit = "item" if count == 1 else "items"
        detail = f"{latency_ms}ms · {count} {unit}"
    else:
        detail = f"{latency_ms}ms · exit {exit_code}"
    lines = [header, f"  {mark} {style(detail, 'dim')}"]
    body = (
        (output or "").strip()
        if verbose
        else truncate_output(output)
    )
    if body:
        for index, line in enumerate(body.splitlines()):
            prefix = "  ⎿ " if index == 0 else "     "
            lines.append(style(prefix + line, "dim"))
    return "\n".join(lines)


def _format_tokens(tokens: int) -> str:
    if tokens >= 1000:
        return f"{tokens / 1000:.1f}k"
    return str(tokens)


def render_finish(
    status: str, steps: int, tokens: int, elapsed_ms: int, reason: str = ""
) -> str:
    mark = style("✓", "green") if status == "done" else style("✗", "red")
    label = (
        f"{status} ({reason})"
        if reason and status != "done"
        else status
    )
    parts = [f"{mark} {label}"]
    if steps:
        step_unit = "step" if steps == 1 else "steps"
        parts.append(f"{steps} {step_unit}")
    parts.append(f"{_format_tokens(tokens)} tokens")
    parts.append(f"{elapsed_ms / 1000:.1f}s")
    return " · ".join(parts)


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


class Spinner:
    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, text: str = "Thinking", stream=None, interval: float = 0.08):
        self.text = text
        self.stream = stream or sys.stderr
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()

    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():
            return
        self._started = time.perf_counter()
        if not _is_tty(self.stream):
            self._write(f"✻ {self.text}…\n")
            return
        self._write(f"⠋ {self.text}…")
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        index = 0
        while not self._stop.wait(self.interval):
            index += 1
            elapsed = time.perf_counter() - self._started
            frame = self.FRAMES[index % len(self.FRAMES)]
            self._write(f"\r{frame} {self.text}… {elapsed:.1f}s")

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if _is_tty(self.stream):
            self._write("\r\033[K")

    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:
            pass


class ProgressLLM:
    def __init__(self, llm, label: str = "Thinking"):
        self.llm = llm
        self.label = label

    def complete(self, messages):
        with Spinner(self.label):
            return self.llm.complete(messages)
