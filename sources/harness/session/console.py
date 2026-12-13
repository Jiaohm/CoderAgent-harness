"""控制台编码：让 cmd / PowerShell / Git Bash 都能正常显示中文。
"""
from __future__ import annotations

import os
import sys


def configure_console() -> None:
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)
            kernel32.SetConsoleCP(65001)
        except Exception:
            # 非真实控制台（IDE、重定向）没有代码页，忽略即可。
            pass

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
