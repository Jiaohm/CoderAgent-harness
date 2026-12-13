"""确定性 Gate：执行前拦截危险命令、工作区外路径和敏感文件。

为什么用规则而不是 LLM：权限判断要可复现、可单测；
模型判断可能被 prompt 注入绕过。规则只做 best-effort，不是安全沙箱。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass
class GateDecision:
    allowed: bool
    reason: str = ""
    risk: str = "normal"  # normal | dangerous


_SIMPLE_RULES = (
    (r"\bgit\s+push\b[^\n]*--force", "强制推送"),
    (r"\bgit\s+reset\s+--hard\b", "丢弃本地修改"),
    (r"\bsudo\b", "提权执行"),
    (r"\b(mkfs|diskpart)\b", "磁盘操作"),
    (r"\bformat\s+[A-Za-z]:", "格式化磁盘"),
    (r"(curl|wget)[^|\n]*\|\s*(bash|sh)\b", "远程脚本直接执行"),
    (r">\s*/dev/sd", "写块设备"),
)

_SENSITIVE = (
    r"~/\.ssh",
    r"/etc/(passwd|shadow|hosts)",
    r"[A-Za-z]:\\Windows\\System32\\config",
)

_ABS_PATH = re.compile(
    r"(?<![\w.])/[A-Za-z0-9_.\-/]+|[A-Za-z]:[\\/][^\s'\"，。；]+"
)

_WRITE_HINT = re.compile(
    r"\b(rm|mv|cp|tee|dd|chmod|chown|truncate|mkdir|touch)\b|>>?"
    r"|curl\s+[^\n]*?(?:-o|--output)\s+"
    r"|wget\s+[^\n]*?(?:-O|--output-document)\s+"
)

_EXEC_SCRIPT = re.compile(r"\b(?:bash|sh|source)\s+([^\s;|&]+)")

_CD_RE = re.compile(r"\bcd\s+([^\s;|&]+)")

# $HOME/.ssh 这类变量路径绕过了字面量 ~/.ssh 规则。
_SENSITIVE_VAR = re.compile(
    r"\$(?:HOME|USERPROFILE|\{HOME\}|\{USERPROFILE\})[^\s]*"
    r"(?:\.ssh|\.aws|\.config|\.gnupg)",
    re.I,
)


def _exec_outside(command: str) -> str:
    """提取 `bash /path/script` 这类工作区外脚本执行。"""
    for match in _EXEC_SCRIPT.finditer(command):
        path = match.group(1).strip("'\"")
        if path.startswith("-"):
            continue
        if path.startswith("/") or path.startswith("~"):
            return path
        if re.match(r"^[A-Za-z]:[\\/]", path):
            return path
    return ""

# 这些是丢弃/转发输出的设备，不是工作区外写文件。
_SAFE_DEVICES = ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty")


def _dangerous_rm(command: str) -> str:
    """解析 rm 的 flags，兼容 -rf / -fr / -r -f 三种写法。"""
    match = re.search(r"\brm\s+((?:-[A-Za-z]+\s+)+)(.+)", command)
    if not match:
        return ""
    flags = "".join(re.findall(r"-[A-Za-z]+", match.group(1))).lower()
    rest = match.group(2).strip()
    if "r" not in flags or "f" not in flags:
        return ""
    targets = [
        token.strip("'\"")
        for token in rest.split()
        if token and not token.startswith("-")
    ]
    for target in targets:
        if target in {"/", "~", "*", ".", "..", "/*", "~/*"}:
            return f"递归强制删除 {target}"
    return ""


def _normalize(path: str) -> str:
    """把 Git Bash 风格 /d/xxx 还原成 Windows 盘符路径。"""
    if os.name == "nt" and re.match(r"^/[A-Za-z]/", path):
        return path[1].upper() + ":" + path[2:].replace("/", "\\")
    return path


class Gate:
    def __init__(self, cwd: str):
        self.cwd = os.path.realpath(cwd)

    def check_bash(self, command: str) -> GateDecision:
        if not command.strip():
            return GateDecision(False, "空命令", "dangerous")

        dangerous = _dangerous_rm(command)
        if dangerous:
            return GateDecision(False, dangerous, "dangerous")

        for pattern, reason in _SIMPLE_RULES:
            if re.search(pattern, command, re.I):
                return GateDecision(False, reason, "dangerous")

        for pattern in _SENSITIVE:
            if re.search(pattern, command, re.I):
                return GateDecision(False, "访问敏感路径", "dangerous")

        if _SENSITIVE_VAR.search(command):
            return GateDecision(
                False, "访问敏感目录（变量路径）", "dangerous"
            )

        # cd 到工作区外、或 cd 到动态目录，会绕过后续所有路径检查。
        for match in _CD_RE.finditer(command):
            path = match.group(1).strip("'\"")
            if path.startswith(("$(", "`", "$")):
                return GateDecision(False, "动态 cd 到未知目录", "dangerous")
            if not self._inside(path):
                return GateDecision(
                    False, f"cd 到工作区外：{path}", "dangerous"
                )

        outside = _exec_outside(command)
        if outside and not self._inside(outside):
            return GateDecision(
                False, f"执行工作区外脚本：{outside}", "dangerous"
            )

        if _WRITE_HINT.search(command):
            # 原实现只检查绝对路径，`printf > ../outside.txt` 直接越过工作区。
            if re.search(r"\.\.[\\/]", command):
                return GateDecision(
                    False, "写操作指向工作区父目录", "dangerous"
                )
            for path in _ABS_PATH.findall(command):
                # 原实现会把 2>/dev/null 当成工作区外写入拦截，浪费模型步数。
                if path.startswith(_SAFE_DEVICES):
                    continue
                if not self._inside(path):
                    return GateDecision(
                        False, f"写操作指向工作区外：{path}", "dangerous"
                    )
        return GateDecision(True)

    def check_path(self, path: str) -> GateDecision:
        if not path:
            return GateDecision(False, "缺少路径", "dangerous")
        if not self._inside(path):
            return GateDecision(False, f"路径超出工作区：{path}", "dangerous")
        return GateDecision(True)

    def _inside(self, path: str) -> bool:
        path = _normalize(path)
        # Windows 上 /tmp/x 这类 Unix 绝对路径无法映射到工作区，按工作区外处理。
        if (
            os.name == "nt"
            and path.startswith("/")
            and not re.match(r"^/[A-Za-z]/", path)
        ):
            return False
        target = path if os.path.isabs(path) else os.path.join(self.cwd, path)
        target = os.path.realpath(target)
        try:
            return os.path.commonpath([self.cwd, target]) == self.cwd
        except ValueError:
            return False
