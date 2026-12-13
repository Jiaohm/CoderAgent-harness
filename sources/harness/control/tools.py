"""无状态 bash 工具。

为什么每次调用都开新进程、不维持持久 shell：
1) 命令之间没有隐藏状态，失败可归因；
2) 换 docker exec 即可沙箱化（mini-swe-agent 的做法）；
3) 超时可以直接杀掉整个进程组。
"""
from __future__ import annotations

import fnmatch
import locale
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from sources.harness.control.checkpoint import CheckpointError
from sources.harness.control.scope import ScopeDecision
from sources.harness.core.verify import is_write_command

# 原实现 8000：一次 `ls -la` 就把几千 token 灌进上下文，截断位置还随机。
# 现在压到 2000，并在截断处明确告诉模型怎么缩小范围。
MAX_OUTPUT = 2000


@dataclass
class ToolResult:
    ok: bool
    output: str
    exit_code: int
    latency_ms: int
    blocked: bool = False


WRITE_TOOLS = {"write", "append", "delete", "move"}
_MCP_WRITE_HINTS = (
    "write", "edit", "create", "delete", "move",
    "rename", "remove", "append", "copy", "mkdir", "rm",
)


def is_side_effecting_call(name: str, args: dict | None = None) -> bool:
    """任何会改变工作区的工具调用。审查者触发条件只认这个函数。"""
    args = args or {}
    if name in WRITE_TOOLS:
        return True
    if name == "bash":
        return is_write_command(str(args.get("command", "")))
    # 虽然审查者不传入 mcp，但执行者可能执行的工具名里可能带 mcp__
    if name.startswith("mcp__"):
        tool = name.split("__")[-1].lower()
        return any(hint in tool for hint in _MCP_WRITE_HINTS)
    return False


class BashTool:
    def __init__(self, cwd: str, timeout: int = 60):
        self.cwd = cwd
        self.timeout = timeout
        self.bash = _find_bash()
        # 找到 bash 不等于跑得起来：受限环境（沙箱、杀软）会拦 msys 的共享内存，
        # 一启动就 fatal error。先探一次，跑不起来就退回系统 shell。
        if self.bash and not _bash_works(self.bash, cwd):
            self.bash = None

    def run(self, command: str) -> ToolResult:
        start = time.perf_counter()
        # 原实现：_args 与 _use_shell 各自判断一次，且 shutil.which("bash")
        # 在 Windows 上会命中 System32\bash.exe（WSL 转发器），WSL 未装发行版时
        # 命令直接失败。现在只解析一次，并优先 Git Bash。
        args = self._args(command)
        try:
            # 取字节再自己解码：不同 shell 的输出编码不同（Git Bash 是 UTF-8，
            # cmd 是 ANSI 代码页 GBK），写死 encoding="utf-8" 会把中文变成 �。
            # 起新进程执行
            proc = subprocess.run(
                args,
                shell=not isinstance(args, list),
                cwd=self.cwd,
                capture_output=True,    # 它返回的是 bytes，所以下一行必须 _decode
                timeout=self.timeout,
            )
            ok = proc.returncode == 0
            # _decode 按「UTF-8 严格 → 本地代码页 → GBK → 替换符兜底」的顺序解码
            output = _decode(proc.stdout) + _decode(proc.stderr)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            ok, exit_code = False, -1
            output = f"[timeout after {self.timeout}s] {exc}"
        except Exception as exc:  # 启动失败也算工具失败，交给模型换方案
            ok, exit_code, output = False, -2, f"[exec error] {exc}"

        latency_ms = int((time.perf_counter() - start) * 1000)
        return ToolResult(
            ok=ok,
            output=_truncate(output),
            exit_code=exit_code,
            latency_ms=latency_ms,
        )

    def _args(self, command: str):
        # 原实现：直接用 shutil.which("bash")，Windows 会命中 WSL 转发器。
        # 现在先找 Git Bash，再退回非 System32 的 bash，最后退回 shell=True。
        if self.bash:
            return [self.bash, "-c", command]
        return command


_PROBED: dict[str, bool] = {}


def _bash_works(path: str, cwd: str | None = None) -> bool:
    key = os.path.abspath(path)
    if key in _PROBED:
        return _PROBED[key]
    try:
        proc = subprocess.run(
            [path, "-c", "exit 0"],
            cwd=cwd or os.getcwd(),
            capture_output=True,
            timeout=15,
        )
        _PROBED[key] = proc.returncode == 0
    except Exception:
        _PROBED[key] = False
    return _PROBED[key]


_GIT_BASH_CANDIDATES = (
    r"C:\Program Files\Git\bin\bash.exe",
    r"C:\Program Files (x86)\Git\bin\bash.exe",
)


def _find_bash() -> str | None:
    # 优先 Git Bash：它输出 UTF-8，且命令语义与 Linux 一致。
    # 原实现只认 Program Files 下两个固定路径，Git 装到非默认盘（如 D:\soft\Git）
    # 时找不到，于是退回 cmd.exe，命令输出按 GBK 编码被当成 UTF-8 解码，中文全成 �。
    env = os.environ.get("GIT_BASH")
    if env and os.path.isfile(env):
        return env
    if os.name != "nt":
        return shutil.which("bash")
    for path in _GIT_BASH_CANDIDATES:
        if os.path.isfile(path):
            return path
    derived = _bash_from_git()
    if derived:
        return derived
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    return None


def _bash_from_git() -> str | None:
    """从 PATH 里的 git.exe 反推 Git 安装目录，再定位其 bash.exe。"""
    git = shutil.which("git")
    if not git:
        return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(git)))
    for rel in ("bin", os.path.join("usr", "bin")):
        candidate = os.path.join(root, rel, "bash.exe")
        if os.path.isfile(candidate):
            return candidate
    return None


def _decode(raw: bytes | None) -> str:
    """先按 UTF-8 严格解码，失败再按本地 ANSI 代码页（中文 Windows 为 GBK）。

    反过来不行：GBK 解码几乎不会失败，会先把真正的 UTF-8 中文解成乱码。
    """
    if not raw:
        return ""
    candidates = ["utf-8", locale.getpreferredencoding(False), "gbk", "cp936"]
    tried: set[str] = set()
    for encoding in candidates:
        key = encoding.lower()
        if key in tried:
            continue
        tried.add(key)
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    omitted = len(text) - MAX_OUTPUT
    hint = (
        f"\n...[输出过长，已截断 {omitted} 字符。请缩小范围："
        f"ls <具体路径> / find . -name <名字> / grep -n <关键字>]...\n"
    )
    return f"{text[:half]}{hint}{text[-half:]}"


_SKIP_DIRS = {
    ".git",
    ".venv",
    ".venv-mem0",
    ".models",
    ".datasets",
    ".agent-data",
    ".idea",
    "node_modules",
    "__pycache__",
}


class FileTools:
    """结构化文件工具：输出有上限、路径受 Gate 约束，避免 ls -la 刷屏。"""

    def __init__(self, cwd: str, gate):
        self.cwd = cwd
        self.gate = gate

    def read(self, path: str, start: int = 1, end: int = 200) -> ToolResult:
        # 读也只能读当前工作目录下的
        decision = self.gate.check_path(path)
        if not decision.allowed:
            return _blocked("read", decision)
        target = self._abs(path)
        if not os.path.isfile(target):
            return _fail(f"文件不存在：{path}")
        try:
            with open(target, encoding="utf-8", errors="replace") as file:
                lines = file.readlines()
        except OSError as exc:
            return _fail(f"读取失败：{exc}")
        start = max(1, int(start))
        end = min(len(lines), max(start, int(end)))
        body = "".join(f"{i:>5}\t{lines[i - 1]}" for i in range(start, end + 1))
        return _ok(body)

    def write(self, path: str, content: str) -> ToolResult:
        decision = self.gate.check_path(path)
        if not decision.allowed:
            return _blocked("write", decision)
        target = self._abs(path)
        try:
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="\n") as file:
                file.write(content)
        except OSError as exc:
            return _fail(f"写入失败：{exc}")
        return _ok(f"已写入 {len(content)} 字符到 {path}")

    def append(self, path: str, content: str) -> ToolResult:
        decision = self.gate.check_path(path)
        if not decision.allowed:
            return _blocked("append", decision)
        target = Path(self._abs(path))
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8", newline="\n") as file:
                file.write(content)
        except OSError as exc:
            return _fail(f"追加失败：{exc}")
        return _ok(f"已追加 {len(content)} 字符到 {path}")

    def delete(self, path: str) -> ToolResult:
        decision = self.gate.check_path(path)
        if not decision.allowed:
            return _blocked("delete", decision)
        target = Path(self._abs(path))
        if not target.exists():
            return _fail(f"文件不存在：{path}")
        if target.is_dir():
            return _fail("delete 只删文件；目录请用 bash")
        try:
            target.unlink()
        except OSError as exc:
            return _fail(f"删除失败：{exc}")
        return _ok(f"已删除 {path}")

    def move(self, source: str, destination: str) -> ToolResult:
        for path in (source, destination):
            decision = self.gate.check_path(path)
            if not decision.allowed:
                return _blocked("move", decision)
        src = Path(self._abs(source))
        dst = Path(self._abs(destination))
        if not src.exists():
            return _fail(f"源文件不存在：{source}")
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        except OSError as exc:
            return _fail(f"移动失败：{exc}")
        return _ok(f"已移动 {source} -> {destination}")

    def list(self, path: str = ".", limit: int = 100) -> ToolResult:
        decision = self.gate.check_path(path)
        if not decision.allowed:
            return _blocked("list", decision)
        target = self._abs(path)
        if not os.path.isdir(target):
            return _fail(f"目录不存在：{path}")
        try:
            with os.scandir(target) as scanner:
                ordered = sorted(
                    scanner,
                    key=lambda item: (not item.is_dir(), item.name.lower()),
                )
        except OSError as exc:
            return _fail(f"列目录失败：{exc}")
        entries = []
        for entry in ordered[: int(limit)]:
            if entry.is_dir():
                entries.append(f"d {entry.name}/")
            else:
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = 0
                entries.append(f"f {entry.name} ({size}B)")
        return _ok("\n".join(entries) or "(空目录)")

    def search(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        limit: int = 50,
    ) -> ToolResult:
        decision = self.gate.check_path(path)
        if not decision.allowed:
            return _blocked("search", decision)
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return _fail(f"正则错误：{exc}")
        target = self._abs(path)
        hits = []
        for root, dirs, files in os.walk(target):
            dirs[:] = [name for name in dirs if name not in _SKIP_DIRS]
            for name in files:
                if glob and not fnmatch.fnmatch(name, glob):
                    continue
                full = os.path.join(root, name)
                try:
                    if os.path.getsize(full) > 1_000_000:
                        continue
                    with open(full, encoding="utf-8", errors="replace") as file:
                        for lineno, line in enumerate(file, 1):
                            if regex.search(line):
                                rel = os.path.relpath(full, self.cwd)
                                hits.append(
                                    f"{rel}:{lineno}: {line.strip()[:200]}"
                                )
                                if len(hits) >= int(limit):
                                    break
                except OSError:
                    continue
                if len(hits) >= int(limit):
                    break
            if len(hits) >= int(limit):
                break
        return _ok("\n".join(hits) or "(无命中)")

    def _abs(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.cwd, path)


def _ok(output: str) -> ToolResult:
    return ToolResult(True, _truncate(output), 0, 0)


def _fail(output: str) -> ToolResult:
    return ToolResult(False, output, 1, 0)


def _blocked(tool: str, decision) -> ToolResult:
    return ToolResult(
        False, f"[gate] {tool} 被拦截：{decision.reason}", -1, 0, True
    )


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class ToolRegistry:
    def __init__(
        self,
        bash: BashTool,
        files: FileTools,
        gate,
        skills=None,
        mcp=None,
        read_only: bool = False,
        scope=None,
        checkpoint=None,
        confirm=None,
    ):
        self.bash = bash
        self.files = files
        self.gate = gate
        self.skills = skills
        self.mcp = mcp
        self.read_only = read_only
        self.scope = scope
        self.checkpoint = checkpoint
        self.confirm = confirm

    def call(self, name: str, args: dict) -> ToolResult:
        # 按名字分发到七类实现，统一返回
        # ToolResult(ok, output, exit_code, latency_ms, blocked)
        start = time.perf_counter()
        args = args or {}
        # 审查者只读：所有 bash、所有 MCP 工具和副作用工具在进入 Gate 前就拒绝。
        # MCP 工具名不是可靠的权限信号（exec/run/apply_patch 都可能写文件），
        # 所以只读模式默认拒绝全部 mcp__，不靠名字黑名单。
        if self.read_only and (
            name == "bash"
            or name.startswith("mcp__")
            or is_side_effecting_call(name, args)
        ):
            return ToolResult(False, f"[read-only] {name} 被禁用", -1, 0, True)
        if self.scope:
            # 原实现只检查 delete/move，模型可用 bash mv/rm 绕过；这里一并检查。
            if name == "bash" and hasattr(self.scope, "decide_bash"):
                decision = self.scope.decide_bash(
                    str(args.get("command", ""))
                )
            elif hasattr(self.scope, "decide"):
                decision = self.scope.decide(name, args)
            else:
                allowed, reason = self.scope.check(name, args)
                decision = ScopeDecision(allowed, reason)
            if not decision.allowed:
                if decision.requires_confirmation and self.confirm:
                    if self.confirm(name, args, decision.reason):
                        pass
                    else:
                        return ToolResult(
                            False,
                            f"[scope] 用户拒绝：{decision.reason}",
                            -1,
                            0,
                            True,
                        )
                else:
                    return ToolResult(
                        False, f"[scope] {decision.reason}", -1, 0, True
                    )
        if self.checkpoint and name in (
            "delete", "move", "write", "append"
        ):
            try:
                self.checkpoint.prepare(name, args)
            except CheckpointError as exc:
                return ToolResult(
                    False, f"[checkpoint] {exc}", -1, 0, True
                )
        if name == "bash":
            command = str(args.get("command", ""))
            decision = self.gate.check_bash(command)
            if not decision.allowed:
                return ToolResult(
                    False, f"[gate] bash 被拦截：{decision.reason}", -1, 0, True
                )
            result = self.bash.run(command)
        elif name == "read":
            result = self.files.read(
                str(args.get("path", "")),
                _as_int(args.get("start", 1), 1),
                _as_int(args.get("end", 200), 200),
            )
        elif name == "write":
            result = self.files.write(
                str(args.get("path", "")), str(args.get("content", ""))
            )
        elif name == "append":
            result = self.files.append(
                str(args.get("path", "")), str(args.get("content", ""))
            )
        elif name == "delete":
            result = self.files.delete(str(args.get("path", "")))
        elif name == "move":
            result = self.files.move(
                str(args.get("source", "")),
                str(args.get("destination", "")),
            )
        elif name == "list":
            result = self.files.list(
                str(args.get("path", ".")), _as_int(args.get("limit", 100), 100)
            )
        elif name == "search":
            result = self.files.search(
                str(args.get("pattern", "")),
                str(args.get("path", ".")),
                args.get("glob"),
                _as_int(args.get("limit", 50), 50),
            )
        elif name == "skill":
            if not self.skills:
                result = ToolResult(False, "未配置 skill", 1, 0)
            else:
                result = ToolResult(
                    True, self.skills.load(str(args.get("name", ""))), 0, 0
                )
        elif name.startswith("mcp__") and self.mcp:
            result = self._call_mcp(name, args)
        else:
            result = ToolResult(
                False,
                f"未知工具：{name}。"
                "可用：bash / read / write / append / delete / move / "
                "list / search / skill",
                1,
                0,
            )
        if result.ok and self.scope:
            self.scope.record(name, args)
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        return result

    def _call_mcp(self, name: str, args: dict) -> ToolResult:
        spec = self.mcp.tools.get(name)
        if spec is None:
            return ToolResult(False, f"未知 MCP 工具：{name}", 1, 0)
        allowed, reason = self._check_mcp_paths(args)
        if not allowed:
            return ToolResult(
                False, f"[gate] {name} 被拦截：{reason}", -1, 0, True
            )
        try:
            return ToolResult(True, _truncate(spec["call"](args)), 0, 0)
        except Exception as exc:
            return ToolResult(False, f"MCP 调用失败：{exc}", 1, 0)

    def _check_mcp_paths(self, args: dict):
        # MCP 工具的参数名不统一：path / source / destination 都可能。
        # 只检查看起来是路径的键，content 这类正文不误判。
        markers = ("path", "file", "dir", "source", "dest", "target")
        for key, value in (args or {}).items():
            if not isinstance(value, str):
                continue
            if not any(marker in str(key).lower() for marker in markers):
                continue
            decision = self.gate.check_path(value)
            if not decision.allowed:
                return False, decision.reason
        return True, ""


def build_registry(
    cwd: str,
    timeout: int = 60,
    skills=None,
    mcp=None,
    read_only: bool = False,
    scope=None,
    checkpoint=None,
    confirm=None,
) -> ToolRegistry:
    from sources.harness.control.gate import Gate

    gate = Gate(cwd)
    return ToolRegistry(
        BashTool(cwd, timeout),
        FileTools(cwd, gate),
        gate,
        skills,
        mcp,
        read_only=read_only,
        scope=scope,
        checkpoint=checkpoint,
        confirm=confirm,
    )
