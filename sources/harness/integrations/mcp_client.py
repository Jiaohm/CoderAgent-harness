"""最小 MCP client（D4）。

为什么自实现而不是用 mcp SDK：
- SDK 的依赖链会牵动 cryptography/opentelemetry，当前环境安装受阻；
- MCP stdio 传输就是 newline-delimited JSON-RPC 2.0，协议本身很小；
- 自己实现能把 initialize / tools/list / tools/call 讲清楚。

只实现 client 需要的四个方法，不做 resources/prompts/sampling。
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import threading
import time


class MCPError(Exception):
    pass


class MCPClient:
    def __init__(self, command: list[str], cwd: str | None = None, timeout: int = 30):
        self.timeout = timeout
        command = _prepare_command(command)
        self.proc = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._queue: queue.Queue = queue.Queue()
        self._id = 0
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self.server_info = {}
        self._initialize()

    def _read_loop(self) -> None:
        for line in self.proc.stdout:
            self._queue.put(line)

    def _send(self, method: str, params=None, notify: bool = False):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if notify:
            self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            return None
        self._id += 1
        message["id"] = self._id
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + self.timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise MCPError(f"MCP 响应超时：{method}")
            try:
                line = self._queue.get(timeout=remaining)
            except queue.Empty:
                raise MCPError(f"MCP 响应超时：{method}")
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("id") != self._id:
                continue
            if "error" in data:
                raise MCPError(str(data["error"]))
            return data.get("result", {})

    def _initialize(self) -> None:
        result = self._send(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "harness", "version": "0.1"},
            },
        )
        self.server_info = result.get("serverInfo", {})
        self._send("notifications/initialized", notify=True)

    def list_tools(self) -> list[dict]:
        return self._send("tools/list", {}).get("tools", [])

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self._send(
            "tools/call", {"name": name, "arguments": arguments}
        )
        texts = [
            item.get("text", "")
            for item in result.get("content", [])
            if item.get("type") == "text"
        ]
        output = "\n".join(texts) or json.dumps(result, ensure_ascii=False)
        if result.get("isError"):
            raise MCPError(output)
        return output

    def close(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class MCPBundle:
    """把若干 MCP server 的工具聚合成 ToolRegistry 可调用的形式。"""

    def __init__(self):
        self.clients: list[MCPClient] = []
        self.tools: dict[str, dict] = {}
        # 新增：延迟启动。原实现 load 时就 spawn 所有 server + 握手（实测 3.8s/次），
        # 现在启动只读磁盘上的工具表缓存（毫秒级）；进程在第一次真正调用
        # 该 server 的工具时才 spawn，prompt 里的工具清单不受影响。
        self._specs: dict[str, dict] = {}
        self._clients: dict[str, MCPClient] = {}

    def add_server(self, server_name: str, client: MCPClient) -> None:
        # 保留原接口（立即启动 + 列工具），供测试/其他调用方使用。
        self.clients.append(client)
        for tool in client.list_tools():
            self._add_tool(server_name, tool)

    def register_server(
        self,
        server_name: str,
        command: list[str],
        cwd: str | None,
        timeout: int,
        cache_path: str,
    ) -> None:
        """新增：登记 server。有有效缓存则不 spawn，只装载工具表；
        无缓存（首次运行或 mcp.json 变更）才启动并回写缓存。"""
        self._specs[server_name] = {
            "command": command, "cwd": cwd, "timeout": timeout,
        }
        cached = _load_tool_cache(cache_path)
        if cached is not None:
            for tool in cached:
                self._add_tool(server_name, tool)
            return
        client = self._ensure_client(server_name)
        tools = client.list_tools()
        _write_tool_cache(cache_path, tools)
        for tool in tools:
            self._add_tool(server_name, tool)

    def _add_tool(self, server_name: str, tool: dict) -> None:
        name = f"mcp__{server_name}__{tool.get('name', '')}"
        self.tools[name] = {
            "description": tool.get("description", ""),
            "schema": tool.get("inputSchema", {}),
            # call 里按 server 名取 client：缓存命中时此时尚未 spawn。
            "call": lambda args, n=tool.get("name", ""), s=server_name: (
                self._ensure_client(s).call_tool(n, args)
            ),
        }

    def _ensure_client(self, server_name: str) -> MCPClient:
        client = self._clients.get(server_name)
        if client is None:
            spec = self._specs[server_name]
            client = MCPClient(
                spec["command"], cwd=spec["cwd"], timeout=spec["timeout"]
            )
            self._clients[server_name] = client
            self.clients.append(client)
        return client

    def prompt(self) -> str:
        """只给工具名、参数名和一行描述，避免把 16 个长描述全灌进 prompt。"""
        if not self.tools:
            return ""
        lines = []
        for name, spec in sorted(self.tools.items()):
            description = (spec.get("description") or "").strip()
            first_line = description.splitlines()[0][:80] if description else ""
            properties = spec.get("schema", {}).get("properties", {})
            params = ", ".join(properties.keys()) if properties else ""
            lines.append(f"- {name}({params}): {first_line}")
        return "\n".join(lines)

    def close(self) -> None:
        for client in self.clients:
            client.close()


def _prepare_command(command: list[str]) -> list[str]:
    """Windows 下 npx 是 .cmd，Popen 需要先解析再包一层 cmd /c。"""
    command = list(command)
    resolved = shutil.which(command[0])
    if resolved:
        command[0] = resolved
    if os.name == "nt" and command[0].lower().endswith((".cmd", ".bat")):
        command = ["cmd", "/c", *command]
    return command


CACHE_VERSION = 1


def _tool_cache_path(server_name: str, command: list[str], cwd: str) -> str:
    """缓存键 = server 名 + 启动命令 + cwd；mcp.json 变更会自动换路径。"""
    key = json.dumps(
        {"v": CACHE_VERSION, "command": command, "cwd": cwd},
        ensure_ascii=False, sort_keys=True,
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return os.path.join(
        ".agent-data", "mcp_cache", f"{server_name}-{digest}.json"
    )


def _load_tool_cache(path: str) -> list[dict] | None:
    """读工具表缓存；缺失/损坏/版本不符都返回 None（退化为启动握手）。"""
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        if data.get("version") != CACHE_VERSION:
            return None
        tools = data.get("tools")
        return tools if isinstance(tools, list) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_tool_cache(path: str, tools: list[dict]) -> None:
    """写缓存失败不影响主流程（下次仍然启动握手）。"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                {"version": CACHE_VERSION, "tools": tools},
                file, ensure_ascii=False,
            )
    except OSError:
        pass


def load_mcp_servers(config_path: str, cwd: str, timeout: int = 90):
    """读取 mcp.json 登记所有 server；文件不存在返回 None。

    原实现：启动即 spawn 每个 server 并 list_tools（每次约 3.8s）。
    新实现：有工具表缓存时零启动开销，进程延迟到第一次工具调用；
    prompt() 里的 MCP 工具清单仍然完整（来自缓存）。
    """
    if not os.path.exists(config_path):
        return None
    with open(config_path, encoding="utf-8") as file:
        data = json.load(file)
    bundle = MCPBundle()
    for name, spec in data.get("servers", {}).items():
        command = [
            str(part).replace("$CWD", cwd) for part in spec.get("command", [])
        ]
        if not command:
            continue
        bundle.register_server(
            name,
            command,
            cwd,
            spec.get("timeout", timeout),
            _tool_cache_path(name, command, cwd),
        )
    return bundle
