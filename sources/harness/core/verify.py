"""最小任务验收：区分"问答"和"需要操作环境"，并在 done 时校验确定结果。

原实现没有任务类型判断：
- 要么要求所有任务都有工具调用，纯对话会被卡死；
- 要么直接接受 done，模型可以空口说"已删除"而不执行。
这里用规则做最小区分，只校验能确定的目标，识别不出就放行。
"""
from __future__ import annotations

import json
import os
import re
import shlex
from typing import Optional, Tuple

# 只有"操作动词 + 操作对象"才判为执行类，避免"解释一下 git"被误判。
_ACTION_PATTERNS = (
    r"(删除|删掉|移除|清理).{0,20}(文件|目录|文件夹|\.[A-Za-z0-9]+)",
    r"(创建|新建|写入|写进|写到|放到|存入|保存|追加|生成).{0,40}(文件|目录|文件夹|脚本|路径|\.[A-Za-z0-9]+)",
    r"(修改|编辑|改成|改为|修复|修好|改正).{0,20}(文件|代码|配置|脚本|测试|错误)",
    r"(运行|执行|跑一下|跑一遍).{0,20}(测试|命令|脚本|程序|用例)",
    r"(安装|卸载|部署|启动|停止).{0,20}(依赖|包|服务|程序|环境)",
    r"(移动|复制|重命名|改名).{0,20}(文件|目录|文件夹)",
    r"(查找|搜索|定位).{0,20}(文件|目录|代码)",
    r"(查看|列出|显示).{0,10}(目录|文件列表|文件)",
)

# 原实现用 \w：Python 的 \w 默认包含中文，会把 "1111.md文件" 整体当成文件名，
# 导致验收找不到目标、误判为已删除。这里把路径字符限制为 ASCII。
_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/][^\s，。；;\"'文件目录]+"
    r"|[A-Za-z0-9_.\-]+[\\/][A-Za-z0-9_.\-/\\]+"
    r"|[A-Za-z0-9_\-]+\.[A-Za-z0-9]+)"
)

_DELETE_RE = re.compile(r"删除|删掉|移除|清理")
_CREATE_RE = re.compile(r"创建|新建|生成|写入")

# 纠错类输入（"你都没删除啊"）本身不含操作对象，
# 但显然在要求继续上一轮的动作，必须按执行类处理，不能直接回答。
_CORRECTION_RE = re.compile(
    r"没(有)?(删|写|创建|新建|生成|保存|成功|执行|完成|做)"
    r"|未(删除|写入|创建|完成)"
    r"|还在|仍然存在|不对|重来|再试一次|重新(删|写)|继续(删|写)"
)


_EXPLAIN_RE = re.compile(r"解释|说明|什么是|怎么|如何|为什么|介绍")
_WRITE_INTENT_RE = re.compile(
    r"写|追加|保存|修改|编辑|创建|新建|删除|移动|复制|重命名|生成"
    r"|修复|修好|改正"
)
# 原实现用 \b(...)\b 扫全文，"cat rm.txt" / "grep -rn rm src/" 里的参数
# 也会命中 rm/cp/touch，导致只读 bash 被当成写操作。现在只认命令位置
# （行首或 | ; & 之后），同时保留重定向识别。
_WRITE_CMD_RE = re.compile(
    r">>?\s*[^&\s]"
    r"|(?:^|[|;&]\s*)(?:sudo\s+)?"
    r"(tee|sed\s+-i|cp|mv|rm|touch|mkdir|dd|truncate)\b"
)


# 能力询问（"你可以查找工作区外的文件吗"）不是执行指令；
# 但带"帮我/请"的仍然是请求，要执行。
_CAPABILITY_RE = re.compile(
    r"(你可以|你能|能否|是否支持|支持吗|可以吗|行不行|会不会"
    r"|能搜|能查|能访问|能联网|能不能)"
)
# "你能把文件删了吗"是请求，不是能力询问。
_REQUEST_RE = re.compile(
    r"帮我|给我|麻烦|请|执行|去做|写入|删除|创建|运行"
    r"|修复|修好|改正"
    r"|把.{0,10}(删|写|改|移|复制|创建)"
)


def is_capability_question(task: str) -> bool:
    return bool(_CAPABILITY_RE.search(task)) and not bool(
        _REQUEST_RE.search(task)
    )


def needs_action(task: str) -> bool:
    if is_capability_question(task):
        return False
    if _EXPLAIN_RE.search(task):
        return False
    if _CORRECTION_RE.search(task):
        return True
    # 明确的请求（"帮我/请/把文件删了"）即使没套用固定句式，也按执行处理。
    if _REQUEST_RE.search(task):
        return True
    return any(re.search(pattern, task) for pattern in _ACTION_PATTERNS)


def needs_write(task: str) -> bool:
    """任务是否要求产生副作用。解释类问题即使含"写"字也不算。"""
    if is_capability_question(task):
        return False
    if _EXPLAIN_RE.search(task):
        return False
    return bool(_WRITE_INTENT_RE.search(task))


def is_write_command(command: str) -> bool:
    """bash 命令是否真的会改文件：重定向或写类命令。"""
    return bool(_WRITE_CMD_RE.search(command))


def extract_path(task: str) -> Optional[str]:
    match = _PATH_RE.search(task)
    return match.group(1).rstrip("的") if match else None


def extract_paths(task: str) -> set[str]:
    """任务文本里出现的所有路径，用于删除/移动范围判断。"""
    return {path.rstrip("的") for path in _PATH_RE.findall(task)}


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


def _targets(cwd: str, path: str) -> list[str]:
    """把任务里的路径展开为候选绝对路径。

    原实现只查 cwd 根：任务写"删除 1111.md"、文件实际在 testagent/1111.md 时，
    根目录不存在就误判为已删除。现在只给文件名时在整个工作区查找。
    """
    if os.path.isabs(path):
        return [path]
    if any(sep in path for sep in ("/", "\\")):
        return [os.path.join(cwd, path)]
    hits: list[str] = []
    for root, dirs, files in os.walk(cwd):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        if path in files:
            hits.append(os.path.join(root, path))
    return hits or [os.path.join(cwd, path)]


def _deleted_something(state) -> bool:
    """任务没写路径时，用成功的 delete / bash rm 步骤作为已确认删除的证据。"""
    for step in getattr(state, "steps", []):
        if not getattr(step, "ok", False):
            continue
        action = getattr(step, "action", "")
        name, _, payload = action.partition(" ")
        if name == "delete":
            return True
        if name != "bash":
            continue
        try:
            args = json.loads(payload)
            command = str(args.get("command", ""))
            for segment in re.split(r"&&|\|\||[;|]", command):
                parts = shlex.split(segment, posix=True)
                while parts and (
                    parts[0] == "sudo"
                    or ("=" in parts[0] and not parts[0].startswith("-"))
                ):
                    parts = parts[1:]
                if parts and os.path.basename(parts[0]) == "rm":
                    if any(
                        not item.startswith("-") for item in parts[1:]
                    ):
                        return True
        except (ValueError, json.JSONDecodeError):
            continue
    return False


def _moved_away(state, targets: list[str]) -> Optional[str]:
    """检查本任务是否把目标 move/mv 到了另一个仍存在的路径。"""
    target_set = {
        os.path.normcase(os.path.realpath(target)) for target in targets
    }

    def absolute(path: str) -> str:
        return (
            path
            if os.path.isabs(path)
            else os.path.join(state.cwd, path)
        )

    for step in getattr(state, "steps", []):
        action = getattr(step, "action", "")
        name, _, payload = action.partition(" ")
        try:
            args = json.loads(payload)
        except Exception:
            continue
        pairs = []
        if name == "move":
            pairs.append(
                (args.get("source", ""), args.get("destination", ""))
            )
        elif name == "bash":
            command = str(args.get("command", ""))
            try:
                for segment in re.split(r"&&|\|\||[;|]", command):
                    parts = shlex.split(segment, posix=True)
                    while parts and (
                        parts[0] == "sudo"
                        or ("=" in parts[0] and not parts[0].startswith("-"))
                    ):
                        parts = parts[1:]
                    if parts and os.path.basename(parts[0]) == "mv":
                        values = [
                            item
                            for item in parts[1:]
                            if not item.startswith("-")
                        ]
                        if len(values) >= 2:
                            pairs.extend(
                                (source, values[-1])
                                for source in values[:-1]
                            )
            except ValueError:
                continue
        for source, destination in pairs:
            if not source or not destination:
                continue
            src = os.path.normcase(os.path.realpath(absolute(source)))
            dst = absolute(destination)
            if src in target_set and os.path.exists(dst):
                return dst
    return None


def verify_done(state, task: str) -> Tuple[bool, str]:
    """返回 (是否通过, 原因)。只校验能确定的目标，避免误杀。
    防止模型说“已删”但没删
    防止模型说“已创建”但没创建
    """
    path = extract_path(task)
    if not path:
        # 删除意图但没有明确路径：只有成功的删除步骤（含人工确认后的
        # delete / bash rm）才能作为证据，否则不能直接放行。
        if _DELETE_RE.search(task):
            if _deleted_something(state):
                return True, ""
            return False, "任务未指明要删除的具体文件，无法确认删除"
        return True, ""
    targets = _targets(state.cwd, path)
    if _DELETE_RE.search(task):
        alive = [target for target in targets if os.path.exists(target)]
        if alive:
            return False, f"目标仍然存在：{alive[0]}"
        moved = _moved_away(state, targets)
        if moved:
            return False, f"目标被移动/重命名，未真正删除：{moved}"
    if _CREATE_RE.search(task):
        if not any(os.path.exists(target) for target in targets):
            return False, f"目标不存在：{targets[0]}"
    return True, ""
