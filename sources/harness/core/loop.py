"""D1 线性历史 bash agent loop。

流程：模型输出 bash 块 -> 执行 -> 结果作为 observation 追加 -> 继续。
工具失败不抛异常，而是写进 observation 让模型自己换方案。

原实现只有 bash 和 done 两种动作：
- 纯对话也必须先调工具，否则无法结束；
- done 不做任何校验，模型可以空口说"已删除"。
现在增加 answer 通道，并在 done 时检查执行证据与确定结果。
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import List

from sources.harness.core.context import ContextManager, ContextOverflow
from sources.harness.core.llm import LLM
from sources.harness.memory.service import EXTRACT_KINDS
from sources.harness.core.models import Step, TaskState
from sources.harness.control.tools import ToolRegistry
from sources.harness.session.console import (
    Spinner,
    print_markdown,
    render_finish,
    render_tool_call,
    style,
)
from sources.harness.core.verify import (
    is_capability_question,
    is_write_command,
    needs_action,
    needs_write,
    verify_done,
)

SYSTEM_PROMPT = """你是终端 Agent，工作目录是当前目录。按任务类型选择输出：

A. 纯问答 / 解释 / 能力询问/ 建议：直接用自然语言回答，不要执行命令。
B. 读写文件、搜索、列目录：优先用 tool 块（JSON），输出比 bash 更短：
```tool
{"tool": "read", "args": {"path": "sources/harness/loop.py", "start": 1, "end": 60}}
```
可用工具：read（path,start,end）/ write（path,content）/ append（path,content）/ delete（path）/ move（source,destination）/ list（path,limit）/ search（pattern,path,glob,limit）/ skill（name）。
C. 需要管道、编译、跑测试或复杂命令：直接输出 bash 代码块（不要写成 tool 调用）：
```bash
pytest tests/ -q
```
完成后输出：
```done
用一两句话说明完成了什么
```

规则：
- 只完成当前任务；历史消息只用于理解指代，不要执行历史里的任务
- 能力询问直接回答，不要执行
- 需要操作的任务，第一次回复就必须是 bash 或 tool，不要先用 done 声明完成
- 先定位再操作：不知道文件在哪，用 search 或 list 指定路径，不要无参数 ls -la
- 命令失败时读 stderr 并换方案，不要重复同一条命令
- 只有成功执行过命令之后，才能输出 done
- 纯问答不要假装执行
- 回答用标准 Markdown：标题、列表、表格都要分行书写；表格每行以 | 开头和结尾，不要挤成一段
- 任务明确要求使用 MCP 工具时，必须调用 mcp__ 前缀的工具，不要用 bash 替代
- 不要删除或修改与当前任务无关的文件；其他进程/终端的改动一律不动
- 危险命令（rm -rf /、git push --force、sudo）会被 Gate 拦截
"""

EXTRACT_PROMPT = """从任务与结果中提取可长期复用的事实，最多 3 条。
只输出 JSON，不要解释：
{"memories": [{"kind": "identity|preference|constraint|project_fact|goal|event",
 "key": "短标识", "value": "一句话事实",
 "operation": "ADD|UPDATE|DELETE|NOOP", "confidence": 0.0-1.0}]}
分类：
- identity：年级、专业、城市、职业等稳定身份（如"研二计算机"）
- preference：回答语言、风格、习惯偏好
- constraint：不能做什么（禁区、限制）
- project_fact：项目约定、命令、配置
- goal：目标、计划、截止时间
- event：临时事件（默认 7 天过期）
operation：新事实用 ADD；修正已有用 UPDATE；用户撤销用 DELETE；无需记忆用 NOOP。
规则：
- 如果给出"已有记忆"，语义重复时用 UPDATE 并复用已有 key，不要新增同义 key
- 只有全新事实才用 ADD
- 只写有明确依据的事实，不要推测
- 不含密钥、密码、证件、手机号、住址、绝对路径
- confidence < 0.6 不要输出
- 没有值得记的就输出 {"memories": []}
"""

SUMMARIZE_THRESHOLD = 10
SUMMARIZE_PROMPT = """把下面的会话压缩成不超过 200 字的事实摘要。
保留：任务目标、关键结论、用户偏好、未完成事项。不要编造，不要评价。
"""

BASH_RE = re.compile(r"```(?:bash|sh)\s*\n(.*?)```", re.S)
TOOL_RE = re.compile(r"```tool\s*\n(.*?)```", re.S)
DONE_RE = re.compile(r"```done\s*\n(.*?)```", re.S)
ANSWER_RE = re.compile(r"```answer\s*\n(.*?)```", re.S)


_DSML_INVOKE_RE = re.compile(r'invoke\s+name="([^"]+)"')
_DSML_PARAM_RE = re.compile(
    r'parameter\s+name="([^"]+)"[^>]*>(.*?)</', re.S
)


def _coerce_param(key: str, value: str):
    if key in ("start", "end", "limit", "top_k"):
        try:
            return int(value)
        except ValueError:
            return value
    return value


def _first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text[:4000]):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _parse_dsml_actions(text: str) -> list[str]:
    """解析 DeepSeek 的 XML 风格 DSML，支持一次多个调用。

    形态一：<invoke name="read"><parameter name="path">...  单个工具
    形态二：<invoke name="tool"><parameter name="args">{json}</> 多个 args
            + <parameter name="tool">list</>  批量工具调用
    """
    invokes = list(_DSML_INVOKE_RE.finditer(text))
    actions: list[str] = []
    for position, invoke in enumerate(invokes):
        name = invoke.group(1).strip()
        start = invoke.end()
        end = (
            invokes[position + 1].start()
            if position + 1 < len(invokes)
            else len(text)
        )
        block = text[start:end]
        params = {}
        arg_values = []
        for match in _DSML_PARAM_RE.finditer(block):
            key = match.group(1).strip()
            value = match.group(2).strip()
            if key == "args":
                arg_values.append(value)
            else:
                params[key] = _coerce_param(key, value)

        if name in {"tool", "invoke", "calls"}:
            tool_name = params.get("tool")
            if not tool_name:
                continue
            for raw in arg_values:
                try:
                    args = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(args, dict):
                    actions.append(
                        json.dumps(
                            {"tool": tool_name, "args": args},
                            ensure_ascii=False,
                        )
                    )
        elif params:
            actions.append(
                json.dumps({"tool": name, "args": params}, ensure_ascii=False)
            )
        else:
            # 裸 JSON 参数：<invoke name="move">{"source": ...}
            obj = _first_json_object(block)
            if obj:
                actions.append(
                    json.dumps(
                        {"tool": name, "args": obj}, ensure_ascii=False
                    )
                )
    return actions


def _all_embedded_tools(text: str) -> list[str]:
    """提取文本中所有带 tool/args 的 JSON 对象。"""
    decoder = json.JSONDecoder()
    actions = []
    index = 0
    limit = min(len(text), 8000)
    while index < limit:
        position = text.find("{", index)
        if position < 0:
            break
        try:
            obj, end = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            index = position + 1
            continue
        if (
            isinstance(obj, dict)
            and ("tool" in obj or "name" in obj)
            and isinstance(obj.get("args"), dict)
        ):
            actions.append(json.dumps(obj, ensure_ascii=False))
        index = position + max(1, end)
    return actions


_CODE_BLOCK_RE = re.compile(r"```[a-zA-Z]*\s*\n.*?```", re.S)
_DSML_RESIDUE_RE = re.compile(
    r"invoke\s+name=|DSML|parameter\s+name=", re.I
)


def readable_result(reply_text: str, fallback: str) -> str:
    """模型常把表格/正文写在 done 块外，块内只留一句"完成"。

    原实现只取块内文字，正文丢失；这里优先取代码块外的可读文本，
    有 DSML 残渣时退回块内文字。
    """
    cleaned = _CODE_BLOCK_RE.sub("", reply_text).strip()
    if not cleaned or _DSML_RESIDUE_RE.search(cleaned):
        return fallback
    return cleaned if len(cleaned) > len(fallback) else fallback


def _is_context_warning(text: str) -> bool:
    """模型在上下文接近上限时会模仿系统提示，直接输出警告文本。"""
    lowered = text.lower()
    return "<system_warning>" in lowered or "context is low" in lowered


def _embedded_tool_json(text: str) -> str | None:
    """从任意文本里提取第一个带 tool/args 的 JSON 对象。

    原实现只认 ```tool 代码块。DeepSeek 会输出自己的 DSML 标记
    （<｜DSML｜ invoke ...> 包裹 JSON），整段被当纯文本走 answer 通道，
    看起来"模型只会说不会做"。这里退一步：不管外包装，只认 JSON 结构。
    """
    decoder = json.JSONDecoder()
    for index, char in enumerate(text[:4000]):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if (
            isinstance(obj, dict)
            and ("tool" in obj or "name" in obj)
            and isinstance(obj.get("args"), dict)
        ):
            return json.dumps(obj, ensure_ascii=False)
    return None


def parse_actions(text: str) -> list[tuple[str, str]]:
    """返回动作列表；kind ∈ {done, tool, bash, answer}。
    原实现只取第一个动作。模型经常一次输出多个 tool 块或 DSML 批量调用，
    只执行第一个会让它以为全部完成，然后重复探索。
    """
    # 原实现先找 done：模型同时输出 "```bash ... ``` + ```done ... ```" 时，
    # 命令被整段丢弃，文件从没被删/写过。现在工具块优先，done 留到下一轮。
    tools = [match.group(1).strip() for match in TOOL_RE.finditer(text)]
    bashes = [match.group(1).strip() for match in BASH_RE.finditer(text)]
    if tools or bashes:
        return [("tool", tool) for tool in tools] + [
            ("bash", bash) for bash in bashes
        ]
    done = DONE_RE.search(text)
    if done:
        return [("done", done.group(1).strip())]
    answer = ANSWER_RE.search(text)
    if answer:
        return [("answer", answer.group(1).strip())]
    embedded = _all_embedded_tools(text)
    if embedded:
        return [("tool", item) for item in embedded]
    dsml = _parse_dsml_actions(text)
    if dsml:
        return [("tool", item) for item in dsml]
    return [("answer", text.strip())]


def parse_action(text: str) -> tuple[str, str]:
    """兼容旧调用：返回第一个动作。"""
    return parse_actions(text)[0]


class AgentLoop:
    def __init__(
        self,
        llm: LLM,
        registry: ToolRegistry,
        trace,
        max_steps: int = 12,
        max_tokens: int = 60000,
        context_window: int = 60000,
        verbose: bool = False,
        observe: bool = False,
        session=None,
        context=None,
        skills=None,
        mcp=None,
        memory=None,
        memory_extract: bool = True,
        display: bool = False,
    ):
        self.llm = llm
        self.registry = registry
        self.trace = trace
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.verbose = verbose
        self.display = display
        self._started = 0.0
        self.observe = observe
        self.session = session
        # 成本预算（max_tokens）与上下文窗口（context_window）是两回事：
        # 前者限制累计 API 花费，后者决定何时压缩；混用会让小预算任务误触发压缩。
        self.context = context or ContextManager(llm, context_window)
        self.skills = skills
        self.mcp = mcp
        self.memory = memory
        self.memory_extract = memory_extract

    def run(self, state: TaskState) -> TaskState:
        state.max_steps = self.max_steps
        state.max_tokens = self.max_tokens
        self._started = time.perf_counter()
        self._empty_streak = 0
        # 能力询问（"你能…吗"）只回答，不执行；否则模型会把它当成任务去跑命令。
        capability_only = is_capability_question(state.task)
        # 原实现每个任务完全独立：用户说"你都没删除啊"时模型看不到上一轮做了什么。
        # D3：会话记忆由 SessionStore 提供；prior_context 仅作兼容保留。
        user_content = state.task
        if state.prior_context:
            user_content = (
                f"[上一轮上下文]\n{state.prior_context}\n\n[当前任务]\n{state.task}"
            )

        history: List[dict] = []
        if self.session:
            # 首次任务写 session_start（记 cwd）
            if not self.session.cwd():
                self.session.append(
                    "system", "", kind="session_start", cwd=state.cwd
                )
            # cwd 不一致时提示
            recorded = self.session.cwd()
            if recorded and os.path.abspath(recorded) != os.path.abspath(
                state.cwd
            ):
                user_content = (
                    f"[注意] 会话记录的工作目录是 {recorded}，"
                    f"当前是 {state.cwd}；历史仅作参考。\n\n{user_content}"
                )
            # 最近 60 条 message/summary
            # 能力询问独立回答：把历史里的旧任务塞进来只会把模型带偏
            if not is_capability_question(state.task):
                # 更早的内容看摘要，最近 2 轮看原文。但也仅限于当前会话！
                history = self.session.summaries() + self.session.recent_messages(
                    max_tasks=2
                )
            self.session.append(
                "user", user_content, task_id=state.task_id
            )

        # Skill 渐进加载：只注入 name + description，正文等模型调用时再读。
        system_prompt = SYSTEM_PROMPT
        if self.skills:
            table = self.skills.prompt()
            if table:
                system_prompt += (
                    "\n\n可用 skill（需要时用 tool skill 加载全文）：\n" + table
                )
        if self.mcp:
            table = self.mcp.prompt()
            if table:
                system_prompt += (
                    "\n\n可用 MCP 工具（调用时用全名，参数按 schema）：\n" + table
                )
        # 长期记忆；能力询问只需要回答，跳过检索，避免首次加载向量模型卡住。
        if self.memory and not capability_only:
            try:
                if self.display:
                    with Spinner("Thinking"):
                        items = self.memory.retrieve(state.task, top_k=3)
                else:
                    items = self.memory.retrieve(state.task, top_k=3)
                # 不超过300字符
                block = self.memory.format(items)
            except Exception:
                block = ""
            if block:
                system_prompt += f"\n\n[已知记忆]\n{block}"

        messages: List[dict] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_content},
        ]
        self.trace.write("task_started", {"task": state.task, "cwd": state.cwd})

        for index in range(self.max_steps):
            if state.tokens >= self.max_tokens:
                self._closing_answer(
                    messages, state, f"已达到 token 预算 {self.max_tokens}"
                )
                return self._finish(state, "failed", "token_budget_exceeded")

            # D3：调用模型前先压缩，避免长任务把上下文撑爆。
            # 三级压缩：剪枝 → LLM 摘要 → 强制截断；写
            try:
                messages, summary = self.context.maybe_compress(messages, state)
            except ContextOverflow:
                return self._finish(state, "failed", "context_overflow")
            # 这就是 SessionStore.summaries() 里筛 kind == "summary" 的来源，闭环成立：
            # 本次压缩 → 写入 session 日志 → 下次任务构建历史时作为远期上下文读出。
            if summary and self.session:
                self.session.append(
                    "user", summary, task_id=state.task_id, kind="summary"
                )
                self.trace.write(
                    "context_compressed", {"summary": summary[:500]}
                )

            reply = self.llm.complete(messages)  # 模型回复
            state.tokens += reply.tokens
            if reply.prompt_tokens:
                state.last_prompt_tokens = reply.prompt_tokens
            if self.session:
                self.session.append(
                    "assistant", reply.text, task_id=state.task_id
                )

            # 上下文警告不是有效回答：强制压缩后要求收尾，不能写进 result。
            if _is_context_warning(reply.text):
                try:
                    messages, summary = self.context.maybe_compress(
                        messages, state, force=True
                    )
                except ContextOverflow:
                    return self._finish(state, "failed", "context_overflow")
                if summary and self.session:
                    self.session.append(
                        "user", summary, task_id=state.task_id, kind="summary"
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "上下文接近上限。请不再调用工具，"
                            "直接用一两句话总结当前结论。"
                        ),
                    }
                )
                self._notice("  [上下文警告，强制压缩]")
                # 中断当前轮，要求重新描述
                continue

            # done/tool/bash/answer（模型可能一次给出多个工具调用）
            actions = parse_actions(reply.text)
            kind, content = actions[0]
            self.trace.write(
                "llm_reply",
                {
                    "index": index,
                    "kind": kind,
                    "text": reply.text[:1000],
                    "total_tokens": reply.tokens,
                    "prompt_tokens": reply.prompt_tokens,
                },
            )
            self._say(f"\n[step {index + 1}/{self.max_steps}] 模型 -> {kind}")
            """
            observe 模式直接结束；需要写入但没有写操作 → 拒绝；没有任何成功步骤 →
             拒绝（连续 2 次话术升级）；verify_done 不过 → 拒绝；全过 → done/model_done
            """
            # 能力询问只回答问题：模型若试图执行，回灌而不是真的跑命令。
            if capability_only:
                if kind in ("tool", "bash"):
                    observation = (
                        "这是能力询问，请直接用一两句话回答能不能做，"
                        "不要执行命令、调用工具或输出 done。"
                    )
                    self.trace.write(
                        "capability_blocked",
                        {"index": index, "kind": kind},
                    )
                    messages.append(
                        {"role": "assistant", "content": reply.text}
                    )
                    messages.append(
                        {"role": "user", "content": observation}
                    )
                    if self.session:
                        self.session.append(
                            "user", observation, task_id=state.task_id
                        )
                    continue
                if kind == "done":
                    state.result = readable_result(reply.text, content)
                    return self._finish(state, "done", "capability_answer")

            if kind == "done":
                # observe 模式本来就不执行，不能按"必须有证据"处理。
                # 明确标注本次未执行，正常结束，避免干跑被卡成 failed。
                if self.observe:
                    state.result = (
                        f"{readable_result(reply.text, content)}\n"
                        "[observe] 本次未执行任何实际操作"
                    )
                    return self._finish(state, "done", "observe_done")

                # 原实现直接接受 done，模型可以一步不跑就宣布完成。
                # 现在要求：需要写的任务真的有写操作，且有成功执行，最后过验收。
                if needs_write(state.task) and not state.wrote:
                    observation = (
                        "这个任务需要修改文件，但你还没有执行任何写操作。"
                        "read / list / search 不算写入；"
                        "请用 write 工具或带重定向的 bash 命令完成后再结束。"
                    )
                    self.trace.write(
                        "done_rejected", {"index": index, "reason": "no_write"}
                    )
                    self._notice("  [没有写操作，拒绝完成]")
                elif not any(step.ok for step in state.steps): # 保证至少成功执行过一次
                    self._empty_streak += 1
                    if self._empty_streak >= 2:
                        observation = (
                            "已连续多次空口完成。停止输出 done，"
                            "立即输出一个 bash 代码块或 tool 调用；"
                            "如果确实无法执行，请说明缺少什么。"
                        )
                    else:
                        observation = (
                            "你还没有成功执行任何命令，不能声称完成。"
                            "若这是纯问答，请直接回答；否则请先执行并验证。"
                        )
                    self.trace.write(
                        "done_rejected",
                        {
                            "index": index,
                            "reason": "no_evidence",
                            "streak": self._empty_streak,
                        },
                    )
                    self._notice(f"  [空口完成被拒绝 x{self._empty_streak}]")
                else:
                    passed, reason = verify_done(state, state.task)
                    if passed:
                        state.result = readable_result(reply.text, content)
                        return self._finish(state, "done", "model_done")
                    observation = f"验收未通过：{reason}。请继续处理后再结束。"
                    self.trace.write(
                        "done_rejected", {"index": index, "reason": reason}
                    )
                    self._notice(f"  [验收未通过] {reason}")

            elif kind == "answer":
                # 原实现只检查"有没有成功步骤"，模型 list 一次就能用 answer 逃避写入。
                # 现在先检查写意图，再检查执行意图。
                if needs_write(state.task) and not state.wrote:
                    observation = (
                        "这个任务需要修改文件，但你还没有执行任何写操作。"
                        "read / list / search 不算写入；"
                        "请用 write 工具或带重定向的 bash 命令完成后再结束。"
                    )
                    self.trace.write(
                        "answer_rejected",
                        {"index": index, "reason": "no_write"},
                    )
                    self._notice("  [没有写操作，拒绝回答]")
                elif needs_action(state.task) and not any(
                    step.ok for step in state.steps
                ):
                    observation = (
                        "这个任务需要实际操作环境。"
                        "请输出 bash 命令执行，或说明为什么无法执行。"
                    )
                    self.trace.write(
                        "answer_rejected",
                        {"index": index, "reason": "action_required"},
                    )
                    self._notice("  [执行类任务不接受纯回答]")
                else:
                    state.result = readable_result(reply.text, content)
                    return self._finish(state, "done", "answer")

            else:  # tool / bash，可能多个
                observations = [
                    self._execute_action(
                        index, action_kind, action_content, state
                    )
                    for action_kind, action_content in actions
                    if action_kind in ("tool", "bash")
                ]
                observation = "\n\n".join(observations) or "(无动作)"

            messages.append({"role": "assistant", "content": reply.text})
            messages.append({"role": "user", "content": observation})
            if self.session:
                self.session.append(
                    "user", observation, task_id=state.task_id
                )

        # 步数耗尽：让模型基于已有信息收尾，避免空手失败。
        self._closing_answer(
            messages, state, f"已达到最大步数 {self.max_steps}"
        )
        return self._finish(state, "failed", "max_steps")

    def _execute_action(
        self, index: int, kind: str, content: str, state: TaskState
    ) -> str:
        action, name, args = self._decode_action(kind, content)
        if action is None:
            self._notice("  [工具调用格式错误]")
            return name
        if self.observe:
            observation = (
                f"[observe] 本应执行 {name}："
                f"{json.dumps(args, ensure_ascii=False)[:300]}，已跳过"
            )
            self.trace.write(
                "observe_skip",
                {"index": index, "tool": name, "args": args},
            )
            self._notice(f"  [observe] 跳过 {name}")
            return observation

        result = self.registry.call(name, args)
        if result.ok:
            # 原实现把 read/list 也当作完成证据，模型读一次就敢说"已追加"。
            # 这里单独记录"是否真的写过"，供 done 时校验。
            command = str(args.get("command", "")) if name == "bash" else ""
            if name in ("write", "append", "delete", "move") or (
                name == "bash" and is_write_command(command)
            ):
                state.wrote = True # 标记是否真的写过文件, 给 done 验收用
        state.steps.append(      #  # 给"至少成功执行一次"门槛用
            Step(
                index,
                f"{name} {json.dumps(args, ensure_ascii=False)[:200]}",
                result.output,
                result.ok,
                result.latency_ms,
            )
        )
        self.trace.write(
            "tool_call",
            {
                "index": index,
                "tool": name,
                "args": args,
                "exit_code": result.exit_code,
                "ok": result.ok,
                "blocked": result.blocked,
                "latency_ms": result.latency_ms,
                "output": result.output[:1000],
            },
        )
        if self.display:
            print(
                render_tool_call(
                    name,
                    args,
                    result.ok,
                    result.exit_code,
                    result.latency_ms,
                    result.output,
                    verbose=self.verbose,
                )
            )
        elif self.verbose:
            shown = result.output.strip()[:800] or "(无输出)"
            self._say(
                f"  $ {name} {json.dumps(args, ensure_ascii=False)[:120]}\n"
                f"  exit={result.exit_code}  {result.latency_ms}ms\n"
                f"  {shown.replace(chr(10), chr(10) + '  ')}"
            )
        return f"exit_code={result.exit_code}\n{result.output}"

    def _closing_answer(self, messages: list[dict], state: TaskState, note: str) -> None:
        messages.append(
            {
                "role": "user",
                "content": (
                    f"{note}，不能再调用工具。"
                    "请只基于已有信息，用一两句话回答用户或说明卡在哪里。"
                ),
            }
        )
        try:
            reply = self.llm.complete(messages)
            state.tokens += reply.tokens
            if reply.prompt_tokens:
                state.last_prompt_tokens = reply.prompt_tokens
            text = reply.text.strip()
            # 收尾时模型仍可能输出上下文警告，别把它当成回答。
            if _is_context_warning(text):
                state.result = f"{note}，模型未能给出有效总结。"
            else:
                state.result = text[:1000]
            if self.session:
                self.session.append(
                    "assistant", reply.text, task_id=state.task_id
                )
        except Exception as exc:
            state.result = f"{note}，收尾回答失败：{exc}"

    @staticmethod
    def _decode_action(kind: str, content: str):
        """把 bash / tool 动作统一成 (action, name, args)；action=None 表示格式错误。"""
        if kind == "bash":
            # 模型偶尔会把 tool JSON 塞进 bash 块：bash {"command": "..."}
            # 或 {"command": "..."}。先剥掉外层，再取 command。
            stripped = content.strip()
            if stripped.startswith("bash") and "{" in stripped:
                stripped = stripped[4:].strip()
            if stripped.startswith("{"):
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError:
                    payload = None
                if isinstance(payload, dict):
                    command = payload.get("command") or (
                        payload.get("args") or {}
                    ).get("command")
                    if command:
                        return "bash", "bash", {"command": str(command)}
            return "bash", "bash", {"command": content}
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            return (
                None,
                f'tool 调用必须是合法 JSON（{exc}）。格式：'
                '{"tool": "read", "args": {"path": "..."}}',
                {},
            )
        if not isinstance(payload, dict):
            return None, "tool 调用必须是 JSON 对象。", {}
        name = payload.get("tool") or payload.get("name")
        args = payload.get("args")
        if not isinstance(args, dict):
            # 模型常把参数写在顶层：{"tool": "list", "path": "."}
            args = {
                key: value
                for key, value in payload.items()
                if key not in ("tool", "name", "args")
            }
        if not name:
            return None, "tool 调用缺少 tool 字段。", {}
        return "call", str(name), args

    def _say(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _notice(self, text: str) -> None:
        # 默认紧凑模式下仍显示验收/拒绝等关键诊断，避免只剩 spinner。
        if self.verbose:
            print(text)
        elif self.display:
            print(style(text, "dim"))

    def _persist_memory(self, state: TaskState) -> None:
        """只存显式"记住：X"，不自动摘要任务结果，避免记忆膨胀。"""
        match = re.search(
            r"(?:记住|以后都|请记住)[：:]\s*(.+)", state.task or ""
        )
        if not match:
            return
        value = match.group(1).strip()[:200]
        if not value:
            return
        try:
            self.memory.write(
                "user_pref",
                "explicit:" + value[:40],
                value,
                source_task=state.task_id,
            )
        except Exception:
            pass

    def _maybe_summarize_session(self, state: TaskState) -> None:
        """会话消息超过阈值时，把更早内容压成摘要写回 session。"""
        if not self.session:
            return
        records = [
            record
            for record in self.session.load()
            if record.get("kind") == "message"
        ]
        summaries = [
            record
            for record in self.session.load()
            if record.get("kind") == "summary"
        ]
        covered = summaries[-1].get("covered", 0) if summaries else 0
        if len(records) - covered < SUMMARIZE_THRESHOLD:
            return
        body = records[:-4]
        if len(body) <= covered:
            return
        transcript = "\n".join(
            f"{record.get('role')}: {record.get('content', '')[:300]}"
            for record in body[covered:]
        )
        reply = self.llm.complete(
            [
                {"role": "system", "content": SUMMARIZE_PROMPT},
                {"role": "user", "content": transcript},
            ]
        )
        state.tokens += reply.tokens
        self.session.append(
            "user",
            f"[会话摘要]\n{reply.text.strip()[:400]}",
            task_id=state.task_id,
            kind="summary",
            covered=len(records),
        )

    def _extract_memories(self, state: TaskState) -> None:
        """任务结束后让模型结构化抽取 1–3 条事实。
        写入仍经过 MemoryService 的白名单、长度、密钥、路径过滤。
        """
        existing = []
        try:
            existing = self.memory.retrieve(state.task, top_k=5)
        except Exception:
            existing = []
        existing_block = (
            "\n".join(
                f"- kind={item['kind']} key={item['key']} "
                f"value={item['value']}"
                for item in existing
            )
            or "（无）"
        )
        prompt = (
            f"任务：{state.task}\n"
            f"状态：{state.status}\n"
            f"结果：{(state.result or '')[:500]}\n\n"
            f"已有记忆：\n{existing_block}"
        )
        reply = self.llm.complete(
            [
                {"role": "system", "content": EXTRACT_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
        state.tokens += reply.tokens
        data = _first_json_object(reply.text) or {}
        items = data.get("memories", [])
        if not isinstance(items, list):
            return
        for item in items[:3]:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", "")).strip()
            key = str(item.get("key", "")).strip()[:60]
            value = str(item.get("value", "")).strip()[:200]
            if kind not in EXTRACT_KINDS:
                continue
            operation = str(item.get("operation", "UPDATE")).upper()
            try:
                confidence = float(item.get("confidence", 1.0))
            except (TypeError, ValueError):
                confidence = 0.0
            if confidence < 0.6:
                continue
            if kind and key and value:
                self.memory.write(
                    kind,
                    key,
                    value,
                    source_task=state.task_id,
                    operation=operation,
                )

    def _finish(self, state: TaskState, status: str, reason: str) -> TaskState:
        state.status = status
        state.stop_reason = reason
        if self.memory:
            # 显式记忆，正则匹配“记住”
            self._persist_memory(state)
            # 模型抽取，从任务结果中抽取事实
            if self.memory_extract:
                try:
                    self._extract_memories(state)
                except Exception:
                    pass
        if self.session:
            try:
                # 消息 ≥10 条时把较早内容压成 200 字；
                self._maybe_summarize_session(state)
            except Exception:
                pass
        if self.session:
            self.session.append(
                "system",
                "",
                task_id=state.task_id,
                kind="task_end",
                status=status,
                reason=reason,
                tokens=state.tokens,
            )
        if self.display:
            elapsed_ms = (
                int((time.perf_counter() - self._started) * 1000)
                if self._started
                else 0
            )
            print(
                render_finish(
                    status,
                    len(state.steps),
                    state.tokens,
                    elapsed_ms,
                    reason=reason,
                )
            )
            if state.result:
                print_markdown(state.result)
        elif self.verbose:
            self._say(
                f"\n[finished] {status} ({reason})  "
                f"steps={len(state.steps)}  tokens={state.tokens}"
            )
            if state.result:
                self._say(f"[result] {state.result}")
        self.trace.write(
            "task_finished",
            {
                "status": status,
                "stop_reason": reason,
                "steps": len(state.steps),
                "tokens": state.tokens,
                "result": state.result[:1000],
            },
        )
        return state
