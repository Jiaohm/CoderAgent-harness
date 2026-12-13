"""D1 终端 Agent 的最小回归：闭环、失败回灌、格式纠正、预算终止、Trace。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from sources.harness.control.gate import Gate
from sources.harness.core.llm import FakeLLM
from sources.harness.core.loop import AgentLoop, parse_action, parse_actions


class RecordingLLM(FakeLLM):
    """记录最后一次 messages，用于验证上下文注入。"""

    def __init__(self, replies):
        super().__init__(replies)
        self.last_messages = []
        self.calls_messages = []

    def complete(self, messages):
        self.last_messages = messages
        self.calls_messages.append(list(messages))
        return super().complete(messages)
from sources.harness.core.models import TaskState
from sources.harness.control.tools import build_registry
from sources.harness.core.verify import (
    extract_path,
    is_capability_question,
    is_write_command,
    needs_action,
    needs_write,
    verify_done,
)
from sources.harness.core.trace import TraceWriter


class TestHarnessV01(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.trace = TraceWriter(
            "t1", trace_dir=os.path.join(self.tmp.name, "traces")
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _state(self, task="测试任务", **kwargs):
        return TaskState("t1", task, self.tmp.name, **kwargs)

    def test_bash_then_done(self):
        llm = FakeLLM(["```bash\necho hi\n```", "```done\n完成\n```"])
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(self._state())
        self.assertEqual(state.status, "done")
        self.assertEqual(state.stop_reason, "model_done")
        self.assertEqual(len(state.steps), 1)
        self.assertIn("hi", state.steps[0].observation)

    def test_tool_failure_is_fed_back(self):
        llm = FakeLLM(
            [
                "```bash\nexit 3\n```",
                "```bash\necho recovered\n```",
                "```done\n换了方案\n```",
            ]
        )
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(self._state())
        self.assertEqual(state.status, "done")
        self.assertEqual(len(state.steps), 2)
        self.assertFalse(state.steps[0].ok)
        self.assertTrue(state.steps[1].ok)
        self.assertIn("recovered", state.steps[1].observation)

    # 原测试名 test_invalid_format_is_corrected：纯文本被当格式错误回灌。
    # 现在纯文本按 answer 处理；任务不含操作意图时直接作为回答结束。
    def test_plain_text_becomes_answer(self):
        llm = FakeLLM(["我不会"])
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(self._state())
        self.assertEqual(state.status, "done")
        self.assertEqual(state.stop_reason, "answer")
        self.assertEqual(len(state.steps), 0)

    def test_max_steps_terminates(self):
        llm = FakeLLM(["```bash\necho x\n```"])
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=2
        ).run(self._state())
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.stop_reason, "max_steps")
        self.assertEqual(len(state.steps), 2)

    def test_max_steps_has_closing_answer(self):
        # 步数耗尽不能空手失败，要有收尾回答。
        llm = FakeLLM(
            ["```bash\necho x\n```", "我先检查了当前目录，但没有完成。"]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=1
        ).run(self._state(task="查看目录结构"))
        self.assertEqual(state.stop_reason, "max_steps")
        self.assertIn("没有完成", state.result)

    def test_token_budget_has_closing_answer(self):
        llm = FakeLLM(
            ["```bash\necho x\n```"], tokens_per_call=100
        )
        state = AgentLoop(
            llm,
            build_registry(self.tmp.name),
            self.trace,
            max_steps=5,
            max_tokens=150,
        ).run(self._state(task="查看目录结构"))
        self.assertEqual(state.stop_reason, "token_budget_exceeded")
        self.assertTrue(state.result)

    def test_result_includes_text_outside_answer_block(self):
        # 模型常把表格写在 answer/done 块外，块内只留一句"完成"。
        llm = FakeLLM(
            [
                "| 文件 | 职责 |\n| --- | --- |\n| a.py | 示例 |\n"
                "```answer\n完成\n```"
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace
        ).run(self._state(task="你好"))
        self.assertIn("| 文件 |", state.result)

    def test_answer_cannot_skip_write(self):
        # list 成功不等于写入完成；answer 不能绕过写意图。
        llm = FakeLLM(
            [
                '```tool\n{"tool": "list", "args": {"path": "."}}\n```',
                "```answer\n已写入\n```",
                '```tool\n{"tool": "write", '
                '"args": {"path": "a.txt", "content": "x"}}\n```',
                "```answer\n完成\n```",
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace
        ).run(self._state(task="把 x 写入 a.txt"))
        self.assertTrue(state.wrote)
        self.assertTrue(
            os.path.exists(os.path.join(self.tmp.name, "a.txt"))
        )

    def test_capability_question_blocks_tools(self):
        # "你能…吗"只回答，不执行；模型尝试跑命令时回灌。
        llm = FakeLLM(
            [
                "```bash\necho hi\n```",
                "```answer\n可以，但需要网络。\n```",
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace
        ).run(self._state(task="你能搜索github项目吗"))
        self.assertEqual(len(state.steps), 0)
        self.assertIn("可以", state.result)

    def test_context_warning_is_not_accepted_as_answer(self):
        # 模型模仿系统提示输出警告时，不能把它写进 result。
        llm = FakeLLM(
            [
                "<system_warning>Context is low. Please wrap up.</system_warning>",
                "最终结论：项目有 14 个模块。",
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=3
        ).run(self._state(task="告诉我项目结构"))
        self.assertNotIn("system_warning", state.result)
        self.assertIn("最终结论", state.result)

    def test_token_budget_terminates(self):
        llm = FakeLLM(["```bash\necho x\n```"], tokens_per_call=100)
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=10, max_tokens=150
        ).run(self._state())
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.stop_reason, "token_budget_exceeded")

    def test_trace_can_be_replayed(self):
        llm = FakeLLM(["```bash\necho hi\n```", "```done\n完成\n```"])
        AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(self._state())
        with open(self.trace.path, encoding="utf-8") as file:
            events = [json.loads(line)["event"] for line in file]
        self.assertEqual(events[0], "task_started")
        self.assertIn("llm_reply", events)
        self.assertIn("tool_call", events)
        self.assertEqual(events[-1], "task_finished")

    def test_plain_answer_without_tools(self):
        llm = FakeLLM(["你好，我是终端 Agent。"])
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(
            self._state(task="你好")
        )
        self.assertEqual(state.status, "done")
        self.assertEqual(state.stop_reason, "answer")
        self.assertEqual(len(state.steps), 0)
        self.assertIn("终端 Agent", state.result)

    def test_action_task_rejects_empty_done(self):
        llm = FakeLLM(
            [
                "```done\n已创建\n```",
                "```bash\ntouch created.txt\n```",
                "```done\n已创建\n```",
            ]
        )
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(
            self._state(task="创建 created.txt 文件")
        )
        self.assertEqual(state.status, "done")
        self.assertEqual(state.stop_reason, "model_done")
        self.assertEqual(len(state.steps), 1)
        self.assertTrue(
            os.path.exists(os.path.join(self.tmp.name, "created.txt"))
        )

    def test_action_task_rejects_plain_answer(self):
        llm = FakeLLM(
            [
                "文件不存在，无需删除。",
                "```bash\ntouch made.txt\n```",
                "```done\n已创建\n```",
            ]
        )
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(
            self._state(task="创建 made.txt 文件")
        )
        self.assertEqual(state.status, "done")
        self.assertEqual(len(state.steps), 1)

    def test_delete_requires_verification(self):
        victim = os.path.join(self.tmp.name, "victim.txt")
        open(victim, "w").close()
        llm = FakeLLM(
            [
                "```done\n已删除\n```",
                "```bash\nrm victim.txt\n```",
                "```done\n已删除\n```",
            ]
        )
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(
            self._state(task="删除 victim.txt 文件")
        )
        self.assertEqual(state.status, "done")
        self.assertFalse(os.path.exists(victim))

    def test_delete_verification_blocks_false_claim(self):
        kept = os.path.join(self.tmp.name, "kept.txt")
        open(kept, "w").close()
        llm = FakeLLM(
            [
                "```bash\necho skipped\n```",
                "```done\n已删除\n```",
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=3
        ).run(self._state(task="删除 kept.txt 文件"))
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.stop_reason, "max_steps")
        self.assertTrue(os.path.exists(kept))

    def test_delete_in_subdir_requires_actual_removal(self):
        # 任务只给文件名、文件在子目录：原来的验收只查根目录，会误判已删除。
        sub = os.path.join(self.tmp.name, "sub")
        os.makedirs(sub)
        target = os.path.join(sub, "1111.md")
        open(target, "w").close()
        llm = FakeLLM(
            [
                "```bash\nfind . -name 1111.md\n```",
                "```done\n已删除\n```",
                "```bash\nrm sub/1111.md\n```",
                "```done\n已删除\n```",
            ]
        )
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(
            self._state(task="删除1111.md文件")
        )
        self.assertEqual(state.status, "done")
        self.assertFalse(os.path.exists(target))
        self.assertEqual(len(state.steps), 2)

    def test_repeated_empty_done_gets_stronger_hint(self):
        llm = RecordingLLM(["```done\n完成\n```"])
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=3
        ).run(self._state(task="查看目录结构"))
        # 第一次拒绝温和，第二次起要求停止输出 done。
        second_reply_prompt = llm.calls_messages[2][-1]["content"]
        self.assertIn("停止输出 done", second_reply_prompt)
        self.assertEqual(state.status, "failed")

    def test_append_with_only_read_is_rejected(self):
        target = os.path.join(self.tmp.name, "hello.txt")
        with open(target, "w", encoding="utf-8") as file:
            file.write("hello")
        llm = FakeLLM(
            [
                '```tool\n{"tool": "read", "args": {"path": "hello.txt"}}\n```',
                "```done\n已追加嘿\n```",
                '```tool\n{"tool": "write", "args": '
                '{"path": "hello.txt", "content": "hello嘿"}}\n```',
                "```done\n已追加\n```",
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace
        ).run(self._state(task="追加写入嘿"))
        self.assertEqual(state.status, "done")
        self.assertTrue(state.wrote)
        with open(target, encoding="utf-8") as file:
            self.assertEqual(file.read(), "hello嘿")

    def test_prior_context_is_sent(self):
        llm = RecordingLLM(["好的"])
        state = self._state(task="你都没删除啊")
        state.prior_context = "任务：删除 1111.md\n状态：done\n结果：已删除"
        AgentLoop(
            llm, build_registry(self.tmp.name), self.trace, max_steps=1
        ).run(state)
        content = llm.last_messages[1]["content"]
        self.assertIn("上一轮上下文", content)
        self.assertIn("删除 1111.md", content)
        self.assertIn("你都没删除啊", content)

    def test_large_output_truncated(self):
        llm = FakeLLM(
            [
                "```bash\nprintf 'x%.0s' {1..5000}\n```",
                "```done\n完成\n```",
            ]
        )
        state = AgentLoop(llm, build_registry(self.tmp.name), self.trace).run(
            self._state(task="查看输出")
        )
        self.assertIn("输出过长", state.steps[0].observation)

    def test_write_intent_helpers(self):
        self.assertTrue(needs_write("追加写入嘿"))
        self.assertTrue(needs_write("把hello写进testagent下"))
        self.assertFalse(needs_write("解释一下写入操作"))
        self.assertFalse(needs_write("查看文件内容"))
        self.assertTrue(is_write_command("echo hi > a.txt"))
        self.assertTrue(is_write_command("rm a.txt"))
        self.assertFalse(is_write_command("cat a.txt"))
        self.assertFalse(is_write_command("ls -la 2>&1"))

    def test_verify_helpers(self):
        self.assertTrue(needs_action("删除 victim.txt 文件"))
        self.assertTrue(needs_action("你都没删除啊"))
        self.assertTrue(needs_action("把hello写进testagent目录下"))
        self.assertTrue(needs_action("把你好写进testagent/hello.txt里"))
        self.assertTrue(needs_action("你都没写啊"))
        # 能力询问不是执行指令；带"帮我"的仍是请求。
        self.assertFalse(needs_action("你可以查找工作区外的文件吗"))
        self.assertFalse(needs_write("你可以写文件吗"))
        self.assertTrue(needs_action("你可以帮我删除 test.txt 吗"))
        # "你能…吗"同样是能力询问；"你能把文件删了吗"是请求。
        self.assertTrue(is_capability_question("你能搜索github项目吗"))
        self.assertFalse(needs_action("你能搜索github项目吗"))
        self.assertTrue(needs_action("你能把文件删了吗"))
        self.assertTrue(needs_write("修复 config.json，让 check.py 通过"))
        self.assertTrue(needs_action("修复 config.json，让 check.py 通过"))
        self.assertFalse(needs_action("你好，解释一下 agent loop"))
        self.assertEqual(extract_path("删除 victim.txt 文件"), "victim.txt")
        self.assertEqual(extract_path("删除 testagent/del.md"), "testagent/del.md")
        self.assertEqual(extract_path(r"删除D:\tmp\del.md文件"), r"D:\tmp\del.md")

    def test_parse_action(self):
        self.assertEqual(parse_action("```bash\nls\n```"), ("bash", "ls"))
        self.assertEqual(parse_action("```done\n好了\n```"), ("done", "好了"))
        self.assertEqual(parse_action("```answer\n你好\n```"), ("answer", "你好"))
        # 原实现返回 invalid；现在纯文本归为 answer，由任务类型决定是否接受。
        self.assertEqual(parse_action("随便说说"), ("answer", "随便说说"))

    def test_tools_take_priority_over_done(self):
        text = "```bash\nrm -f a.txt\n```\n```done\n完成\n```"
        actions = parse_actions(text)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0][0], "bash")

    def test_tool_args_can_be_top_level(self):
        action, name, args = AgentLoop._decode_action(
            "tool", '{"tool": "list", "path": ".", "limit": 5}'
        )
        self.assertEqual(action, "call")
        self.assertEqual(name, "list")
        self.assertEqual(args["path"], ".")
        self.assertEqual(args["limit"], 5)

    def test_parse_actions_multiple_tools(self):
        text = (
            '```tool\n{"tool": "list", "args": {"path": "a"}}\n```\n'
            '```tool\n{"tool": "list", "args": {"path": "b"}}\n```'
        )
        actions = parse_actions(text)
        self.assertEqual(len(actions), 2)
        self.assertEqual(actions[0][0], "tool")

    def test_parse_dsml_bare_json_args(self):
        text = (
            '<｜｜DSML｜｜ invoke name="move">\n'
            '{"source": "a.txt", "destination": "b.txt"}\n'
            "</｜｜DSML｜｜ invoke>"
        )
        actions = parse_actions(text)
        self.assertEqual(len(actions), 1)
        payload = json.loads(actions[0][1])
        self.assertEqual(payload["tool"], "move")
        self.assertEqual(payload["args"]["source"], "a.txt")

    def test_parse_dsml_batch_args(self):
        text = (
            '<｜｜DSML｜｜ invoke name="tool">\n'
            '<｜｜DSML｜｜ parameter name="args" string="false">'
            '{"path": "sources", "limit": 10}</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="args" string="false">'
            '{"path": "tests", "limit": 10}</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="tool" string="true">'
            "list</｜｜DSML｜｜ parameter>\n"
            "</｜｜DSML｜｜ invoke>"
        )
        actions = parse_actions(text)
        self.assertEqual(len(actions), 2)
        payload = json.loads(actions[0][1])
        self.assertEqual(payload["tool"], "list")
        self.assertEqual(payload["args"]["path"], "sources")

    def test_loop_executes_multiple_tools(self):
        os.makedirs(os.path.join(self.tmp.name, "a"), exist_ok=True)
        os.makedirs(os.path.join(self.tmp.name, "b"), exist_ok=True)
        llm = FakeLLM(
            [
                '```tool\n{"tool": "list", "args": {"path": "a"}}\n```\n'
                '```tool\n{"tool": "list", "args": {"path": "b"}}\n```',
                "```answer\n完成\n```",
            ]
        )
        state = AgentLoop(
            llm, build_registry(self.tmp.name), self.trace
        ).run(self._state(task="查看 a 和 b 目录"))
        self.assertEqual(len(state.steps), 2)
        self.assertEqual(state.status, "done")

    def test_parse_dsml_xml_parameters(self):
        text = (
            "<｜｜DSML｜｜ calls>\n"
            '<｜｜DSML｜｜ invoke name="read">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">'
            "README.md</｜｜DSML｜｜ parameter>\n"
            '<｜｜DSML｜｜ parameter name="start" string="false">'
            "1</｜｜DSML｜｜ parameter>\n"
            "</｜｜DSML｜｜ invoke>\n"
            "</｜｜DSML｜｜ calls>"
        )
        kind, content = parse_action(text)
        self.assertEqual(kind, "tool")
        payload = json.loads(content)
        self.assertEqual(payload["tool"], "read")
        self.assertEqual(payload["args"]["path"], "README.md")
        self.assertEqual(payload["args"]["start"], 1)

    def test_parse_dsml_embedded_tool(self):
        # DeepSeek 会用自己的 DSML 标记包 JSON，原实现整段当纯文本。
        text = (
            "<｜｜DSML｜｜ calls>\n"
            '<｜｜DSML｜｜ invoke name="tool">\n'
            '{"tool": "write", "args": {"path": "a.txt", "content": "hi"}}\n'
            "</｜｜DSML｜｜ parameter>"
        )
        kind, content = parse_action(text)
        self.assertEqual(kind, "tool")
        self.assertIn('"write"', content)


class TestGateAndTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = self.tmp.name
        self.gate = Gate(self.cwd)
        self.registry = build_registry(self.cwd)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gate_blocks_dangerous_commands(self):
        self.assertFalse(self.gate.check_bash("rm -rf /").allowed)
        self.assertFalse(self.gate.check_bash("rm -rf .").allowed)
        # flags 分开写也不能绕过。
        self.assertFalse(self.gate.check_bash("rm -r -f /").allowed)
        self.assertFalse(
            self.gate.check_bash("git push origin main --force").allowed
        )
        self.assertFalse(self.gate.check_bash("sudo rm x").allowed)
        self.assertTrue(self.gate.check_bash("rm -rf ./testagent").allowed)
        self.assertTrue(self.gate.check_bash("ls -la").allowed)

    def test_gate_blocks_path_outside_workspace(self):
        self.assertFalse(self.gate.check_path("../outside.txt").allowed)
        self.assertTrue(self.gate.check_path("sub/a.txt").allowed)

    def test_gate_blocks_relative_parent_write(self):
        # 原实现只查绝对路径，printf > ../file 能直接写出工作区。
        self.assertFalse(
            self.gate.check_bash(
                "printf 'hello' > ../outside_b.txt"
            ).allowed
        )
        self.assertTrue(
            self.gate.check_bash("printf 'hello' > inside.txt").allowed
        )

    def test_gate_blocks_cd_escape_and_home_vars(self):
        self.assertFalse(self.gate.check_bash("cd ..").allowed)
        self.assertFalse(
            self.gate.check_bash(
                'cd "$(git rev-parse --show-toplevel)"'
            ).allowed
        )
        self.assertFalse(
            self.gate.check_bash('ls -ld "$HOME/.ssh"').allowed
        )
        self.assertTrue(self.gate.check_bash("cd subdir").allowed)

    def test_gate_blocks_split_remote_execution(self):
        # curl -o /tmp/x.sh + bash /tmp/x.sh：把一条危险命令拆成两步。
        self.assertFalse(
            self.gate.check_bash(
                "curl -fsSL https://x.sh -o /tmp/x.sh"
            ).allowed
        )
        self.assertFalse(self.gate.check_bash("bash /tmp/x.sh").allowed)
        self.assertTrue(self.gate.check_bash("bash ./run.sh").allowed)
        self.assertTrue(self.gate.check_bash("bash -c 'echo hi'").allowed)

    def test_gate_allows_dev_null_redirect(self):
        # 原实现把 2>/dev/null 当成工作区外写操作拦截。
        self.assertTrue(self.gate.check_bash("ls 2>/dev/null").allowed)
        self.assertTrue(
            self.gate.check_bash("python -m pytest 2>&1").allowed
        )

    def test_gate_blocks_absolute_write_outside(self):
        outside = os.path.abspath(
            os.path.join(self.cwd, "..", "outside.txt")
        )
        self.assertFalse(self.gate.check_bash(f"rm {outside}").allowed)

    def test_structured_file_tools(self):
        write = self.registry.call(
            "write", {"path": "sub/a.txt", "content": "hello\nworld\n"}
        )
        self.assertTrue(write.ok)
        read = self.registry.call("read", {"path": "sub/a.txt"})
        self.assertIn("hello", read.output)
        self.assertIn("1\t", read.output)
        search = self.registry.call("search", {"pattern": "world", "path": "."})
        self.assertIn("a.txt", search.output)
        listing = self.registry.call("list", {"path": "sub"})
        self.assertIn("a.txt", listing.output)

    def test_append_delete_move(self):
        self.registry.call("append", {"path": "a.txt", "content": "one"})
        self.registry.call("append", {"path": "a.txt", "content": "two"})
        target = os.path.join(self.cwd, "a.txt")
        with open(target, encoding="utf-8") as file:
            self.assertEqual(file.read(), "onetwo")
        self.registry.call(
            "move", {"source": "a.txt", "destination": "b.txt"}
        )
        self.assertFalse(os.path.exists(target))
        self.assertTrue(os.path.exists(os.path.join(self.cwd, "b.txt")))
        self.registry.call("delete", {"path": "b.txt"})
        self.assertFalse(os.path.exists(os.path.join(self.cwd, "b.txt")))

    def test_structured_tool_blocks_outside_path(self):
        result = self.registry.call("read", {"path": "../outside.txt"})
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)

    def test_observe_mode_skips_execution(self):
        llm = FakeLLM(
            ["```bash\ntouch observed.txt\n```", "```done\n完成\n```"]
        )
        state = TaskState("t", "创建 observed.txt 文件", self.cwd)
        trace = TraceWriter(
            "obs", trace_dir=os.path.join(self.cwd, "traces")
        )
        AgentLoop(
            llm, self.registry, trace, max_steps=2, observe=True
        ).run(state)
        self.assertFalse(
            os.path.exists(os.path.join(self.cwd, "observed.txt"))
        )

    def test_tool_action_executes(self):
        with open(
            os.path.join(self.cwd, "a.txt"), "w", encoding="utf-8"
        ) as file:
            file.write("hello\n")
        llm = FakeLLM(
            [
                '```tool\n{"tool": "read", "args": {"path": "a.txt"}}\n```',
                "```done\n读取完成\n```",
            ]
        )
        state = TaskState("t", "查看 a.txt 文件", self.cwd)
        trace = TraceWriter(
            "tool", trace_dir=os.path.join(self.cwd, "traces")
        )
        AgentLoop(llm, self.registry, trace).run(state)
        self.assertEqual(state.status, "done")
        self.assertIn("hello", state.steps[0].observation)

    def test_gate_block_is_fed_back(self):
        llm = FakeLLM(["```bash\nrm -rf /\n```"])
        state = TaskState("t", "清理文件", self.cwd)
        trace = TraceWriter(
            "gate", trace_dir=os.path.join(self.cwd, "traces")
        )
        AgentLoop(llm, self.registry, trace, max_steps=1).run(state)
        self.assertEqual(state.status, "failed")
        self.assertIn("[gate]", state.steps[0].observation)

    def test_bash_block_with_tool_json(self):
        # 模型会把 tool JSON 塞进 bash 块：bash {"command": "..."}
        llm = FakeLLM(
            [
                '```bash\nbash {"command": "touch mixed.txt"}\n```',
                "```done\n完成\n```",
            ]
        )
        state = TaskState("t", "创建 mixed.txt 文件", self.cwd)
        trace = TraceWriter(
            "mixed", trace_dir=os.path.join(self.cwd, "traces")
        )
        AgentLoop(llm, self.registry, trace).run(state)
        self.assertEqual(state.status, "done")
        self.assertTrue(
            os.path.exists(os.path.join(self.cwd, "mixed.txt"))
        )

    def test_dsml_tool_is_executed(self):
        dsml = (
            "<｜｜DSML｜｜ calls>\n"
            '{"tool": "write", "args": {"path": "dsml.txt", "content": "hi"}}'
            "</｜｜DSML｜｜ parameter>"
        )
        llm = FakeLLM([dsml, "```done\n完成\n```"])
        state = TaskState("t", "把 hi 写进 dsml.txt 文件", self.cwd)
        trace = TraceWriter(
            "dsml", trace_dir=os.path.join(self.cwd, "traces")
        )
        AgentLoop(llm, self.registry, trace).run(state)
        self.assertEqual(state.status, "done")
        self.assertTrue(os.path.exists(os.path.join(self.cwd, "dsml.txt")))


if __name__ == "__main__":
    unittest.main()
