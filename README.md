<div align="center">

# CoderAgent

**可审计的终端 Agent。** 自研 ReAct 执行循环与工具系统，把 Agent 的每次修改变成可拦截、可回滚、可验收、可复盘的工程流程。

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

</div>

---
## 它看起来是什么样

```text
任务> 把示例文件删除

✻ Thinking…
⚠ 需要确认
  工具: delete
  参数: {"path": "example.md"}
  原因: example.md 在任务开始前已存在，且未被任务点名
允许执行？[y/N/a] y

⏺ delete example.md
  ✓ exit 0
✓ done · 3 steps · ...
```


---

## 为什么是 CoderAgent

| 常见问题 | CoderAgent  |
|---|---|
| 模型误删、误推、越权 | Gate + 任务范围 + 写前 checkpoint |
| 执行者自己说“完成了” | 独立审查者：只读工具、独立上下文、变更快照 |
| 审查发现错误后无法恢复 | 原子回滚，带审查意见重试 |
| 出错后无法解释 | JSONL trace 按事件回放 |
| 长任务上下文溢出 | 剪枝 → 摘要 → 强制截断三级压缩 |
| 任务中断后从零开始 | session 恢复 + 结构化长期记忆 |

---

## 项目结构

```text
sources/harness/
  core/          执行循环、模型、上下文压缩、验收、trace、workspace
  control/       工具注册、Gate、Scope、checkpoint、rollback、工作区锁
  memory/        六类结构化事实、双存储适配、混合检索
  review/        执行者 / 审查者
  session/       会话存储、控制台输出
  integrations/  Skill、MCP client
  entry/         CLI、FastAPI server
  web/           网页端静态页面
tests/           单元测试与故障注入
```
---

## 核心能力

- **执行循环**：多步工具调用、步数与 token 预算、失败回灌、终止判定
- **工具系统**：bash、文件读写与搜索、Skill 渐进加载、MCP（stdio）
- **安全控制**：确定性 Gate、任务范围白名单、写前快照与原子回滚、工作区锁
- **人工确认**：Scope 判定为“需要确认”的删除/移动会先询问；`y` 本次放行，`a` 本会话同签名放行，非 TTY 默认拒绝
- **执行 / 审查双 Agent**：执行者修改文件，审查者以独立上下文、只读工具和变更快照做写后验收
- **长期记忆**：六类结构化事实、TTL、敏感信息过滤、去重；Postgres + pgvector / SQLite 双适配
- **可观测**：JSONL trace 记录工具调用、审批、审查、回滚与最终状态

一次写操作的主链路：

1. **Gate**：危险命令 / 工作区外路径先拦截
2. **Scope**：任务没点名的已有文件，删除/移动前要求人工确认
3. **Checkpoint**：真正修改前备份，失败或被拒绝可原子恢复
4. **Reviewer**：独立上下文 + 只读工具 + 快照 diff 验收
5. **Trace**：审批、工具、审查、回滚全部落盘

---

## 快速开始

要求：Python 3.10+，推荐使用 [uv](https://github.com/astral-sh/uv)。

```bash
uv sync
uv sync --extra embedding   # 需要 BGE 向量记忆时
```

在 `.env` 中配置：

```dotenv
OPENAI_API_KEY=...
```

运行：

```bash
# 交互模式（默认恢复最近会话）
python -m sources.harness

# 单任务
python -m sources.harness --task "查看当前目录结构"

# 网页端
python -m sources.harness.entry.server --port 8012
```

默认尝试连接本机 Postgres（`127.0.0.1:5433`，库 `harness`），失败回退 SQLite；也可以显式指定：

```bash
HARNESS_MEMORY_BACKEND=sqlite python -m sources.harness
```

常用开关：

```bash
--no-memory     # 关闭长期记忆
--no-mcp        # 关闭 MCP
--no-skills     # 关闭 Skill
--new-session   # 强制新会话
--resume        # 单任务模式恢复最近会话
```

---

## 评测摘要


| 项目 | 结果 | 样本 |
|---|---|---|
| 控制面故障注入 | 19/20 通过 | 20 场景 |
| 10 并发 | 10/10，0 丢更新 | 10 任务 |
| 自然跨会话记忆 | with 19/20 vs without 0/20 | 20 题 |
| LongMemEval 检索 | rerank recall@4 89.7% | 公开子集 30 题 |



---

## 设计取舍

- **自研 loop，而非工作流框架**：为了让 Gate、预算、审批、审查、回滚这些控制点保持显式、可测试、可解释。
- **记忆存“事实”，不是聊天记录**：六类结构化事实 + TTL + 敏感信息过滤，避免把整段对话塞回上下文。
- **审查者只读**：它不能修改工作区，只做验收；避免“执行者和审查者一起改错”。

---


## 测试

```bash
python -m pytest tests -q
```

覆盖执行循环、Gate/Scope、checkpoint 回滚、审查与审批、记忆适配、会话恢复和 CLI 输出。

---

## 结语

如果这个项目对你有帮助，欢迎 Star。