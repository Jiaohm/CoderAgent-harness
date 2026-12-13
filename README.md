# CoderAgent

可审计的终端 Agent（agent harness）：自研 ReAct 执行循环与工具系统，围绕 Agent 失控风险构建「拦截、回滚、验收、复盘」控制面。

## 核心能力

- **执行循环**：多步工具调用、步数 / token 预算、终止判定、失败回灌、三级上下文压缩
- **工具系统**：bash、文件读写 / 搜索、Skill 渐进加载、MCP（stdio）
- **安全控制**：确定性 Gate、任务范围白名单、observe 模式、写前 checkpoint 与原子回滚、工作区锁
- **执行 / 审查双 Agent**：执行者修改文件，审查者以独立上下文、只读工具和变更快照做写后验收；拒绝即回滚并带反馈重试
- **长期记忆**：六类结构化事实、TTL、敏感信息过滤、去重、Postgres + pgvector / SQLite 双适配
- **可观测**：JSONL trace 逐步回放

## 快速开始

```bash
# 安装依赖（Python 3.10+）
uv sync
uv sync --extra embedding   # 需要 BGE 向量模型时

# CLI（交互模式）
python -m sources.harness

# 单任务
python -m sources.harness --task "查看当前目录结构"

# 网页端
python -m sources.harness.entry.server --port 8012
```

- 在 `.env` 中配置 `DEEPSEEK_API_KEY`
- 记忆默认尝试 Postgres（`127.0.0.1:5433`，库 `harness`），连不上回退 SQLite；可用 `HARNESS_MEMORY_BACKEND=sqlite` 显式切换
- `--no-memory` / `--no-mcp` / `--no-skills` 可关闭对应能力

## 目录

```
sources/harness/
  core/          执行核心：loop、models、llm、context、verify、trace、contracts、embedding、workspace
  control/       工具与安全：tools、gate、scope、checkpoint、rollback、snapshot、lock
  memory/        长期记忆
  review/        执行者 / 审查者
  session/       会话存储与控制台
  integrations/  Skill、MCP client
  entry/         CLI、FastAPI server、REPL
  web/           网页端静态页面
tests/           单元测试
```

## 边界

- 本地单进程原型；Gate 是确定性规则，不是 OS 级沙箱
- bash 中的删除操作不受文件快照 / scope 保护
- 多 Agent 仅「执行者 + 审查者」，不做角色编排或并行 swarm

## License

Copyright (c) 2026 jiaomh. All rights reserved.
