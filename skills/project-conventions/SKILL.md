---
name: project-conventions
description: 本项目的目录、测试命令和编码约定。任务涉及"这个项目怎么跑/怎么测试/改哪"时使用。
---

# 项目约定

- 测试命令：`.venv/Scripts/python.exe -m unittest discover -s tests -p "test_harness_v0*.py"`
- 核心代码：`sources/harness/`（core / control / memory / review / session / integrations / entry）
- 计划与调研：内部维护，不随仓库发布
- 不要修改：`.venv/`、`.git/`、`.agent-data/`
- 改代码前先读文件；改完跑相关测试，再跑一次全量 harness 测试
