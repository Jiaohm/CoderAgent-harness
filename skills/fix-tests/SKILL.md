---
name: fix-tests
description: 修复失败单元测试的标准流程。任务涉及"测试失败/修测试/让测试通过"时使用。
---

# 修复测试

1. 先跑最小范围，拿到失败列表：
   `.venv/Scripts/python.exe -m unittest discover -s tests -p "<pattern>" -v`
2. 读失败断言和相关源码，不要凭猜测改。
3. 只改最小范围；改完立刻重跑同一测试。
4. 再跑全量 harness 测试，确认没有回归。
5. 报告：改了哪个文件、为什么、测试结果。
