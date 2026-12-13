"""手动回滚任务的文件备份。

用法：
    python -m sources.harness.control.rollback --task-id hz_xxx [--cwd .]
"""
from __future__ import annotations

import argparse
import os

from sources.harness.control.checkpoint import CheckpointError, CheckpointStore


def main() -> None:
    parser = argparse.ArgumentParser(description="回滚任务的文件备份")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--cwd", default=".")
    args = parser.parse_args()
    store = CheckpointStore(os.path.abspath(args.cwd), args.task_id)
    if not store.exists():
        print(f"没有找到任务的 checkpoint：{args.task_id}")
        raise SystemExit(1)
    try:
        restored = store.rollback()
    except CheckpointError as exc:
        print(f"回滚失败：{exc}")
        raise SystemExit(2)
    print(f"已回滚 {len(restored)} 个路径：")
    for path in restored:
        print(f"  {path}")


if __name__ == "__main__":
    main()
