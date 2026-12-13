"""Skill 渐进加载（D4）。

借鉴 pi：
- 启动只把 name + description 注入 system prompt；
- 任务匹配时，模型调用 skill 工具加载 SKILL.md 全文；
- 全文有长度上限，避免单次加载挤占预算。

目的：领域知识不再全量塞进 system prompt，按需加载。
"""
from __future__ import annotations

from pathlib import Path

MAX_SKILL_CHARS = 4000
DEFAULT_ROOTS = ("skills", ".agent-data/skills")


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """解析 --- 包裹的简单 key: value 头，不引入 YAML 依赖。"""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")


class SkillRegistry:
    def __init__(self, roots=None):
        self.roots = [Path(root) for root in (roots or DEFAULT_ROOTS)]
        self.skills: dict[str, dict] = {}
        self.scan()

    def scan(self) -> None:
        self.skills.clear()
        for root in self.roots:
            if not root.exists():
                continue
            for path in root.rglob("SKILL.md"):
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                meta, body = _parse_frontmatter(text)
                name = meta.get("name") or path.parent.name
                description = meta.get("description", "").strip()
                if not description:
                    continue
                self.skills[name] = {
                    "name": name,
                    "description": description,
                    "path": str(path),
                    "body": body,
                }

    def prompt(self) -> str:
        """只包含 name + description，不含正文。"""
        if not self.skills:
            return ""
        return "\n".join(
            f"- {name}: {skill['description']}"
            for name, skill in sorted(self.skills.items())
        )

    def load(self, name: str) -> str:
        skill = self.skills.get(name)
        if not skill:
            available = ", ".join(sorted(self.skills)) or "无"
            return f"未知 skill：{name}。可用：{available}"
        body = skill["body"][:MAX_SKILL_CHARS]
        return f"[skill: {name}]\n{body}"

    def prompt_chars(self) -> int:
        return len(self.prompt())

    def total_body_chars(self) -> int:
        return sum(len(skill["body"]) for skill in self.skills.values())
