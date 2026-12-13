"""长期记忆（D5）：Postgres/pgvector 与 SQLite 双适配器。

设计对标：
- Letta：Postgres + pgvector；本项目用 tenant_id / kind 做隔离与分类。
- Mem0：抽取 → 去重 → 更新/删除；本项目用 UNIQUE(tenant, kind, key) + history。
- Zep：时序；本项目用 created_at / updated_at / expires_at。

存储层可替换：同一个 MemoryService 跑在两种 Repository 上。
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np

EMBEDDING_DIM = 512
RRF_K = 60
MAX_VALUE_CHARS = 200

_SECRET_RE = re.compile(r"(api[_-]?key|token|password|secret)\s*[:=]", re.I)
_ABS_PATH_RE = re.compile(r"(^|\s)([A-Za-z]:\\|/home/|/Users/|/root/)")

# 身份/偏好可长期保存；证件、手机号、住址、密钥一律不记。
_SENSITIVE_VALUE_RE = re.compile(
    r"\d{17}[\dXx]"
    r"|\b1[3-9]\d{9}\b"
    r"|(身份证|银行卡|家庭住址|家住|住在|地址是)"
    r"|(密码|api[_-]?key|token|secret)\s*[:=]",
    re.I,
)

# 模型自身困惑/工具失败不是长期事实，写入前过滤。
_SELF_NOISE_RE = re.compile(
    r"(助手|模型|我无法|未能|没有权限|工具调用上限|无法定位|存储位置|执行上限)",
    re.I,
)

# 六类抽取只接受这几种 kind。
EXTRACT_KINDS = {
    "identity",
    "preference",
    "constraint",
    "project_fact",
    "goal",
    "event",
}

# 同义 key 归一化，避免同一事实写成 grade_major / 年级专业 / education 三条。
_KEY_ALIASES = {
    "identity": {
        "年级专业": "education",
        "学历": "education",
        "grade_major": "education",
        "education_level": "education",
        "education": "education",
        "专业": "education",
        "城市": "city",
        "location": "city",
        "所在城市": "city",
        "github": "github_user",
        "github用户名": "github_user",
    },
    "preference": {
        "语言": "language",
        "回答语言": "language",
        "lang": "language",
        "language": "language",
        "回答风格": "style",
        "风格": "style",
        "style": "style",
    },
    "constraint": {
        "禁止": "forbidden",
        "禁区": "forbidden",
        "forbidden": "forbidden",
    },
    "project_fact": {
        "测试命令": "test_command",
        "测试": "test_command",
        "test": "test_command",
        "test_command": "test_command",
    },
}


def _normalize_key(kind: str, key: str) -> str:
    key = re.sub(r"\s+", "_", key.strip().lower())
    return _KEY_ALIASES.get(kind, {}).get(key, key)


_STOP_CHARS = set("的了是在和与及或我你他她它")


def _bigrams(text: str) -> set[str]:
    text = re.sub(r"\s+", "", text.lower())
    # 去掉高频虚词，避免"研二计算机专业学生"和"研二计算机专业的学生"相似度被拉低。
    text = "".join(ch for ch in text if ch not in _STOP_CHARS)
    return {text[index : index + 2] for index in range(len(text) - 1)}


def _similar_value(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left.strip() == right.strip():
        return 1.0
    a, b = _bigrams(left), _bigrams(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


DEFAULT_TTL_DAYS = {
    # 新六类
    "identity": None,
    "preference": None,
    "constraint": 365,
    "project_fact": 90,
    "goal": 90,
    "event": 7,
    # 兼容旧记忆
    "user_pref": None,
    "failure_note": 30,
    "task_outcome": 14,
}
ALLOWED_KINDS = set(DEFAULT_TTL_DAYS)


@dataclass
class MemoryItem:
    tenant_id: str
    kind: str
    key: str
    value: str
    embedding: list[float] = field(default_factory=list)
    source_task: str = ""
    expires_at: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)


class MemoryRepository(ABC):
    @abstractmethod
    def init_schema(self) -> None: ...

    @abstractmethod
    def upsert(self, item: MemoryItem) -> None: ...

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        query: str,
        embedding: list[float],
        top_k: int = 5,
        kinds: Iterable[str] | None = None,
        mode: str = "hybrid",
    ) -> list[dict]: ...

    @abstractmethod
    def list(self, tenant_id: str, limit: int = 50) -> list[dict]: ...

    @abstractmethod
    def find(
        self, tenant_id: str, kind: str, key: str
    ) -> dict | None: ...

    @abstractmethod
    def delete(
        self, tenant_id: str, key: str, kind: str | None = None
    ) -> bool: ...

    @abstractmethod
    def clear(self, tenant_id: str) -> int: ...

    @abstractmethod
    def close(self) -> None: ...


# ---------- 通用工具 ----------
def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _expiry(ttl_days: int | None) -> str | None:
    if ttl_days is None:
        return None
    return (datetime.now() + timedelta(days=ttl_days)).isoformat(
        timespec="seconds"
    )


def _vec_bytes(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _bytes_vec(blob: bytes | None) -> np.ndarray:
    if not blob:
        return np.asarray([], dtype=np.float32)
    return np.frombuffer(blob, dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    return float(np.dot(a, b))


def _keyword_tokens(query: str) -> list[str]:
    """中文按 bigram 切：单字过滤后为空，长查询也能命中。"""
    tokens: list[str] = []
    for match in re.finditer(r"[一-鿿]+|[A-Za-z0-9_]+", query):
        text = match.group(0)
        if text[0].isascii():
            tokens.append(text)
        else:
            tokens.extend(
                text[index : index + 2] for index in range(len(text) - 1)
            )
    return tokens


def _keyword_score(query: str, value: str) -> float:
    q = query.strip().lower()
    v = value.lower()
    if not q:
        return 0.0
    if q in v:
        return 2.0
    tokens = _keyword_tokens(q)
    if not tokens:
        return 0.0
    hits = sum(1 for token in tokens if token in v)
    return hits / len(tokens)


def _rrf(rank_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for rank, item_id in enumerate(ranks):
            scores[item_id] = scores.get(item_id, 0.0) + 1 / (k + rank + 1)
    return scores


def _is_safe_value(value: str) -> bool:
    if not value or len(value) > MAX_VALUE_CHARS:
        return False
    if _SECRET_RE.search(value):
        return False
    if _ABS_PATH_RE.search(value):
        return False
    if _SENSITIVE_VALUE_RE.search(value):
        return False
    if _SELF_NOISE_RE.search(value):
        return False
    return True


# ---------- SQLite 适配器 ----------
class SQLiteMemoryRepository(MemoryRepository):
    def __init__(self, path: str = ".agent-data/harness/memory.db"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
              id TEXT PRIMARY KEY,
              tenant_id TEXT NOT NULL,
              kind TEXT NOT NULL,
              key TEXT NOT NULL,
              value TEXT NOT NULL,
              embedding BLOB,
              source_task TEXT,
              created_at TEXT,
              updated_at TEXT,
              expires_at TEXT,
              UNIQUE (tenant_id, kind, key)
            );
            CREATE TABLE IF NOT EXISTS memory_history (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              tenant_id TEXT, kind TEXT, key TEXT,
              old_value TEXT, replaced_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_mem_tenant
              ON memories (tenant_id, kind);
            """
        )
        self.conn.commit()

    def upsert(self, item: MemoryItem) -> None:
        now = _now()
        old = self.conn.execute(
            "SELECT id, value FROM memories "
            "WHERE tenant_id=? AND kind=? AND key=?",
            (item.tenant_id, item.kind, item.key),
        ).fetchone()
        if old:
            self.conn.execute(
                "INSERT INTO memory_history"
                "(tenant_id, kind, key, old_value, replaced_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (item.tenant_id, item.kind, item.key, old["value"], now),
            )
            self.conn.execute(
                "UPDATE memories SET value=?, embedding=?, source_task=?, "
                "updated_at=?, expires_at=? WHERE id=?",
                (
                    item.value,
                    _vec_bytes(item.embedding),
                    item.source_task,
                    now,
                    item.expires_at,
                    old["id"],
                ),
            )
        else:
            self.conn.execute(
                "INSERT INTO memories"
                "(id, tenant_id, kind, key, value, embedding, source_task, "
                "created_at, updated_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    item.id,
                    item.tenant_id,
                    item.kind,
                    item.key,
                    item.value,
                    _vec_bytes(item.embedding),
                    item.source_task,
                    now,
                    now,
                    item.expires_at,
                ),
            )
        self.conn.commit()

    def _active_rows(self, tenant_id: str, kinds=None) -> list[sqlite3.Row]:
        now = _now()
        sql = (
            "SELECT * FROM memories WHERE tenant_id=? "
            "AND (expires_at IS NULL OR expires_at > ?)"
        )
        params: list = [tenant_id, now]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(list(kinds))
        return self.conn.execute(sql, params).fetchall()

    def search(
        self,
        tenant_id: str,
        query: str,
        embedding: list[float],
        top_k: int = 5,
        kinds=None,
        mode: str = "hybrid",
    ) -> list[dict]:
        if mode not in ("keyword", "vector", "hybrid"):
            raise ValueError(f"未知检索模式：{mode}")
        rows = self._active_rows(tenant_id, kinds)
        if not rows:
            return []
        query_vec = np.asarray(embedding, dtype=np.float32)
        keyword_ranked = sorted(
            rows, key=lambda row: _keyword_score(query, row["value"]),
            reverse=True,
        )
        keyword_ids = [row["id"] for row in keyword_ranked if
                       _keyword_score(query, row["value"]) > 0]
        vector_ranked = sorted(
            rows,
            key=lambda row: _cosine(
                query_vec, _bytes_vec(row["embedding"])
            ),
            reverse=True,
        )
        vector_ids = [
            row["id"]
            for row in vector_ranked
            if _cosine(query_vec, _bytes_vec(row["embedding"])) > 0
        ]
        if mode == "keyword":
            vector_ids = []
        elif mode == "vector":
            keyword_ids = []
        scores = _rrf([keyword_ids, vector_ids])
        by_id = {row["id"]: dict(row) for row in rows}
        ordered = sorted(scores.items(), key=lambda pair: -pair[1])
        results = []
        for item_id, score in ordered[:top_k]:
            item = by_id[item_id]
            item["score"] = round(score, 6)
            results.append(item)
        return results

    def list(self, tenant_id: str, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE tenant_id=? "
            "AND (expires_at IS NULL OR expires_at > ?) "
            "ORDER BY updated_at DESC LIMIT ?",
            (tenant_id, _now(), limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def find(
        self, tenant_id: str, kind: str, key: str
    ) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM memories "
            "WHERE tenant_id=? AND kind=? AND key=?",
            (tenant_id, kind, key),
        ).fetchone()
        return dict(row) if row else None

    def delete(
        self, tenant_id: str, key: str, kind: str | None = None
    ) -> bool:
        sql = "DELETE FROM memories WHERE tenant_id=? AND key=?"
        params: list = [tenant_id, key]
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        cursor = self.conn.execute(sql, params)
        self.conn.commit()
        return cursor.rowcount > 0

    def clear(self, tenant_id: str) -> int:
        cursor = self.conn.execute(
            "DELETE FROM memories WHERE tenant_id=?", (tenant_id,)
        )
        self.conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        self.conn.close()


# ---------- Postgres 适配器 ----------
class PostgresMemoryRepository(MemoryRepository):
    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ):
        import pg8000.native

        self.conn = pg8000.native.Connection(
            user=user or os.environ.get("HARNESS_PG_USER", "postgres"),
            password=password
            or os.environ.get("HARNESS_PG_PASSWORD", "harness"),
            host=host or os.environ.get("HARNESS_PG_HOST", "127.0.0.1"),
            port=port or int(os.environ.get("HARNESS_PG_PORT", "5433")),
            database=database
            or os.environ.get("HARNESS_PG_DB", "harness"),
        )
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.run("CREATE EXTENSION IF NOT EXISTS vector")
        self.conn.run("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        self.conn.run(
            f"""
            CREATE TABLE IF NOT EXISTS memories (
              id UUID PRIMARY KEY,
              tenant_id TEXT NOT NULL,
              kind TEXT NOT NULL,
              key TEXT NOT NULL,
              value TEXT NOT NULL,
              embedding vector({EMBEDDING_DIM}),
              source_task TEXT,
              created_at TIMESTAMPTZ,
              updated_at TIMESTAMPTZ,
              expires_at TIMESTAMPTZ,
              UNIQUE (tenant_id, kind, key)
            )
            """
        )
        self.conn.run(
            "CREATE INDEX IF NOT EXISTS idx_mem_tenant "
            "ON memories (tenant_id, kind)"
        )
        self.conn.run(
            "CREATE INDEX IF NOT EXISTS idx_mem_value_trgm "
            "ON memories USING gin (value gin_trgm_ops)"
        )
        self.conn.run(
            """
            CREATE TABLE IF NOT EXISTS memory_history (
              id BIGSERIAL PRIMARY KEY,
              tenant_id TEXT, kind TEXT, key TEXT,
              old_value TEXT, replaced_at TIMESTAMPTZ
            )
            """
        )
        # 小数据量先不建向量索引；生产可加 HNSW/IVFFlat。

    @staticmethod
    def _vec_literal(vector: list[float]) -> str:
        return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"

    def upsert(self, item: MemoryItem) -> None:
        old = self.conn.run(
            "SELECT id, value FROM memories "
            "WHERE tenant_id=:t AND kind=:k AND key=:key",
            t=item.tenant_id,
            k=item.kind,
            key=item.key,
        )
        if old:
            self.conn.run(
                "INSERT INTO memory_history"
                "(tenant_id, kind, key, old_value, replaced_at) "
                "VALUES (:t, :k, :key, :old, now())",
                t=item.tenant_id,
                k=item.kind,
                key=item.key,
                old=old[0][1],
            )
        self.conn.run(
            """
            INSERT INTO memories
            (id, tenant_id, kind, key, value, embedding, source_task,
             created_at, updated_at, expires_at)
            VALUES (:id, :t, :k, :key, :value, :emb::vector, :src,
                    now(), now(), :expires)
            ON CONFLICT (tenant_id, kind, key) DO UPDATE SET
              value = EXCLUDED.value,
              embedding = EXCLUDED.embedding,
              source_task = EXCLUDED.source_task,
              updated_at = now(),
              expires_at = EXCLUDED.expires_at
            """,
            id=item.id,
            t=item.tenant_id,
            k=item.kind,
            key=item.key,
            value=item.value,
            emb=self._vec_literal(item.embedding)
            if item.embedding
            else None,
            src=item.source_task,
            expires=item.expires_at,
        )

    def search(      # 两路召回，关键词+向量
        self,
        tenant_id: str,
        query: str,
        embedding: list[float],
        top_k: int = 5,
        kinds=None,
        mode: str = "hybrid",
    ) -> list[dict]:
        if mode not in ("keyword", "vector", "hybrid"):
            raise ValueError(f"未知检索模式：{mode}")
        kind_filter = ""
        params = {"t": tenant_id, "q": query, "k": top_k * 2}
        if kinds:
            kind_filter = " AND kind IN :kinds"
            params["kinds"] = tuple(kinds)
        # 关键词召回（pg_trgm）
        keyword_rows = []
        if mode in ("keyword", "hybrid"):
            keyword_rows = self.conn.run(
                "SELECT id, kind, key, value, source_task, updated_at, "
                "similarity(value, :q) AS score FROM memories "
                "WHERE tenant_id=:t "
                "AND (expires_at IS NULL OR expires_at > now())"
                + kind_filter
                + " ORDER BY score DESC LIMIT :k",
                **params,
            )
        vector_rows = []
        # 向量检索（pgvector）
        if mode in ("vector", "hybrid") and embedding:
            vector_rows = self.conn.run(
                "SELECT id, kind, key, value, source_task, updated_at, "
                "1 - (embedding <=> :emb::vector) AS score FROM memories "
                "WHERE tenant_id=:t "
                "AND (expires_at IS NULL OR expires_at > now())"
                + kind_filter
                + " ORDER BY embedding <=> :emb::vector LIMIT :k",
                emb=self._vec_literal(embedding),
                **params,
            )

        by_id = {
            row[0]: {
                "id": row[0],
                "kind": row[1],
                "key": row[2],
                "value": row[3],
                "source_task": row[4],
                "updated_at": str(row[5]),
            }
            for row in list(keyword_rows) + list(vector_rows)
        }
        keyword_ids = [row[0] for row in keyword_rows if row[6] > 0]
        vector_ids = [row[0] for row in vector_rows if row[6] > 0]
        # 只用名次，不用分数。
        scores = _rrf([keyword_ids, vector_ids])
        ordered = sorted(scores.items(), key=lambda pair: -pair[1])
        results = []
        for item_id, score in ordered[:top_k]:
            item = by_id[item_id]
            item["score"] = round(score, 6)
            results.append(item)
        return results

    def list(self, tenant_id: str, limit: int = 50) -> list[dict]:
        rows = self.conn.run(
            "SELECT id, kind, key, value, source_task, updated_at "
            "FROM memories WHERE tenant_id=:t "
            "AND (expires_at IS NULL OR expires_at > now()) "
            "ORDER BY updated_at DESC LIMIT :n",
            t=tenant_id,
            n=limit,
        )
        return [
            {
                "id": row[0],
                "kind": row[1],
                "key": row[2],
                "value": row[3],
                "source_task": row[4],
                "updated_at": str(row[5]),
            }
            for row in rows
        ]

    def find(
        self, tenant_id: str, kind: str, key: str
    ) -> dict | None:
        rows = self.conn.run(
            "SELECT id, kind, key, value, source_task, updated_at "
            "FROM memories WHERE tenant_id=:t AND kind=:k AND key=:key",
            t=tenant_id,
            k=kind,
            key=key,
        )
        if not rows:
            return None
        row = rows[0]
        return {
            "id": row[0],
            "kind": row[1],
            "key": row[2],
            "value": row[3],
            "source_task": row[4],
            "updated_at": str(row[5]),
        }

    def delete(
        self, tenant_id: str, key: str, kind: str | None = None
    ) -> bool:
        sql = "DELETE FROM memories WHERE tenant_id=:t AND key=:key"
        params = {"t": tenant_id, "key": key}
        if kind:
            sql += " AND kind=:k"
            params["k"] = kind
        rows = self.conn.run(sql + " RETURNING id", **params)
        return bool(rows)

    def clear(self, tenant_id: str) -> int:
        rows = self.conn.run(
            "DELETE FROM memories WHERE tenant_id=:t RETURNING id",
            t=tenant_id,
        )
        return len(rows)

    def close(self) -> None:
        self.conn.close()


# ---------- 服务层 ----------
class MemoryService:
    def __init__(self, repo: MemoryRepository, tenant_id: str = "default",
                 embedder=None):
        self.repo = repo
        self.tenant_id = tenant_id
        self.embedder = embedder
        self._warmup_started = False

    def _find_similar(self, kind: str, value: str) -> dict | None:
        best = None
        best_score = 0.0
        for item in self.repo.list(self.tenant_id, limit=200):
            if item.get("kind") != kind:
                continue
            score = _similar_value(value, item.get("value", ""))
            if score > best_score:
                best, best_score = item, score
        if best is None:
            return None
        if best_score >= 0.8:
            return best
        # Jaccard 差一点（如 0.7895）时，用 BGE 余弦兜底；只算最佳候选。
        if best_score >= 0.65 and self.embedder is not None:
            left = np.asarray(self._embed(value), dtype=np.float32)
            right = np.asarray(
                self._embed(best.get("value", "")), dtype=np.float32
            )
            if _cosine(left, right) >= 0.92:
                return best
        return None

    def _embed(self, text: str, is_query: bool = False) -> list[float]:
        if self.embedder is None:
            return []
        vector = self.embedder.encode_one(text, is_query=is_query)
        return [float(value) for value in vector]

    def write(
        self,
        kind: str,
        key: str,
        value: str,
        ttl_days: int | None = -1,
        source_task: str = "",
        operation: str = "UPDATE",
    ) -> bool:
        """
        依次做：kind 白名单 → key 归一化（同义词映射）→
        四操作 ADD/UPDATE/DELETE/NOOP → 敏感信息/长度/绝对路径/自噪声过滤 →
        相似值合并（Jaccard ≥0.8）→ 按 kind 设 TTL → BGE 编码 → repo.upsert
        """
        if kind not in ALLOWED_KINDS:
            return False
        key = _normalize_key(kind, key)
        operation = (operation or "UPDATE").upper()
        if operation not in ("ADD", "UPDATE", "DELETE", "NOOP"):
            operation = "UPDATE"
        if operation == "NOOP":
            return False
        existing = self.repo.find(self.tenant_id, kind, key)
        if operation == "DELETE":
            if not existing:
                return False
            return self.repo.delete(self.tenant_id, key, kind)
        # DELETE / NOOP 不需要 value；ADD / UPDATE 才做安全过滤。
        if not _is_safe_value(value):
            return False
        if not existing:
            # 同一 kind 下 value 高度相似时，合并到已有 key，而不是新增一条。
            similar = self._find_similar(kind, value)
            if similar:
                key = similar["key"]
                existing = similar
                operation = "UPDATE"
        if operation == "ADD" and existing:
            return False
        if ttl_days == -1:
            ttl_days = DEFAULT_TTL_DAYS.get(kind)
        item = MemoryItem(
            tenant_id=self.tenant_id,
            kind=kind,
            key=key,
            value=value,
            embedding=self._embed(value),
            source_task=source_task,
            expires_at=_expiry(ttl_days),
        )
        self.repo.upsert(item)
        return True

    def retrieve(
        self, query: str, top_k: int = 5, kinds=None, mode: str = "hybrid"
    ) -> list[dict]:
        # 原实现无条件 _embed(query)：即使记忆库是空的，也会加载 BGE 模型
        #（首次约 19s），只为了查一张空表。现在先做一次 LIMIT 1 的存在性
        # 查询（走索引，毫秒级），空库直接返回。
        if not self.repo.list(self.tenant_id, limit=1):
            return []
        embedder = self.embedder
        if embedder is not None and not getattr(embedder, "is_loaded", True):
            # 首次任务不阻塞在 BGE 加载上：先用关键词，后台预热，后续再混合检索。
            if not self._warmup_started:
                self._warmup_started = True
                warmup = getattr(embedder, "warmup", None)
                if warmup:
                    threading.Thread(target=warmup, daemon=True).start()
            return self.repo.search(
                self.tenant_id,
                query,
                [],
                top_k=top_k,
                kinds=kinds,
                mode="keyword",
            )
        return self.repo.search(
            self.tenant_id,
            query,
            # BGE 把 task 编码成 512 维向量
            self._embed(query, is_query=True),
            top_k=top_k,
            kinds=kinds,
            mode=mode,
        )

    def format(self, items: list[dict], max_chars: int = 300) -> str:
        if not items:
            return ""
        lines = []
        used = 0
        for item in items:
            line = f"- [{item['kind']}] {item['value']}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        return "\n".join(lines)

    def list(self, limit: int = 50) -> list[dict]:
        return self.repo.list(self.tenant_id, limit)

    def delete(self, key: str, kind: str | None = None) -> bool:
        return self.repo.delete(self.tenant_id, key, kind)

    def clear(self) -> int:
        return self.repo.clear(self.tenant_id)

    def close(self) -> None:
        self.repo.close()


def build_memory_service(
    backend: str | None = None, tenant_id: str = "default", embedder=None
) -> MemoryService:
    """按环境变量选择存储；默认 postgres，失败退回 sqlite。"""
    backend = backend or os.environ.get("HARNESS_MEMORY_BACKEND", "postgres")
    if backend == "postgres":
        try:
            repo = PostgresMemoryRepository()
        except Exception:
            repo = SQLiteMemoryRepository()
    else:
        repo = SQLiteMemoryRepository()
    return MemoryService(repo, tenant_id=tenant_id, embedder=embedder)
