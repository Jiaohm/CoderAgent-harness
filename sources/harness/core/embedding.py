"""
本地 embedding 模型封装。

"""
import os
import re
import threading
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"   # 一句话输出512维向量
DEFAULT_MAX_LENGTH = 512      # 模型最多看 512 个 token，超了就从尾部截断
DEFAULT_BATCH_SIZE = 16      # 一次前向喂 16 条文本
HASH_DIM = 64               # 假向量的维度
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOKEN_RE = re.compile(r"[一-鿿]|[A-Za-z0-9_]+")


def resolve_model_ref(model_name: str) -> str:
    if not model_name:
        return model_name
    if os.path.isdir(model_name):
        return os.path.abspath(model_name)
    candidate = os.path.join(_REPO_ROOT, model_name)
    return candidate if os.path.isdir(candidate) else model_name


class Embedder:
    """本地 BGE句向量，懒加载 + 线程安全。
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL,
                 max_length: int = DEFAULT_MAX_LENGTH,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 query_instruction: str = "",
                 local_files_only: bool = True):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self.local_files_only = local_files_only
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._dim = 0
        self._load_lock = threading.Lock()
        self._forward_lock = threading.Lock()

    # ---------- 状态 ----------
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dim(self) -> int:
        return self._dim

    def warmup(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:            # 双重检查：并发首次调用只加载一次
            if self._model is not None:
                return
            # 延迟导入
            import torch
            from transformers import AutoModel, AutoTokenizer
            model_ref = resolve_model_ref(self.model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_ref, local_files_only=self.local_files_only)
            model = AutoModel.from_pretrained(
                model_ref, local_files_only=self.local_files_only)
            model.eval()   # 切到推理模式
            self._torch = torch
            self._model = model
            self._dim = int(model.config.hidden_size)

    # ---------- 编码 ----------
    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:

        texts = ["" if t is None else str(t) for t in (texts or [])]
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        self._ensure_loaded()
        vector_batches: List[np.ndarray] = []
        with self._forward_lock:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                if is_query and self.query_instruction:
                    batch = [self.query_instruction + t for t in batch]
                enc = self._tokenizer(batch, padding=True, truncation=True,
                                      max_length=self.max_length, return_tensors="pt")
                with self._torch.inference_mode():
                    out = self._model(**enc)
                vec = out.last_hidden_state[:, 0]     # CLS pooling（BGE 系列约定）
                vec = self._torch.nn.functional.normalize(vec, p=2, dim=1)
                vector_batches.append(vec.cpu().numpy().astype(np.float32))
        return np.vstack(vector_batches)

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode([text], is_query=is_query)[0]


class HashEmbedder:

    model_name = "hash-bow-64"
    dim = HASH_DIM

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        texts = ["" if t is None else str(t) for t in (texts or [])]
        out = np.zeros((len(texts), HASH_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in _TOKEN_RE.findall(text.lower()):
                out[row, zlib.crc32(tok.encode("utf-8")) % HASH_DIM] += 1.0
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode([text], is_query=is_query)[0]

    @property
    def is_loaded(self) -> bool:
        return True

    def warmup(self) -> None:
        return None


# ---------- 进程级共享单例 ----------
_EMBEDDERS: Dict[Tuple, Embedder] = {}
_CACHE_LOCK = threading.Lock()


def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL,
                 max_length: int = DEFAULT_MAX_LENGTH,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 query_instruction: str = "",
                 local_files_only: bool = True) -> Embedder:
    key = (model_name, max_length, batch_size, query_instruction, local_files_only)
    with _CACHE_LOCK:
        embedder = _EMBEDDERS.get(key)
        if embedder is None:
            embedder = Embedder(model_name, max_length, batch_size,
                                query_instruction, local_files_only)
            _EMBEDDERS[key] = embedder
        return embedder


def reset_embedders() -> None:
    with _CACHE_LOCK:
        _EMBEDDERS.clear()
