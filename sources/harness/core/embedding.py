"""
本地 embedding 模型封装（v3）。

职责
----
把"文本 → 归一化向量"收敛成一个可注入的组件，与存储/检索层解耦：
- Embedder     ：真模型（默认 BAAI/bge-small-zh-v1.5），懒加载（用到模型时才加载） + 线程安全
- HashEmbedder ：确定性词袋向量（无模型依赖），单测 / 离线自检的注入点
- get_embedder()：进程级共享单例（6 个 agent 共享一份模型，避免各加载 ~400MB）

为什么直接 transformers 而不用 sentence-transformers
----------------------------------------------------
宿主 .venv 没有后者，安装会牵动 torch/transformers 版本；而 BGE 的句向量
就是"最后一层 [CLS] + L2 归一化"两行，不值得为一个 20 行的函数加依赖。

为什么懒加载
------------
懒加载（lazy loading）：不在程序启动时加载模型，而是等第一次真的要算向量时才加载。
bge-small 首次加载约 7 秒；app 启动、keyword 模式都不应付这个成本。
首次 encode 才真正加载；需要时可用 warmup() 把它挪到启动期（见 memory_backend 工厂）。

为什么延迟导入 torch / transformers
-----------------------------------
memory_store 需要 import 本模块的 Embedder 类型；若在模块顶层 import torch，
所有 import sources.memory_store 的单测都会被拖慢数秒。torch 只在
_ensure_loaded() 内部导入。

已知限制
--------
超过 max_length（512）的文本从尾部截断 —— 只编码开头，长消息的
分块编码留到 v5 的写入管线。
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
# 与 memory_store 的分词口味一致：CJK 单字 + 英文/数字词
_TOKEN_RE = re.compile(r"[一-鿿]|[A-Za-z0-9_]+")


def resolve_model_ref(model_name: str) -> str:
    """模型名或相对路径 → from_pretrained 可用的值（v3.5）。

    本机 HF 镜像对 huggingface_hub 的下载重定向不兼容，权重放在仓库
    `.models/<name>` 下更可控；配置里写相对路径时锚定仓库根目录，
    不依赖进程 cwd。目录不存在则原样返回（按 hub id 处理）。
    """
    if not model_name:
        return model_name
    if os.path.isdir(model_name):
        return os.path.abspath(model_name)
    candidate = os.path.join(_REPO_ROOT, model_name)
    return candidate if os.path.isdir(candidate) else model_name


class Embedder:
    """本地 BGE 句向量（CLS pooling + L2 归一化），懒加载 + 线程安全。

    线程模型：build_context → search_vector → encode 可能跑在 agent 的
    ThreadPoolExecutor 工作线程，同时主线程可能在 push → add → encode。
    _load_lock 保护首次加载（双重检查），_forward_lock 串行化前向。
    """
    #  没看懂这里_load_lock的使用和作用？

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
        # 注意：__init__ 只存参数，不加载任何东西（见模块 docstring）

    # ---------- 状态 ----------
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dim(self) -> int:
        """向量维度；未加载时为 0。"""
        return self._dim

    def warmup(self) -> None:
        """提前触发加载（把 ~7s 从首条消息路径挪到进程启动期）。"""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:            # 双重检查：并发首次调用只加载一次
            if self._model is not None:
                return
            # 延迟导入（见模块 docstring）：单测 import 本模块时不应载入 torch
            import torch
            from transformers import AutoModel, AutoTokenizer
            # v3.5：支持 .models/<name> 本地目录（HF 镜像下载不兼容时的落地方式）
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
        """文本 → (N, dim) float32，已 L2 归一化（点积 = 余弦相似度）。

        is_query=True 时在文本前拼 query_instruction（BGE 的检索约定：
        指令只加在 query 侧，正文不加）。
        """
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
    """确定性词袋哈希向量，接口与 Embedder 一致（鸭子类型），不依赖任何模型。

    用途：单测注入 / 离线自检 / 无模型环境的降级演示。
    用 zlib.crc32 而不是内置 hash()：后者受 PYTHONHASHSEED 影响，
    跨进程不稳定，会导致"同一文本两次运行向量不同"。
    """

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
# 6 个 agent 各自创建后端；若不共享会加载 6 份模型（内存/启动时间线性放大）。
_EMBEDDERS: Dict[Tuple, Embedder] = {}
_CACHE_LOCK = threading.Lock()

# 首次Embedder(...) 只存参数，**不加载
def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL,
                 max_length: int = DEFAULT_MAX_LENGTH,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 query_instruction: str = "",
                 local_files_only: bool = True) -> Embedder:
    """按构造参数共享 Embedder 单例。

    缓存键含全部参数（而非仅模型名）：否则"先按 A 参数建好、后来的人传
    B 参数"会静默拿到配置不对的对象。
    """
    key = (model_name, max_length, batch_size, query_instruction, local_files_only)
    with _CACHE_LOCK:
        embedder = _EMBEDDERS.get(key)
        if embedder is None:
            embedder = Embedder(model_name, max_length, batch_size,
                                query_instruction, local_files_only)
            _EMBEDDERS[key] = embedder
        return embedder


def reset_embedders() -> None:
    """清空单例缓存（单测 tearDown 用）。"""
    with _CACHE_LOCK:
        _EMBEDDERS.clear()
