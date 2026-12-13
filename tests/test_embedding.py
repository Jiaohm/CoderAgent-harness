"""
v3 embedding 组件测试。

默认**不加载真模型**（快、离线）；真实模型用例用环境变量开启：
    MYMEM_TEST_REAL_EMBED=1 python -m unittest tests.test_embedding
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # Add project root to Python path
from sources.harness.core.embedding import (Embedder, HashEmbedder, get_embedder,
                               reset_embedders)


class TestHashEmbedder(unittest.TestCase):
    """哈希词袋：单测与离线环境的稳定注入点。"""

    def setUp(self):
        self.embedder = HashEmbedder()

    def test_deterministic(self):
        """同一文本两次编码必须一致（crc32 而非 PYTHONHASHSEED 影响的 hash）。"""
        a = self.embedder.encode(["我喜欢美式咖啡"])
        b = self.embedder.encode(["我喜欢美式咖啡"])
        np.testing.assert_array_equal(a, b)

    def test_normalized(self):
        v = self.embedder.encode(["hello 世界", "第二段文本"])
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), [1.0, 1.0], atol=1e-6)

    def test_overlap_similarity(self):
        """共享词越多越相似：咖啡句 > 无关句。"""
        q = self.embedder.encode_one("咖啡")
        close = self.embedder.encode_one("我爱喝咖啡")
        far = self.embedder.encode_one("今天天气不错")
        self.assertGreater(float(q @ close), float(q @ far))

    def test_empty_input(self):
        self.assertEqual(self.embedder.encode([]).shape, (0, HashEmbedder.dim))
        v = self.embedder.encode([""])       # 空文本不除零
        self.assertEqual(np.linalg.norm(v[0]), 0.0)


class TestSingletonCache(unittest.TestCase):
    """get_embedder 共享单例：同一份参数同一对象，参数不同不同对象。"""

    def tearDown(self):
        reset_embedders()

    def test_same_params_same_object(self):
        self.assertIs(get_embedder(), get_embedder())
        self.assertIs(get_embedder("m/a", query_instruction="x"),
                      get_embedder("m/a", query_instruction="x"))

    def test_different_params_different_object(self):
        self.assertIsNot(get_embedder("m/a"), get_embedder("m/b"))
        self.assertIsNot(get_embedder("m/a", query_instruction="x"),
                         get_embedder("m/a", query_instruction="y"))

    def test_reset_clears_cache(self):
        first = get_embedder()
        reset_embedders()
        self.assertIsNot(first, get_embedder())

    def test_construction_does_not_load_model(self):
        """构造 Embedder 不得触发加载（懒加载是 app 启动零成本的前提）。"""
        embedder = Embedder("BAAI/不存在的模型-仅用于验证不加载")
        self.assertFalse(embedder.is_loaded)
        self.assertEqual(embedder.dim, 0)


@unittest.skipUnless(os.getenv("MYMEM_TEST_REAL_EMBED") == "1",
                     "需要本地 bge 缓存；设 MYMEM_TEST_REAL_EMBED=1 开启")
class TestRealEmbedder(unittest.TestCase):
    """真实模型（bge-small-zh-v1.5）冒烟：形状/归一化/语义排序。"""

    @classmethod
    def setUpClass(cls):
        cls.embedder = get_embedder()
        cls.embedder.warmup()

    def test_shape_and_norm(self):
        v = self.embedder.encode(["我喜欢美式咖啡", "今天天气不错"])
        self.assertEqual(v.shape, (2, 512))
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), [1.0, 1.0], atol=1e-5)

    def test_semantic_ranking(self):
        """v3 的核心假设：字面无交集也能语义召回（v2 bigram 的盲区）。"""
        q = self.embedder.encode_one("我喜欢喝什么", is_query=True)
        docs = ["我爱喝咖啡", "今天天气不错", "帮我写一个快速排序"]
        sims = self.embedder.encode(docs) @ q
        self.assertEqual(int(np.argmax(sims)), 0)


if __name__ == '__main__':
    unittest.main()
