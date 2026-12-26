"""Embedding 模型封装。

所有配置走 app/config.py；config 会先设置 HF_ENDPOINT，再导入
sentence-transformers，避免 HuggingFace 下载超时。
"""

from app.config import config  # noqa: F401  # 必须最先导入，用于设置 HF_ENDPOINT

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Embedding 模型封装类（支持 BGE 查询指令前缀）。"""

    # BGE 查询指令前缀：短问题检索长文档时使用
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        print(f"正在加载 Embedding 模型：{self.model_name}", flush=True)
        self.model = SentenceTransformer(self.model_name)
        print("Embedding 模型加载完成！", flush=True)

    def encode(self, texts, is_query: bool = False):
        """
        将文本列表向量化。

        Args:
            texts: 文本或文本列表
            is_query: 是否为查询（查询需要加 BGE 指令前缀）

        Returns:
            numpy 数组：shape=(文本数, 向量维度)，已归一化
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if is_query:
            texts = [self.QUERY_INSTRUCTION + text for text in texts]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_one(self, text: str, is_query: bool = False):
        """将单条文本向量化，返回一维向量。"""
        return self.encode([text], is_query=is_query)[0]

    def similarity(self, a, b) -> float:
        """计算两个已归一化向量的余弦相似度（直接点积）。"""
        return float(np.dot(a, b))

    @property
    def dimension(self) -> int:
        """向量维度。"""
        return int(self.model.get_sentence_embedding_dimension())
