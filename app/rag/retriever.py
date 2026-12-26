"""
检索器：根据问题检索最相关的文档
"""
from typing import Dict, List

import numpy as np

try:
    from app.rag.embeddings import EmbeddingModel
    from app.rag.knowledge_base import KnowledgeBase
except ModuleNotFoundError as exc:
    if exc.name != "app":
        raise
    from rag.embeddings import EmbeddingModel
    from rag.knowledge_base import KnowledgeBase


class Retriever:
    """检索器：把查询向量与知识库向量逐一比较，返回相似度最高的 top_k 条"""

    def __init__(self, embedding_model: EmbeddingModel, knowledge_base: KnowledgeBase):
        self.embed_model = embedding_model
        self.kb = knowledge_base

    def build_index(self):
        """构建索引：向量化所有文档"""
        docs = self.kb.get_all()
        if docs:
            embeddings = self.embed_model.encode(docs)
            self.kb.set_embeddings(embeddings)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """检索最相关的 k 条文档，返回 [{"text": ..., "similarity": ...}, ...]"""
        if self.kb.embeddings is None or len(self.kb.embeddings) != len(self.kb.documents):
            self.build_index()
        if self.kb.embeddings is None or len(self.kb.embeddings) == 0:
            return []

        # 1. 查询向量（BGE 需要加查询指令前缀）
        query_vec = self.embed_model.encode_one(query, is_query=True)

        # 2. 逐个计算相似度
        similarities = []
        for i, kb_vec in enumerate(self.kb.embeddings):
            sim = self.embed_model.similarity(query_vec, kb_vec)
            similarities.append((i, sim))

        # 3. 按相似度从高到低排序
        similarities.sort(key=lambda x: x[1], reverse=True)

        # 4. 取 top_k 条，组装结果
        metadatas = self.kb.get_metadatas()
        results = []
        for i, sim in similarities[:top_k]:
            results.append({
                "text": self.kb.documents[i],
                "similarity": sim,
                "metadata": metadatas[i] if i < len(metadatas) else {},
            })
        return results

    def build_embedding_metadata(self, include_full_embedding: bool = False) -> List[Dict]:
        """生成向量知识库的 embedding_metadata 数据。

        每条记录包含知识来源、chunk 编号、文本以及向量维度 / 范数 / 前 8 维预览。
        `include_full_embedding=True` 时额外附带完整向量，适合导出 JSON 做作业截图。
        """
        if (
            self.kb.embeddings is None
            or len(self.kb.embeddings) != len(self.kb.documents)
        ):
            self.build_index()
        if self.kb.embeddings is None or len(self.kb.embeddings) == 0:
            return []

        metadatas = self.kb.get_metadatas()
        model_name = getattr(self.embed_model, "model_name", "unknown")
        records: List[Dict] = []
        for i, (doc, vec) in enumerate(zip(self.kb.documents, self.kb.embeddings)):
            meta = (
                dict(metadatas[i])
                if i < len(metadatas)
                else {
                    "doc_id": f"doc_{i:03d}",
                    "chunk_id": i,
                    "source": "unknown",
                    "source_type": "unknown",
                    "char_count": len(doc),
                }
            )
            vec_arr = np.asarray(vec, dtype=float)
            record = {
                **meta,
                "text": doc,
                "embedding_model": model_name,
                "embedding_dim": int(vec_arr.shape[0]),
                "embedding_norm": round(float(np.linalg.norm(vec_arr)), 4),
                "embedding_preview": [round(float(x), 4) for x in vec_arr[:8]],
            }
            if include_full_embedding:
                record["embedding"] = [round(float(x), 6) for x in vec_arr]
            records.append(record)
        return records
