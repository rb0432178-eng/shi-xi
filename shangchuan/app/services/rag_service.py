"""RAG 业务服务：从 Chroma 检索知识，并拼接给大模型的上下文。"""

from typing import Dict, List

from app.config import config
from app.rag.knowledge_base import KnowledgeBase
from app.rag.vector_store import VectorStore


class RagService:
    """Chroma 版 RAG 服务。

    首次启动把知识库写入 Chroma，后续启动直接读取持久化向量。
    """

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = 3,
        min_similarity: float = 0.35,
    ):
        self.vector_store = vector_store
        self.top_k = max(1, top_k)
        self.min_similarity = min_similarity

    @classmethod
    def _sync_knowledge_base(cls, vector_store: VectorStore) -> int:
        """从知识库目录重新同步到 Chroma。"""
        knowledge_base = KnowledgeBase()
        loaded = knowledge_base.load_from_directory()
        if loaded == 0:
            raise RuntimeError("知识库为空，请检查 app/knowledge_base 目录")

        vector_store.clear()
        vector_store.add_documents(
            knowledge_base.get_all(),
            metadatas=knowledge_base.get_metadatas(),
        )
        return loaded

    @classmethod
    def from_config(
        cls,
        top_k: int | None = None,
        min_similarity: float | None = None,
        rebuild: bool = False,
    ) -> "RagService":
        """按 .env 配置初始化 RAG 服务。

        只有在 Chroma 为空或显式要求 rebuild 时才重新向量化；正常情况下，
        重启进程后直接读取已有向量，实现“一次构建，多次复用”。
        """
        vector_store = VectorStore(collection_name=config.CHROMA_COLLECTION)
        current_count = vector_store.count()

        if rebuild or current_count == 0:
            cls._sync_knowledge_base(vector_store)
        else:
            print(
                f"♻️ Chroma中已有 {current_count} 条向量，跳过重新向量化",
                flush=True,
            )

        if vector_store.count() == 0:
            raise RuntimeError("Chroma向量库为空，知识库同步失败")

        return cls(
            vector_store=vector_store,
            top_k=config.RAG_TOP_K if top_k is None else top_k,
            min_similarity=(
                config.RAG_MIN_SIMILARITY
                if min_similarity is None
                else min_similarity
            ),
        )

    @property
    def is_ready(self) -> bool:
        """Chroma 中有向量即可检索。"""
        return self.vector_store.count() > 0

    @property
    def knowledge_count(self) -> int:
        return self.vector_store.count()

    @property
    def embedding_model_name(self) -> str:
        return self.vector_store.embedding_model_name

    def retrieve(self, query: str, top_k: int | None = None) -> List[Dict]:
        """从 Chroma 检索与 query 相关的知识，过滤低相似度结果。"""
        if not self.is_ready or not query.strip():
            return []

        results = self.vector_store.search(
            query,
            top_k=self.top_k if top_k is None else max(1, top_k),
        )
        results = [
            result
            for result in results
            if result["similarity"] >= self.min_similarity
        ]
        if not results:
            return []

        # 只保留与最高分接近的结果，避免把明显不相关的文档放进引用来源
        best = results[0]["similarity"]
        return [
            result
            for result in results
            if result["similarity"] >= best * 0.9
        ]

    @staticmethod
    def build_context(results: List[Dict]) -> str:
        """把检索结果拼成给大模型看的参考资料。"""
        return "\n".join(
            f"[资料{index}] {result['text']}"
            for index, result in enumerate(results, start=1)
        )

    def status(self) -> Dict:
        return {
            "ready": self.is_ready,
            "knowledge_count": self.knowledge_count,
            "embedding_model": self.embedding_model_name,
            "vector_store": "Chroma",
            "collection": self.vector_store.collection_name,
            "chroma_db_dir": str(self.vector_store.db_path),
            "distance_metric": self.vector_store.distance_metric,
            "top_k": self.top_k,
            "min_similarity": self.min_similarity,
        }
