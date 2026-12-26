"""Chroma 向量数据库封装。

这里把文档、向量和 metadata 一起持久化到
``CHROMA_DB_DIR/chroma.sqlite3``。进程重启后可以直接查询，不需要重新向量化。
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from chromadb.api.types import (
    Documents,
    EmbeddingFunction,
    Embeddings,
    Space,
)
from chromadb.config import Settings
from chromadb.utils.embedding_functions import register_embedding_function

from app.config import config
from app.rag.embeddings import EmbeddingModel


@register_embedding_function
class BgeEmbeddingFunction(EmbeddingFunction[Documents]):
    """把项目里的 BGE-small 模型适配成 Chroma 的 EmbeddingFunction。

    - 文档：直接编码（不加指令）
    - 查询：调用 embed_query()，自动加上 BGE 的中文检索指令

    这样向量库和内存检索使用同一套向量化逻辑，检索效果保持一致。
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        model_name: str | None = None,
    ):
        # 模型延迟加载：Chroma 校验配置时可能会临时构造本类，不能让它重复加载模型
        self._embedding_model = embedding_model
        self.model_name = (
            embedding_model.model_name
            if embedding_model is not None
            else (model_name or config.EMBEDDING_MODEL)
        )

    @property
    def embedding_model(self) -> EmbeddingModel:
        if self._embedding_model is None:
            self._embedding_model = EmbeddingModel(self.model_name)
        return self._embedding_model

    @staticmethod
    def _as_list(input: Documents | str) -> List[str]:
        if isinstance(input, str):
            return [input]
        return list(input)

    def __call__(self, input: Documents) -> Embeddings:
        """文档向量化（入库时由 Chroma 调用）。"""
        embeddings = self.embedding_model.encode(
            self._as_list(input),
            is_query=False,
        )
        return [embedding for embedding in embeddings]

    def embed_query(self, input: Documents) -> Embeddings:
        """查询向量化（查询时由 Chroma 调用，会加 BGE 查询指令）。"""
        embeddings = self.embedding_model.encode(
            self._as_list(input),
            is_query=True,
        )
        return [embedding for embedding in embeddings]

    @staticmethod
    def name() -> str:
        return "bge_zh_sentence_transformer"

    def get_config(self) -> Dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(ef_config: Dict[str, Any]) -> "BgeEmbeddingFunction":
        return BgeEmbeddingFunction(model_name=ef_config["model_name"])

    def default_space(self) -> Space:
        # EmbeddingModel 输出的向量已经归一化，cosine 等价于点积
        return "cosine"

    def supported_spaces(self) -> List[Space]:
        return ["cosine", "l2", "ip"]


class VectorStore:
    """Chroma 持久化向量库（集合 = 一组向量 + 文档 + metadata）。"""

    def __init__(
        self,
        collection_name: str = "knowledge",
        db_path: str | Path | None = None,
        embedding_model: EmbeddingModel | None = None,
    ):
        """连接持久化 Chroma，并获取或创建集合。

        Args:
            collection_name: 集合名称，一个集合可以理解成一张“向量表”
            db_path: 数据库目录，默认使用 config.CHROMA_DB_DIR
            embedding_model: 可注入已经加载好的 EmbeddingModel（测试时复用）
        """
        self.db_path = Path(db_path or config.CHROMA_DB_DIR).resolve()
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # 1. 持久化客户端：数据写入 db_path/chroma.sqlite3 和 HNSW 索引文件
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(anonymized_telemetry=False),
        )

        # 2. 复用项目的 BGE-small 模型（仅加载一次）
        self.embedding_model = embedding_model or EmbeddingModel()
        self.embedding_function = BgeEmbeddingFunction(
            embedding_model=self.embedding_model
        )

        # 3. 集合使用 cosine 距离；metadata 方便在数据库浏览器里辨认
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={
                "description": "智能客服知识库（BGE-small-zh）",
                "embedding_model": self.embedding_model.model_name,
            },
        )
        self.distance_metric = self._read_distance_metric()
        print(
            f"✅ Chroma集合就绪：{collection_name}"
            f"（{self.collection.count()} 条，{self.db_path}）",
            flush=True,
        )

    @property
    def embedding_model_name(self) -> str:
        return self.embedding_model.model_name

    def _read_distance_metric(self) -> str:
        """读取已有集合实际使用的距离度量，兼容旧版本默认的 l2。"""
        configuration = getattr(self.collection, "configuration", None) or {}
        hnsw = configuration.get("hnsw") or {}
        space = hnsw.get("space")
        if space:
            return str(space)
        metadata = self.collection.metadata or {}
        return str(metadata.get("hnsw:space", "l2"))

    def _distance_to_similarity(self, distance: float) -> float:
        """把 Chroma 的 distance 换算成 [0,1] 范围内的余弦相似度。"""
        if self.distance_metric == "l2":
            # 归一化向量的平方 L2 距离 = 2 - 2*cos，因此 cos = 1 - d/2
            return 1.0 - distance / 2.0
        # cosine 和 ip 在归一化向量下：similarity = 1 - distance
        return 1.0 - distance

    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict[str, Any]] | None = None,
        ids: List[str] | None = None,
    ) -> List[str]:
        """添加文档并自动向量化。

        Args:
            documents: 文本列表
            metadatas: 与文档一一对应的 metadata 列表
            ids: 可选 ID 列表；不传则用 UUID 自动生成，避免 count 方案重号

        Returns:
            实际写入的 ID 列表
        """
        documents = list(documents or [])
        if not documents:
            return []

        if metadatas is not None:
            metadatas = list(metadatas)
            if len(metadatas) != len(documents):
                raise ValueError("documents 和 metadatas 数量必须一致")

        if ids is None:
            ids = [f"doc_{uuid.uuid4().hex}" for _ in documents]
        else:
            ids = list(ids)
            if len(ids) != len(documents):
                raise ValueError("documents 和 ids 数量必须一致")

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )
        print(f"✅ 已添加 {len(documents)} 条到Chroma", flush=True)
        return ids

    def delete(
        self,
        ids: List[str] | str | None = None,
        where: Dict[str, Any] | None = None,
    ) -> None:
        """按 ID 或 metadata 条件删除文档。"""
        if ids is None and where is None:
            raise ValueError("必须提供 ids 或 where 才能删除")
        if isinstance(ids, str):
            ids = [ids]

        kwargs: Dict[str, Any] = {}
        if ids is not None:
            kwargs["ids"] = ids
        if where is not None:
            kwargs["where"] = where
        self.collection.delete(**kwargs)

    def search(
        self,
        query: str,
        top_k: int = 3,
        where: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        """检索与 query 最相似的 top_k 条文档。

        Returns:
            [{"text", "distance", "similarity", "id", "metadata", "source"}, ...]
        """
        query = query.strip()
        current_count = self.collection.count()
        if not query or current_count == 0:
            return []

        n_results = min(max(1, int(top_k)), current_count)
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        documents = (results.get("documents") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]

        output: List[Dict[str, Any]] = []
        for index, document in enumerate(documents):
            distance = float(distances[index])
            metadata = metadatas[index] or {}
            output.append(
                {
                    "text": document,
                    "distance": distance,
                    "similarity": self._distance_to_similarity(distance),
                    "id": ids[index],
                    "metadata": metadata,
                    # 保留顶层 source，兼容引用来源 / 工具选择逻辑
                    "source": metadata.get("source", "未知来源"),
                }
            )
        return output

    def clear(self) -> int:
        """清空当前集合，返回删除的文档数量。"""
        all_ids = self.collection.get()["ids"]
        if not all_ids:
            print("ℹ️ Chroma集合已经是空的", flush=True)
            return 0
        self.collection.delete(ids=all_ids)
        print(f"✅ 已清空 {len(all_ids)} 条", flush=True)
        return len(all_ids)

    def count(self) -> int:
        """获取文档数量。"""
        return self.collection.count()

    def get_all(self) -> List[str]:
        """获取所有文档文本。"""
        return list(self.collection.get().get("documents") or [])
