"""RAG 模块：按需延迟导出，避免缺少重依赖时影响普通聊天。"""

from importlib import import_module

_EXPORTS = {
    "EmbeddingModel": ("app.rag.embeddings", "EmbeddingModel"),
    "KnowledgeBase": ("app.rag.knowledge_base", "KnowledgeBase"),
    "Retriever": ("app.rag.retriever", "Retriever"),
    "VectorStore": ("app.rag.vector_store", "VectorStore"),
    "BgeEmbeddingFunction": ("app.rag.vector_store", "BgeEmbeddingFunction"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
