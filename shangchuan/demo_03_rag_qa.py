"""Demo 3：RAG 问答（Chroma 向量检索 + 大模型生成）"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import config
from app.core.conversation import ConversationManager
from app.services.langchain_service import LangChainChatService
from app.services.rag_service import RagService


def main():
    if not config.validate():
        print("请先在 .env 中配置 DEEPSEEK_API_KEY")
        return

    print("正在初始化 Chroma 知识库...")
    rag_service = RagService.from_config()
    print(
        f"Chroma 就绪：{rag_service.is_ready} | "
        f"知识片段：{rag_service.knowledge_count} | "
        f"Embedding：{rag_service.embedding_model_name}"
    )

    conversation_manager = ConversationManager(max_history=config.MAX_HISTORY)
    llm_service = LangChainChatService(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        model=config.DEEPSEEK_MODEL,
        conversation_manager=conversation_manager,
        temperature=0.3,
        max_tool_rounds=config.MAX_TOOL_ROUNDS,
        rag_service=rag_service,
    )

    queries = ["怎么退货？", "发货要多久？", "会员有什么优惠？", "保修期多久？"]
    for query in queries:
        print("\n" + "=" * 70)
        print(f"用户：{query}")
        print("=" * 70)
        reply, sources = llm_service.chat_with_sources(
            session_id="demo03",
            message=query,
            temperature=0.3,
        )
        print(f"\n回答：{reply}")
        if sources:
            print("\n引用来源：")
            for i, src in enumerate(sources, 1):
                print(
                    f"  [{i}] 《{Path(str(src.get('source', '知识库'))).stem}》 "
                    f"similarity={src.get('similarity')} | {src.get('text', '')[:50]}"
                )


if __name__ == "__main__":
    main()
