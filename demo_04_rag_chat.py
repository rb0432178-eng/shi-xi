"""Demo 4：多轮 RAG 对话（Chroma 检索 + 会话历史 + 工具调用）"""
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

    conversation_manager = ConversationManager(max_history=config.MAX_HISTORY)
    try:
        rag_service = RagService.from_config()
        print(f"Chroma RAG 可用：{rag_service.is_ready} | 知识片段：{rag_service.knowledge_count}")
    except Exception as exc:
        rag_service = None
        print(f"RAG 初始化失败（将降级普通聊天）：{exc}")

    chat_service = LangChainChatService(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        model=config.DEEPSEEK_MODEL,
        conversation_manager=conversation_manager,
        temperature=0.3,
        max_tool_rounds=config.MAX_TOOL_ROUNDS,
        rag_service=rag_service,
    )

    session_id = "demo04-multi-turn"
    queries = ["怎么退货？", "那退款要多久？", "会员退货有优惠吗？"]

    for query in queries:
        print("\n" + "=" * 70)
        print(f"你：{query}")
        print("=" * 70)
        reply, sources = chat_service.chat_with_sources(
            session_id=session_id,
            message=query,
            temperature=0.3,
        )
        print(f"小秋秋：{reply}")
        if sources:
            print("\n引用来源：")
            for i, src in enumerate(sources, 1):
                print(
                    f"  [{i}] 《{Path(str(src.get('source', '知识库'))).stem}》 "
                    f"similarity={src.get('similarity')}"
                )


if __name__ == "__main__":
    main()
