"""智能客服系统后端入口。"""

import json
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import config
from app.core.conversation import ConversationManager
from app.services.langchain_service import LangChainChatService
from app.services.web_search import WebSearchService

# 对话历史管理器：按 session_id 隔离
conversation_manager = ConversationManager(max_history=config.MAX_HISTORY)

# RAG 服务：加载或向量化失败时自动降级为普通聊天
rag_service = None
if config.RAG_ENABLED:
    try:
        from app.services.rag_service import RagService

        rag_service = RagService.from_config()
        print(
            f"✅ RAG 知识库已加载：{rag_service.knowledge_count} 条知识 | "
            f"Embedding：{rag_service.embedding_model_name}",
            flush=True,
        )
    except Exception as exc:
        rag_service = None
        print(
            f"⚠️ RAG 初始化失败，已降级为普通聊天：{type(exc).__name__}: {exc}",
            flush=True,
        )

# LangChain 对话服务
langchain_service: LangChainChatService | None
if config.DEEPSEEK_API_KEY:
    langchain_service = LangChainChatService(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        model=config.DEEPSEEK_MODEL,
        conversation_manager=conversation_manager,
        temperature=config.DEFAULT_TEMPERATURE,
        max_tool_rounds=config.MAX_TOOL_ROUNDS,
        rag_service=rag_service,
    )
else:
    langchain_service = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    if langchain_service is not None:
        print("✅ DeepSeek API 配置成功")
        print(f"🚀 大模型：{config.DEEPSEEK_MODEL} | 服务地址：{config.DEEPSEEK_BASE_URL}")
    else:
        print("⚠️ 未设置 DEEPSEEK_API_KEY，请在项目根目录 .env 中配置")
    if rag_service is not None:
        print(
            f"📚 RAG 已启用：{rag_service.knowledge_count} 条知识，"
            f"向量库=Chroma/{config.CHROMA_COLLECTION}，"
            f"Top-K={config.RAG_TOP_K}"
        )
    else:
        print("⚠️ RAG 未启用：使用普通聊天模式")
    if config.WEB_SEARCH_ENABLED:
        print("🌐 联网搜索已启用：Bing RSS")
        print("🌤️ 天气查询已启用：Open-Meteo")
    else:
        print("⚠️ 联网搜索未启用")
    yield


app = FastAPI(
    title="智能客服系统",
    description=(
        "FastAPI + DeepSeek + LangChain + Function Calling + "
        "RAG（Chroma） + Streamlit"
    ),
    version="6.0.0",
    lifespan=lifespan,
)

# 允许本地前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        f"http://localhost:{config.FRONTEND_PORT}",
        f"http://127.0.0.1:{config.FRONTEND_PORT}",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """对话请求体"""

    message: str = Field(..., min_length=1, max_length=1000, description="用户消息")
    session_id: str | None = Field(None, description="会话ID，可选")
    temperature: float = Field(
        config.DEFAULT_TEMPERATURE,
        ge=0,
        le=2,
        description="温度参数",
    )
    rag_top_k: int | None = Field(
        None,
        ge=1,
        le=10,
        description="本次知识库检索返回条数，不传则使用服务默认值",
    )
    use_web_search: bool | None = Field(
        None,
        description="是否允许本轮调用联网搜索，不传则使用服务默认值",
    )


class ExtractRequest(BaseModel):
    """结构化抽取请求体"""

    text: str = Field(..., min_length=1, max_length=1000, description="待抽取文本")


def success_response(data=None, msg="success"):
    """统一成功响应：code=0"""
    return {"code": 0, "msg": msg, "data": data}


def error_response(code: int, msg: str, data=None):
    """统一错误响应：code 非 0"""
    return {"code": code, "msg": msg, "data": data}


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Pydantic 参数校验失败 → 400 统一结构"""
    errors = [
        {"field": ".".join(str(x) for x in e["loc"]), "msg": e["msg"]}
        for e in exc.errors()
    ]
    return JSONResponse(
        status_code=400,
        content=error_response(400, "请求参数校验失败", errors),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """主动抛出的 HTTPException → 统一结构"""
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(exc.status_code, str(exc.detail)),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """未知异常 → 500 统一结构"""
    return JSONResponse(
        status_code=500,
        content=error_response(500, f"服务器内部错误: {str(exc)}"),
    )


@app.get("/")
def root():
    return success_response(
        data={
            "service": "智能客服系统",
            "version": "6.0.0",
            "status": "running",
            "rag_enabled": rag_service is not None,
        }
    )


@app.get("/health")
def health():
    return success_response(
        data={
            "status": "healthy",
            "model": config.DEEPSEEK_MODEL,
            "api_key_configured": langchain_service is not None,
            "active_sessions": conversation_manager.get_session_count(),
            "rag_enabled": rag_service is not None,
            "knowledge_count": rag_service.knowledge_count if rag_service else 0,
            "embedding_model": config.EMBEDDING_MODEL,
            "vector_store": "Chroma",
            "vector_collection": config.CHROMA_COLLECTION,
            "rag_top_k": config.RAG_TOP_K,
            "rag_min_similarity": config.RAG_MIN_SIMILARITY,
            "web_search_enabled": config.WEB_SEARCH_ENABLED,
            "web_search_provider": "Bing RSS",
            "weather_enabled": config.WEB_SEARCH_ENABLED,
            "weather_provider": "Open-Meteo",
        }
    )


@app.get("/api/rag/search")
def rag_search(
    query: str = Query(..., min_length=1, description="检索问题"),
    top_k: int = Query(3, ge=1, le=10, description="返回条数"),
):
    """知识库检索接口，便于验收 RAG 检索效果。"""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG 服务未启用或初始化失败")

    try:
        results = rag_service.retrieve(query, top_k=top_k)
        return success_response(
            data={
                "query": query,
                "results": results,
                "knowledge_count": rag_service.knowledge_count,
                "embedding_model": config.EMBEDDING_MODEL,
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"知识库检索失败: {exc}") from exc


@app.get("/api/web/search")
def web_search_api(
    query: str = Query(..., min_length=1, description="搜索关键词"),
    max_results: int = Query(5, ge=1, le=10, description="返回条数"),
):
    """联网搜索接口：便于单独验收联网搜索效果。"""
    if not config.WEB_SEARCH_ENABLED:
        raise HTTPException(status_code=400, detail="联网搜索未启用")

    try:
        results = WebSearchService(max_results=max_results).search(query)
        return success_response(
            data={
                "query": query,
                "results": results,
                "provider": "Bing RSS",
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"联网搜索失败: {exc}") from exc


@app.post("/api/rag/reload")
def rag_reload():
    """重新加载知识库（修改知识库文件后无需重启后端）。"""
    global rag_service, langchain_service

    if not config.RAG_ENABLED:
        raise HTTPException(status_code=400, detail="RAG 未启用")

    try:
        from app.services.rag_service import RagService

        new_service = RagService.from_config(rebuild=True)
        rag_service = new_service
        if langchain_service is not None:
            langchain_service.rag_service = new_service
        return success_response(
            data=new_service.status(),
            msg="知识库已重新同步到 Chroma",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"知识库重新加载失败: {exc}",
        ) from exc


@app.post("/api/chat")
def chat_api(request: ChatRequest):
    """同步对话接口。"""
    if langchain_service is None:
        raise HTTPException(
            status_code=500,
            detail="LangChain 服务未初始化，请检查 DEEPSEEK_API_KEY",
        )

    session_id = request.session_id or str(uuid.uuid4())

    try:
        reply, sources = langchain_service.chat_with_sources(
            session_id=session_id,
            message=request.message,
            temperature=request.temperature,
            rag_top_k=request.rag_top_k,
            use_web_search=request.use_web_search,
        )
        return success_response(
            data={
                "reply": reply,
                "session_id": session_id,
                "sources": sources,
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"对话服务异常: {exc}") from exc


@app.post("/api/extract")
def extract_api(request: ExtractRequest):
    """结构化字段抽取接口：把用户文本抽取成工单字段。"""
    if langchain_service is None:
        raise HTTPException(
            status_code=500,
            detail="LangChain 服务未初始化，请检查 DEEPSEEK_API_KEY",
        )

    try:
        ticket = langchain_service.extract(request.text)
        return success_response(data=ticket.model_dump())
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"结构化抽取异常: {exc}",
        ) from exc


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    """流式对话接口：SSE 逐块返回。"""
    if langchain_service is None:
        raise HTTPException(status_code=500, detail="LangChain 服务未初始化")

    session_id = request.session_id or str(uuid.uuid4())

    def generate():
        sources = []
        try:
            chunks, sources = langchain_service.stream_chat_with_sources(
                session_id=session_id,
                message=request.message,
                temperature=request.temperature,
                rag_top_k=request.rag_top_k,
                use_web_search=request.use_web_search,
            )
            for chunk in chunks:
                payload = {"content": chunk, "done": False}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            done_payload = {
                "content": "[DONE]",
                "done": True,
                "session_id": session_id,
                "sources": sources,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_payload = {
                "content": f"❌ 流式对话异常: {exc}",
                "done": True,
                "session_id": session_id,
                "sources": sources,
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.api_route("/api/chat/reset", methods=["GET", "POST"])
def reset_chat(session_id: str = Query("default", description="要重置的会话ID")):
    """清空指定 session 的对话历史。"""
    conversation_manager.clear_session(session_id)
    return success_response(
        data={"session_id": session_id},
        msg="会话历史已重置",
    )


if __name__ == "__main__":
    if langchain_service is None:
        print("⚠️ 请先在项目根目录 .env 中配置 DEEPSEEK_API_KEY")
    else:
        print("✅ DeepSeek + LangChain + RAG（Chroma）配置成功")
        print(f"🚀 启动服务：uvicorn app.main:app --reload --port {config.PORT}")
    uvicorn.run(app, host=config.HOST, port=config.PORT)
