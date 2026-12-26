"""基于 LangChain 的智能客服对话服务。"""

import json
from datetime import datetime
from typing import Any, Iterator, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import config
from app.core.conversation import ConversationManager
from app.prompts.system_prompts import RAG_SYSTEM_PROMPT, SYSTEM_PROMPT
from app.services.tools import TOOLS
from app.services.weather import get_weather
from app.services.web_search import web_search


class TicketInfo(BaseModel):
    """客服工单结构化字段"""

    intent: str = Field(..., description="用户意图，如查订单、产品咨询、退换货、转人工、其他")
    emotion: str = Field(..., description="用户情绪，如平静、着急、不满、满意")
    order_id: str | None = Field(None, description="订单号，没有则为空")


EXTERNAL_HINTS = (
    "最新",
    "新闻",
    "天气",
    "气温",
    "汇率",
    "股价",
    "热搜",
    "实时",
    "今天",
    "现在",
    "当前",
    "最近",
    "本周",
    "本月",
    "今年",
    "明年",
    "比赛",
    "比分",
    "发布会",
    "上映",
    "电影",
    "音乐",
    "游戏",
    "疫情",
)


class LangChainChatService:
    """
    LangChain 版对话服务：
    - ChatOpenAI 指向兼容 OpenAI 接口的 DeepSeek
    - 自动装配 system / 历史消息 / 当前问题
    - 支持 Function Calling 工具调用
    - 与 ConversationManager 共享 session 历史
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        conversation_manager: ConversationManager,
        temperature: float = 0.7,
        max_tool_rounds: int = 4,
        rag_service: Any = None,
    ):
        self.conversation_manager = conversation_manager
        self.max_tool_rounds = max(1, max_tool_rounds)
        self.rag_service = rag_service

        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
        )
        extract_llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=0,
        )
        self.extract_llm = extract_llm.with_structured_output(TicketInfo)

        self.tools = list(TOOLS)
        if config.WEB_SEARCH_ENABLED:
            self.tools.extend([web_search, get_weather])
        self.tool_map = {tool.name: tool for tool in self.tools}

    @staticmethod
    def content_to_text(content: Any) -> str:
        """把 LangChain 消息 content 统一转成字符串。"""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
            return "".join(parts)
        return str(content)

    @staticmethod
    def to_lc_messages(history: List[dict]):
        """把 ConversationManager 的字典历史转成 LangChain 消息对象"""
        result = []
        for msg in history:
            if msg["role"] == "user":
                result.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                result.append(AIMessage(content=msg["content"]))
        return result

    def _retrieve(
        self,
        message: str,
        rag_top_k: int | None = None,
    ) -> tuple[str | None, List[dict]]:
        """检索知识库；RAG 未就绪或检索异常时降级为普通聊天。"""
        if self.rag_service is None or not getattr(self.rag_service, "is_ready", False):
            return None, []

        try:
            results = self.rag_service.retrieve(message, top_k=rag_top_k)
            if not results:
                return None, []
            # 明显是实时/外部信息时，若知识库匹配度不高就不注入，
            # 避免公司简介等无关资料干扰联网搜索的回答。
            if any(hint in message for hint in EXTERNAL_HINTS):
                if results[0]["similarity"] < 0.55:
                    return None, []
            return self.rag_service.build_context(results), results
        except Exception as exc:
            print(f"⚠️ RAG 检索失败，已降级为普通聊天：{exc}")
            return None, []

    def _build_messages(self, session_id: str, message: str, rag_context: str | None):
        # 先取历史，不包含当前消息，避免当前问题重复
        history = self.conversation_manager.get_history(session_id)
        prompt = (
            RAG_SYSTEM_PROMPT.format(context=rag_context)
            if rag_context
            else SYSTEM_PROMPT
        )
        now = datetime.now()
        weekday = "一二三四五六日"[now.weekday()]
        system_prompt = (
            f"当前日期：{now.strftime('%Y-%m-%d')}（星期{weekday}）\n"
            f"当前时间：{now.strftime('%H:%M')}\n"
            "请以此时间为准理解“今天”“明天”“最近”等相对时间。\n\n"
            f"{prompt}"
        )
        return [
            SystemMessage(content=system_prompt),
            *self.to_lc_messages(history),
            HumanMessage(content=message),
        ]

    def _run_tool(
        self,
        name: str,
        args: Any,
        sources: List[dict] | None = None,
    ) -> str:
        """执行模型请求的工具，任何异常都转换成文本返回给模型。"""
        tool = self.tool_map.get(name)
        if tool is None:
            return json.dumps(
                {"error": f"未知工具: {name}"},
                ensure_ascii=False,
            )
        try:
            result = tool.invoke(args or {})
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            if name == "web_search" and sources is not None:
                self._append_web_sources(sources, text)
            if name == "get_weather" and sources is not None:
                self._append_weather_source(sources, text)
            return text
        except Exception as exc:  # 工具参数错误、数据异常等
            return json.dumps(
                {"error": f"工具 {name} 执行失败: {exc}"},
                ensure_ascii=False,
            )

    @staticmethod
    def _append_web_sources(sources: List[dict], raw_result: str):
        """从 web_search 工具输出中提取网页引用，供前端展示。"""
        try:
            payload = json.loads(raw_result)
        except (json.JSONDecodeError, TypeError):
            return

        for item in payload.get("results", []):
            url = str(item.get("url", "")).strip()
            if not url:
                continue
            if any(str(source.get("url", "")) == url for source in sources):
                continue
            sources.append(
                {
                    "type": "web",
                    "source": item.get("title") or url,
                    "url": url,
                    "text": item.get("snippet", ""),
                    "published": item.get("published", ""),
                    "provider": item.get("provider", "Bing"),
                    "similarity": None,
                }
            )

    @staticmethod
    def _filter_sources_after_web(sources: List[dict]) -> List[dict]:
        """使用联网搜索时，过滤掉明显不相关的低分知识库引用。"""
        if not any(source.get("type") == "web" for source in sources):
            return sources
        return [
            source
            for source in sources
            if source.get("type") == "web"
            or float(source.get("similarity") or 0) >= 0.6
        ]

    @staticmethod
    def _append_weather_source(sources: List[dict], raw_result: str):
        """把天气工具结果加入引用来源。"""
        try:
            payload = json.loads(raw_result)
        except (json.JSONDecodeError, TypeError):
            return
        if payload.get("error"):
            return

        city = payload.get("city") or "当前城市"
        source_name = f"Open-Meteo 天气（{city}）"
        if any(str(source.get("source", "")) == source_name for source in sources):
            return
        sources.append(
            {
                "type": "web",
                "source": source_name,
                "url": "https://open-meteo.com/",
                "text": payload.get("formatted", ""),
                "published": (payload.get("current") or {}).get("time", ""),
                "provider": "Open-Meteo",
                "similarity": None,
            }
        )

    def _select_tools(
        self,
        sources: List[dict],
        use_web_search: bool | None = None,
    ) -> list:
        """根据 RAG 结果和开关选择本轮可用工具。"""
        tools = list(self.tools)

        if any(
            str(source.get("source", "")).startswith("产品手册")
            for source in sources
        ):
            tools = [tool for tool in tools if tool.name != "lookup_product"]

        if use_web_search is False:
            tools = [
                tool
                for tool in tools
                if tool.name not in {"web_search", "get_weather"}
            ]

        return tools

    def chat_with_sources(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
        rag_top_k: int | None = None,
        use_web_search: bool | None = None,
    ) -> tuple[str, List[dict]]:
        """同步对话：返回（完整回复, 引用来源），自动完成工具调用。"""
        rag_context, sources = self._retrieve(message, rag_top_k)
        all_sources = list(sources)
        messages = self._build_messages(session_id, message, rag_context)
        llm = (
            self.llm.bind(temperature=temperature)
            if temperature is not None
            else self.llm
        )
        llm_with_tools = llm.bind_tools(
            self._select_tools(all_sources, use_web_search)
        )

        reply = ""
        for _ in range(self.max_tool_rounds):
            ai_message = llm_with_tools.invoke(messages)
            messages.append(ai_message)

            tool_calls = getattr(ai_message, "tool_calls", None) or []
            if not tool_calls:
                reply = self.content_to_text(ai_message.content)
                break

            for call in tool_calls:
                result = self._run_tool(
                    call.get("name", ""),
                    call.get("args"),
                    all_sources,
                )
                messages.append(
                    ToolMessage(
                        content=result,
                        tool_call_id=call.get("id") or "",
                        name=call.get("name"),
                    )
                )
        else:
            # 达到最大工具轮数后，要求模型给出最终答复
            ai_message = llm.invoke(messages)
            reply = self.content_to_text(ai_message.content)

        # 成功拿到回复后再保存历史，避免异常时写入半截数据
        self.conversation_manager.add_message(session_id, "user", message)
        self.conversation_manager.add_message(session_id, "assistant", reply)
        all_sources = self._filter_sources_after_web(all_sources)
        return reply, all_sources

    def chat(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
        rag_top_k: int | None = None,
        use_web_search: bool | None = None,
    ) -> str:
        """同步对话：只返回完整回复字符串（兼容旧调用）。"""
        reply, _ = self.chat_with_sources(
            session_id=session_id,
            message=message,
            temperature=temperature,
            rag_top_k=rag_top_k,
            use_web_search=use_web_search,
        )
        return reply

    def stream_chat_with_sources(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
        rag_top_k: int | None = None,
        use_web_search: bool | None = None,
    ) -> tuple[Iterator[str], List[dict]]:
        """流式对话：返回（逐块文本生成器, 引用来源）。"""
        rag_context, sources = self._retrieve(message, rag_top_k)
        all_sources = list(sources)
        messages = self._build_messages(session_id, message, rag_context)
        llm = (
            self.llm.bind(temperature=temperature)
            if temperature is not None
            else self.llm
        )
        llm_with_tools = llm.bind_tools(
            self._select_tools(all_sources, use_web_search)
        )

        def generate():
            full_reply = ""
            for _ in range(self.max_tool_rounds):
                ai_chunk = None
                for chunk in llm_with_tools.stream(messages):
                    ai_chunk = chunk if ai_chunk is None else ai_chunk + chunk
                    text = self.content_to_text(chunk.content)
                    if text:
                        full_reply += text
                        yield text

                if ai_chunk is None:
                    break

                tool_calls = getattr(ai_chunk, "tool_calls", None) or []
                if not tool_calls:
                    break

                messages.append(ai_chunk)
                for call in tool_calls:
                    result = self._run_tool(
                        call.get("name", ""),
                        call.get("args"),
                        all_sources,
                    )
                    messages.append(
                        ToolMessage(
                            content=result,
                            tool_call_id=call.get("id") or "",
                            name=call.get("name"),
                        )
                    )
            else:
                # 达到最大工具轮数后，要求模型给出最终答复
                for chunk in llm.stream(messages):
                    text = self.content_to_text(chunk.content)
                    if text:
                        full_reply += text
                        yield text

            # 生成结束后再保存，避免异常时写入半截回复
            self.conversation_manager.add_message(session_id, "user", message)
            self.conversation_manager.add_message(
                session_id,
                "assistant",
                full_reply,
            )
            all_sources[:] = self._filter_sources_after_web(all_sources)

        return generate(), all_sources

    def stream_chat(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
        rag_top_k: int | None = None,
        use_web_search: bool | None = None,
    ) -> Iterator[str]:
        """流式对话：只产出文本块（兼容旧调用）。"""
        generator, _ = self.stream_chat_with_sources(
            session_id=session_id,
            message=message,
            temperature=temperature,
            rag_top_k=rag_top_k,
            use_web_search=use_web_search,
        )
        yield from generator

    def extract(self, text: str) -> TicketInfo:
        """结构化抽取：将用户文本抽取成工单字段"""
        result = self.extract_llm.invoke([
            (
                "system",
                "你是客服工单信息抽取助手。请从用户消息中抽取 intent、emotion 和 "
                "order_id；如果没有订单号，order_id 必须为 null。",
            ),
            ("human", text),
        ])
        if isinstance(result, TicketInfo):
            return result
        return TicketInfo(**result)
