"""Streamlit 前端：万圣节主题 + 流式对话 + Chroma RAG 引用展示。"""

import base64
import json
import uuid
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

import os  # noqa: E402

API_BASE_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
BACKGROUND_IMAGE = Path(__file__).resolve().parent / "assets" / "background.jpg"
HALLOWEEN_PHYSICS_HTML = Path(__file__).resolve().parent / "halloween_physics.html"

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="🎃 万圣节重生系统",
    page_icon="💬",
    layout="centered",
)


@st.cache_data(show_spinner=False)
def build_background_css(image_path: str, image_mtime: float) -> str:
    """读取本地背景图并生成整页 CSS；按文件路径和修改时间缓存结果。"""
    path = Path(image_path)
    if not path.exists():
        return ""

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"""
<style>
.stApp {{
    background-image:
        radial-gradient(circle at 12% 8%, rgba(255, 138, 0, 0.20), transparent 32%),
        radial-gradient(circle at 88% 18%, rgba(161, 72, 255, 0.22), transparent 40%),
        linear-gradient(rgba(20, 8, 28, 0.32), rgba(8, 3, 14, 0.58)),
        url("data:image/jpeg;base64,{encoded}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}
@keyframes halloweenGlow {{
    0%, 100% {{
        text-shadow: 0 0 10px rgba(255, 138, 0, 0.5), 0 2px 10px rgba(0, 0, 0, 0.7);
    }}
    50% {{
        text-shadow: 0 0 22px rgba(180, 90, 255, 0.6), 0 2px 10px rgba(0, 0, 0, 0.7);
    }}
}}
.stApp h1 {{
    color: #ffb347 !important;
    animation: halloweenGlow 3.5s ease-in-out infinite;
}}
[data-testid="stHeader"] {{
    background: transparent;
}}
[data-testid="stSidebar"] {{
    background: rgba(28, 10, 40, 0.58) !important;
    border-right: 1px solid rgba(255, 138, 0, 0.30);
    backdrop-filter: blur(12px);
}}
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] {{
    background: transparent !important;
}}
[data-testid="stSidebar"] h3 {{
    color: #ffb347 !important;
}}
[data-testid="stSidebar"] * {{
    color: #ffe9d6;
}}
[data-testid="stSidebar"] code {{
    background: rgba(62, 22, 82, 0.85) !important;
    color: #ffb347 !important;
    padding: 0.12rem 0.4rem;
    border-radius: 6px;
    font-size: 0.95em;
}}
[data-testid="stSidebar"] button {{
    background: rgba(48, 18, 64, 0.78) !important;
    border: 1px solid rgba(255, 138, 0, 0.40) !important;
    border-radius: 10px !important;
}}
[data-testid="stSidebar"] button:hover {{
    background: rgba(105, 38, 24, 0.88) !important;
    border-color: #ffb347 !important;
}}
[data-testid="stSidebar"] button * {{
    color: #ffe9d6 !important;
    fill: #ffe9d6 !important;
}}
[data-testid="stSidebar"] [data-testid="stAlertContainer"] {{
    background: rgba(38, 14, 54, 0.85) !important;
    border: 1px solid rgba(255, 138, 0, 0.40) !important;
    border-radius: 10px !important;
}}
[data-testid="stSidebar"] [data-testid="stAlertContainer"] *,
[data-testid="stSidebar"] [data-testid^="stAlertContent"] {{
    background: transparent !important;
    color: #ffe9d6 !important;
}}
[data-testid="stSidebar"] hr {{
    border-color: rgba(255, 138, 0, 0.28);
}}
.stApp h1, .stApp h3, .stApp p, .stApp .stMarkdown, .stApp .stCaption,
.stApp label, .stApp [data-testid="stMarkdownContainer"] {{
    color: #ffe9d6;
}}
[data-testid="stChatMessage"] {{
    background: rgba(32, 12, 46, 0.68);
    border: 1px solid rgba(255, 138, 0, 0.30);
    border-radius: 16px;
    padding: 0.85rem 1rem;
    backdrop-filter: blur(6px);
    box-shadow: 0 0 18px rgba(120, 50, 180, 0.12);
}}
[data-testid="stChatMessage"] p {{
    color: #fff3e0 !important;
}}
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"],
[id="Bottom"] {{
    background: transparent !important;
}}
[data-testid="stChatInput"] {{
    background: transparent !important;
    border: none !important;
}}
[data-testid="stChatInput"] > div {{
    background: rgba(30, 10, 42, 0.88) !important;
    border: 1px solid rgba(255, 138, 0, 0.50) !important;
    border-radius: 14px !important;
}}
[data-testid="stChatInput"] > div:focus-within {{
    border-color: #ffb347 !important;
    box-shadow: 0 0 16px rgba(255, 138, 0, 0.25);
}}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {{
    background: transparent !important;
    color: #fff3e0 !important;
    -webkit-text-fill-color: #fff3e0 !important;
}}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInputTextArea"]::placeholder {{
    color: rgba(255, 220, 180, 0.65) !important;
    -webkit-text-fill-color: rgba(255, 220, 180, 0.65) !important;
    opacity: 1 !important;
}}
[data-testid="stChatInput"] button svg {{
    fill: #ffb347 !important;
}}
</style>
"""


def apply_background():
    """把本地图片设为整个 Streamlit 页面的背景，并压暗以保证文字可读。"""
    mtime = BACKGROUND_IMAGE.stat().st_mtime if BACKGROUND_IMAGE.exists() else 0.0
    css = build_background_css(str(BACKGROUND_IMAGE), mtime)
    if css:
        st.markdown(css, unsafe_allow_html=True)


apply_background()


def inject_halloween_physics():
    """注入万圣节物理挂坠与 Q 弹南瓜（DOM + JS 覆盖层）。"""
    if not HALLOWEEN_PHYSICS_HTML.exists():
        return
    # height 必须为正整数；物理脚本会把自身所在的隐藏 iframe 折叠掉
    st.iframe(HALLOWEEN_PHYSICS_HTML, height=1)


inject_halloween_physics()


def render_sources(sources, rag_used: bool = False):
    """在回答下方展示引用来源，兼容知识库片段与联网搜索结果。"""
    if not sources:
        return

    has_web = any(isinstance(src, dict) and src.get("type") == "web" for src in sources)
    label = "📚 引用来源（RAG 检索）" if rag_used else "📚 引用来源"
    if has_web:
        label += " / 联网"

    with st.expander(f"{label} · {len(sources)} 条", expanded=True):
        for i, src in enumerate(sources, 1):
            if not isinstance(src, dict):
                st.markdown(f"{i}. {src}")
                continue

            if src.get("type") == "web":
                title = src.get("title") or src.get("source") or "网页结果"
                url = src.get("url") or ""
                provider = src.get("provider") or ""
                published = src.get("published") or ""
                text = src.get("text") or ""
                if url:
                    st.markdown(f"{i}. [{title}]({url})")
                else:
                    st.markdown(f"{i}. {title}")
                meta = " · ".join(part for part in (provider, published) if part)
                if meta:
                    st.caption(meta)
                if text:
                    st.caption(text[:500])
            else:
                source_name = src.get("source") or "知识库"
                stem = Path(source_name).stem
                similarity = src.get("similarity")
                score = f" · 相似度 {float(similarity):.3f}" if similarity is not None else ""
                text = src.get("text") or ""
                st.markdown(f"{i}. **《{stem}》**{score}")
                if text:
                    st.markdown(text)


# ---------- 标题 ----------
st.title("🎃 万圣节重生系统")
st.caption("👻 万圣节限定 · DeepSeek + LangChain + Chroma RAG + 联网搜索/工具调用")


# ---------- 初始化会话状态 ----------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "🎃 万圣节快乐！我是智能客服小秋秋，很高兴为您服务！\n\n"
                "我可以帮您：\n"
                "📦 查询订单状态\n"
                "📱 查询产品信息\n"
                "🔧 处理退换货\n"
                "🌐 搜索实时资讯 / 查询天气\n"
                "📞 转接人工客服"
            ),
        }
    ]

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def request_stream(prompt: str, placeholder, top_k: int, temperature: float, use_web_search: bool):
    """调用流式接口，边接收边刷新占位区域，返回（完整回复, 引用来源）。"""
    full_response = ""
    sources = []
    payload = {
        "message": prompt,
        "session_id": st.session_state.session_id,
        "temperature": temperature,
        "rag_top_k": top_k,
        "use_web_search": use_web_search,
    }

    with requests.post(
        f"{API_BASE_URL}/api/chat/stream",
        json=payload,
        stream=True,
        timeout=(10, 180),
    ) as response:
        if response.status_code != 200:
            try:
                error_result = response.json()
                detail = error_result.get("msg") or error_result.get("detail") or response.text
            except Exception:
                detail = response.text
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")

        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if event.get("done"):
                sources = event.get("sources") or []
                break

            content = event.get("content", "")
            if content:
                full_response += content
                placeholder.markdown(full_response + "▌")

    placeholder.markdown(full_response or "未获取到回复")
    return full_response, sources


# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown("### 🔧 设置")
    st.markdown(f"**会话ID**: `{st.session_state.session_id}`")

    if st.button("🔄 重置对话", use_container_width=True):
        try:
            response = requests.post(
                f"{API_BASE_URL}/api/chat/reset",
                params={"session_id": st.session_state.session_id},
                timeout=5,
            )
            if response.status_code == 200:
                st.session_state.messages = [
                    {"role": "assistant", "content": "🎃 对话已重置，有什么可以帮您的？"}
                ]
                st.session_state.pending_prompt = None
                st.rerun()
            else:
                st.error(f"重置失败: HTTP {response.status_code}")
        except Exception as e:
            st.error(f"重置失败: {str(e)}")

    st.markdown("---")
    st.markdown("### ⚙️ 对话参数")
    top_k = st.slider("知识库检索条数 Top-K", min_value=1, max_value=10, value=3)
    temperature = st.slider("温度 Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
    use_web_search = st.checkbox("🌐 允许联网搜索 / 天气查询", value=True)

    if st.button("🔄 重新加载知识库", use_container_width=True):
        try:
            with st.spinner("正在同步知识库到 Chroma..."):
                resp = requests.post(f"{API_BASE_URL}/api/rag/reload", timeout=180)
            if resp.status_code == 200:
                data = resp.json().get("data", {}) or {}
                st.success(f"✅ 已同步 {data.get('knowledge_count', '?')} 条知识")
            else:
                st.error(f"重载失败: HTTP {resp.status_code}")
        except Exception as e:
            st.error(f"重载失败: {str(e)}")

    st.markdown("---")
    st.markdown("### 💡 示例提问")
    examples = [
        "帮我查一下订单ORD001",
        "iPhone 15 Pro多少钱？",
        "查一下华为Mate80有货吗",
        "介绍一下智核公司",
    ]
    for ex in examples:
        if st.button(ex, key=ex, use_container_width=True):
            st.session_state.pending_prompt = ex
            st.rerun()

    st.markdown("---")
    st.markdown("### 📊 系统状态")
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if resp.status_code == 200:
            data = resp.json().get("data", {}) or {}
            count = data.get("knowledge_count", 0)
            st.success(f"✅ 后端服务正常 · 知识 {count} 条")
        else:
            st.warning(f"⚠️ 后端状态异常 (HTTP {resp.status_code})")
    except Exception:
        st.error("❌ 后端服务未启动（请先运行 uvicorn app.main:app --reload）")

# ---------- 显示历史消息 ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(
                message.get("sources") or [],
                bool(message.get("rag_used")),
            )

# ---------- 聊天输入 ----------
prompt = st.chat_input("🎃 请输入您的问题...")
if not prompt and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("🤔 思考中...")
        full_response = ""
        sources = []
        try:
            full_response, sources = request_stream(
                prompt,
                placeholder,
                top_k=top_k,
                temperature=temperature,
                use_web_search=use_web_search,
            )
            rag_used = any(
                isinstance(s, dict) and s.get("type") != "web"
                for s in sources
            )
            render_sources(sources, rag_used)
        except Exception as exc:
            full_response = f"❌ 对话失败: {exc}"
            placeholder.error(full_response)
            rag_used = False

    if full_response:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_response,
                "sources": sources or [],
                "rag_used": rag_used,
            }
        )
