"""应用配置：统一从项目根目录的 .env 读取配置。"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录/.env，无论从哪个目录启动都能找到
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# HuggingFace 镜像必须在导入 sentence-transformers 之前设置
HF_ENDPOINT = os.getenv("HF_ENDPOINT") or "https://hf-mirror.com"
os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _project_path(value: str) -> Path:
    """把 .env 中的相对路径统一解析到项目根目录。"""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


class Config:
    """集中管理所有配置项。"""

    # ==========================================
    # 大模型配置
    # ==========================================
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"
    # 兼容 DEEPSEEK_BASE_URL 与笔记中的 BASE_URL 两种写法
    DEEPSEEK_BASE_URL = (
        os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("BASE_URL")
        or "https://api.deepseek.com/v1"
    )
    BASE_URL = DEEPSEEK_BASE_URL

    # ==========================================
    # 服务器配置
    # ==========================================
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = _env_int("PORT", 8000)
    FRONTEND_PORT = _env_int("FRONTEND_PORT", 8501)
    BACKEND_URL = os.getenv("BACKEND_URL", f"http://127.0.0.1:{PORT}")

    # ==========================================
    # 对话配置
    # ==========================================
    MAX_HISTORY = _env_int("MAX_HISTORY", 20)
    DEFAULT_TEMPERATURE = _env_float("DEFAULT_TEMPERATURE", 0.7)
    MAX_TOOL_ROUNDS = _env_int("MAX_TOOL_ROUNDS", 4)

    # ==========================================
    # RAG 配置
    # ==========================================
    RAG_ENABLED = _env_bool("RAG_ENABLED", True)
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "BAAI/bge-small-zh-v1.5"
    KNOWLEDGE_BASE_DIR = str(
        _project_path(os.getenv("KNOWLEDGE_BASE_DIR") or "./app/knowledge_base")
    )
    CHROMA_DB_DIR = str(_project_path(os.getenv("CHROMA_DB_DIR") or "./chroma_db"))
    CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION") or "knowledge"
    RAG_TOP_K = _env_int("RAG_TOP_K", 3)
    RAG_MIN_SIMILARITY = _env_float("RAG_MIN_SIMILARITY", 0.40)
    HF_ENDPOINT = HF_ENDPOINT

    # ==========================================
    # 联网搜索 / 天气配置
    # ==========================================
    WEB_SEARCH_ENABLED = _env_bool("WEB_SEARCH_ENABLED", True)
    WEB_SEARCH_MAX_RESULTS = _env_int("WEB_SEARCH_MAX_RESULTS", 5)
    WEB_SEARCH_TIMEOUT = _env_float("WEB_SEARCH_TIMEOUT", 10.0)
    WEB_SEARCH_FETCH_PAGES = _env_int("WEB_SEARCH_FETCH_PAGES", 3)
    WEB_SEARCH_PAGE_TIMEOUT = _env_float("WEB_SEARCH_PAGE_TIMEOUT", 8.0)
    WEB_SEARCH_CONTENT_CHARS = _env_int("WEB_SEARCH_CONTENT_CHARS", 1600)
    WEB_SEARCH_ENDPOINT = os.getenv(
        "WEB_SEARCH_ENDPOINT",
        "https://www.bing.com/search",
    )

    @classmethod
    def validate(cls) -> bool:
        """验证必要的配置是否已设置。"""
        if not cls.DEEPSEEK_API_KEY:
            print("⚠️ 警告：DEEPSEEK_API_KEY 未设置，请在项目根目录 .env 中配置")
            return False
        return True

    @classmethod
    def safe_summary(cls) -> dict:
        """返回可安全打印的配置摘要（不包含密钥）。"""
        return {
            "model": cls.DEEPSEEK_MODEL,
            "base_url": cls.DEEPSEEK_BASE_URL,
            "host": cls.HOST,
            "port": cls.PORT,
            "frontend_port": cls.FRONTEND_PORT,
            "max_history": cls.MAX_HISTORY,
            "default_temperature": cls.DEFAULT_TEMPERATURE,
            "api_key_configured": bool(cls.DEEPSEEK_API_KEY),
            "rag_enabled": cls.RAG_ENABLED,
            "embedding_model": cls.EMBEDDING_MODEL,
            "knowledge_base_dir": cls.KNOWLEDGE_BASE_DIR,
            "chroma_db_dir": cls.CHROMA_DB_DIR,
            "chroma_collection": cls.CHROMA_COLLECTION,
            "rag_top_k": cls.RAG_TOP_K,
            "rag_min_similarity": cls.RAG_MIN_SIMILARITY,
            "web_search_enabled": cls.WEB_SEARCH_ENABLED,
            "web_search_max_results": cls.WEB_SEARCH_MAX_RESULTS,
        }


# 全局配置实例
config = Config()
