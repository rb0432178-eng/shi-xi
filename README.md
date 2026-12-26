# 🎃 万圣节重生系统（智能客服系统 · Chroma RAG + Function Calling）

基于 **FastAPI + LangChain + DeepSeek + Streamlit + Chroma RAG** 的智能客服项目，支持多轮对话、SSE 流式输出、Chroma 持久化向量检索、Function Calling 工具调用、联网搜索、天气查询、工单结构化抽取，以及带物理挂坠与 Q 弹南瓜的万圣节主题前端。

## 功能亮点

- **Chroma 持久化 RAG**：BGE-small 中文向量模型 + Chroma HNSW（cosine）持久化向量库，一次构建多次复用；修改知识库后可调用 `/api/rag/reload` 重新同步
- **知识库文件解析**：支持 `.txt` / `.md` / `.docx` / `.pdf`，按约 160 字切分片段，并保留 `doc_id`、`chunk_id`、`source`、`source_type`、`char_count` 等 metadata
- **Function Calling 工具调用**：
  - `lookup_order`：查询订单状态、物流、金额
  - `lookup_product`：查询产品价格、库存、版本和参数
  - `web_search`：Bing RSS 联网搜索（可选抓取正文摘要）
  - `get_weather`：Open-Meteo 实时天气（无需 API Key）
- **多轮对话**：按 `session_id` 隔离历史，SSE 流式输出并返回引用来源
- **引用来源展示**：前端在回答下方展示知识库片段相似度、网页标题/链接/摘要与天气来源
- **RAG 失败自动降级**：Chroma / Embedding 初始化失败时仍可使用普通聊天和业务工具
- **工单结构化抽取**：`intent`、`emotion`、`order_id`（`/api/extract`）
- **万圣节主题前端**：本地背景图、暗紫橙发光主题、物理挂坠（可拖拽/碰撞/摆动）与右下角 Q 弹南瓜
- **一键启动脚本**：`start.py` 自动启动后端与 Streamlit 前端并检查健康状态

## 目录结构

```text
.
├── app/
│   ├── main.py                    # FastAPI 入口（对话/RAG/工具/抽取/重载）
│   ├── config.py                  # 集中配置（读取项目根 .env）
│   ├── core/
│   │   └── conversation.py        # 会话历史管理
│   ├── prompts/
│   │   └── system_prompts.py      # 系统提示词、RAG 提示词
│   ├── rag/
│   │   ├── embeddings.py          # BGE Embedding 封装（带查询指令前缀）
│   │   ├── knowledge_base.py      # 文件解析与文本分块（含 metadata）
│   │   ├── vector_store.py        # Chroma 向量库封装（HNSW cosine）
│   │   └── retriever.py           # 内存检索器 + embedding_metadata 导出
│   ├── services/
│   │   ├── langchain_service.py   # 对话、工具调用、流式输出、结构化抽取
│   │   ├── rag_service.py         # Chroma 同步、检索、上下文构建
│   │   ├── tools.py               # 订单/产品查询工具
│   │   ├── web_search.py          # Bing RSS 联网搜索工具
│   │   └── weather.py             # Open-Meteo 天气工具
│   └── knowledge_base/            # 知识库文件（txt/md/docx/pdf）
├── frontend/
│   ├── streamlit_app.py           # Streamlit 前端（流式、RAG 引用、参数设置）
│   ├── halloween_physics.html     # 物理挂坠与 Q 弹南瓜（DOM + JS 覆盖层）
│   └── assets/background.jpg      # 页面背景图
├── demo_01_embedding.py           # Embedding 相似度 Demo
├── demo_02_search.py              # 内存语义检索 Demo
├── demo_03_rag_qa.py              # Chroma RAG 问答 Demo
├── demo_04_rag_chat.py            # 多轮 RAG 对话 Demo
├── demo_05_embedding_metadata.py  # 生成 embedding_metadata 数据与报告
├── embedding_metadata.json        # 知识片段元数据（完整向量）
├── embedding_metadata_report.html # 元数据可视化报告
├── start.py                       # 一键启动前后端
├── requirements.txt
├── .env.example
├── .streamlit/config.toml         # Streamlit 万圣节暗色主题
└── README.md
```

## 快速开始

需要 Python 3.10 及以上版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> `torch` 与 `sentence-transformers` 体积较大。若默认源较慢，可先安装 CPU 版 PyTorch，再安装 `sentence-transformers`；`chromadb` 会在首次运行时把 `app/knowledge_base` 同步到 `chroma_db/`。

复制环境变量模板并填写自己的 DeepSeek API Key：

```powershell
Copy-Item .env.example .env
```

在 `.env` 中设置：

```dotenv
DEEPSEEK_API_KEY=你的_API_Key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
HF_ENDPOINT=https://hf-mirror.com
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
```

其余可选配置见 `.env.example`（端口、历史长度、Top-K、最小相似度、联网开关等）。**不要把 `.env` 上传到 GitHub。**

一键启动：

```powershell
python start.py
```

或分别启动：

```powershell
# 后端（在项目根目录执行）
python -m uvicorn app.main:app --reload --port 8000

# 前端（新开终端）
python -m streamlit run frontend/streamlit_app.py
```

访问：

- 前端：`http://localhost:8501`
- 后端文档：`http://127.0.0.1:8000/docs`
- 健康检查：`http://127.0.0.1:8000/health`

## 后端接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 服务信息 |
| GET | `/health` | 健康状态、RAG/Chroma 状态、工具开关 |
| GET | `/api/rag/search?query=...&top_k=3` | 直接检索 Chroma 知识库 |
| POST | `/api/rag/reload` | 重新解析知识库并同步到 Chroma |
| GET | `/api/web/search?query=...` | 单独测试联网搜索 |
| POST | `/api/chat` | 同步对话，返回 `reply`、`session_id`、`sources` |
| POST | `/api/chat/stream` | SSE 流式对话，结束时返回 `sources` |
| POST | `/api/extract` | 工单结构化抽取（`intent/emotion/order_id`） |
| GET/POST | `/api/chat/reset?session_id=...` | 重置会话 |

示例：

```powershell
$body = @{
  message = "怎么退货？"
  session_id = "demo-001"
  temperature = 0.7
  rag_top_k = 3
  use_web_search = $false
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat `
  -ContentType "application/json; charset=utf-8" -Body $body
```

## 知识库与 RAG 流程

1. `KnowledgeBase` 读取 `app/knowledge_base` 下所有 `.txt/.md/.docx/.pdf`
2. 按句子切分为不超过约 160 字的 chunk，并生成 metadata
3. `VectorStore` 使用 `BAAI/bge-small-zh-v1.5` 编码并写入 Chroma 持久化集合
4. `RagService.retrieve` 检索 Top-K，过滤低相似度与明显不相关的结果
5. 检索片段拼接为 `[资料N] ...` 注入 `RAG_SYSTEM_PROMPT`，回答后返回引用来源
6. 修改知识库后可在侧边栏点击“重新加载知识库”或调用 `/api/rag/reload`

## 演示脚本

在项目根目录执行：

```powershell
python demo_01_embedding.py
python demo_02_search.py
python demo_03_rag_qa.py
python demo_04_rag_chat.py
python demo_05_embedding_metadata.py
```

`demo_05_embedding_metadata.py` 会生成 `embedding_metadata.json` 与 `embedding_metadata_report.html`，可用于查看/截图知识片段与向量元数据。

## 前端说明

- 侧边栏可查看/重置会话、调整 Top-K、温度、联网搜索开关，以及重新加载知识库
- 对话使用 `/api/chat/stream` 流式输出，回答下方以折叠面板展示引用来源
- 保留万圣节主题、背景图和物理互动效果

## 安全提醒

- `.env`、`chroma_db/`、日志、IDE 配置与本地截图均已加入 `.gitignore`
- 仓库中只提供 `.env.example` 占位模板，不包含任何真实 API Key
- 上传 GitHub 前请执行 `git status` 确认没有密钥或个人路径被提交
