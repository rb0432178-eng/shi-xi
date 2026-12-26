r"""生成向量知识库 embedding_metadata 数据，并输出 JSON 与可截图的 HTML 报告。

运行方式（在 day04 目录下）：
    ..\.venv\Scripts\python.exe demo_05_embedding_metadata.py

输出：
    embedding_metadata.json         完整元数据（含完整向量）
    embedding_metadata_report.html  浏览器打开后适合直接截图
"""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.config import config
from app.rag.embeddings import EmbeddingModel
from app.rag.knowledge_base import KnowledgeBase
from app.rag.retriever import Retriever


def _sample_public(record: dict) -> dict:
    """报告里不展示完整 512 维向量，只展示便于阅读的预览信息。"""
    return {k: v for k, v in record.items() if k != "embedding"}


def render_report_html(payload: dict) -> str:
    records = payload["embedding_metadata"]
    sample_json = json.dumps(_sample_public(records[0]), ensure_ascii=False, indent=2)
    # 让前 8 维预览在一行内展示，避免截图时 JSON 面板被截断
    sample_json = re.sub(
        r'"embedding_preview":\s*\[\s*([^\]]*?)\s*\]',
        lambda m: '"embedding_preview": ['
        + ", ".join(part.strip() for part in m.group(1).split(","))
        + "]",
        sample_json,
        flags=re.S,
    )
    sample_html = html.escape(sample_json)

    rows = []
    for rec in records:
        preview = ", ".join(f"{x:.4f}" for x in rec["embedding_preview"])
        text = rec["text"].replace("\n", " ")
        text_short = text if len(text) <= 70 else text[:70] + "…"
        rows.append(
            "<tr>"
            f"<td class=\"num\">{rec['chunk_id']}</td>"
            f"<td class=\"mono\">{html.escape(rec['doc_id'])}</td>"
            f"<td class=\"mono\">{html.escape(rec['source'])}</td>"
            f"<td>{html.escape(rec['source_type'])}</td>"
            f"<td class=\"num\">{rec['char_count']}</td>"
            f"<td class=\"num\">{rec['embedding_dim']}</td>"
            f"<td class=\"num\">{rec['embedding_norm']:.4f}</td>"
            f"<td class=\"mono preview\">[{html.escape(preview)}]</td>"
            f"<td class=\"text-cell\">{html.escape(text_short)}</td>"
            "</tr>"
        )

    total = len(records)
    dim = payload["embedding_dim"]
    model = html.escape(str(payload["embedding_model"]))
    kb_dir = html.escape(str(payload["knowledge_base"]))
    generated_at = html.escape(str(payload["generated_at"]))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>向量知识库 embedding_metadata 数据</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #100818;
    --panel: rgba(36, 17, 52, 0.92);
    --border: rgba(255, 165, 80, 0.28);
    --accent: #ffb347;
    --accent2: #c084fc;
    --text: #fff3e0;
    --muted: #d8c5e8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 32px 34px;
    background:
      radial-gradient(circle at 10% 0%, rgba(255, 138, 0, 0.20), transparent 34%),
      radial-gradient(circle at 90% 6%, rgba(161, 72, 255, 0.22), transparent 40%),
      linear-gradient(145deg, #140a20, #09040f 65%);
    color: var(--text);
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    min-height: 100vh;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; }}
  h1 {{
    margin: 0 0 6px;
    font-size: 28px;
    color: var(--accent);
    letter-spacing: 0.5px;
  }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 11px 14px;
    box-shadow: 0 0 18px rgba(120, 50, 180, 0.12);
  }}
  .card .label {{ color: var(--muted); font-size: 12px; margin-bottom: 4px; }}
  .card .value {{ color: var(--text); font-size: 17px; font-weight: 600; word-break: break-all; }}
  .card .value.accent {{ color: var(--accent); }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 16px;
    box-shadow: 0 0 22px rgba(120, 50, 180, 0.12);
  }}
  .panel h2 {{
    margin: 0 0 10px;
    font-size: 15px;
    color: var(--accent);
  }}
  pre {{
    margin: 0;
    padding: 12px 14px;
    background: rgba(12, 5, 20, 0.82);
    border: 1px solid rgba(192, 132, 252, 0.25);
    border-radius: 10px;
    color: #ffe9d6;
    font: 12.5px/1.55 Consolas, "Cascadia Code", "Courier New", monospace;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 300px;
    overflow: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: rgba(24, 10, 36, 0.82);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    font-size: 12px;
  }}
  th {{
    background: rgba(83, 30, 82, 0.90);
    color: var(--accent);
    text-align: left;
    padding: 8px 8px;
    font-weight: 600;
    white-space: nowrap;
    border-bottom: 1px solid var(--border);
  }}
  td {{
    padding: 7px 8px;
    border-bottom: 1px solid rgba(255, 165, 80, 0.12);
    color: #f3e6ff;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: rgba(255, 165, 80, 0.035); }}
  tr:last-child td {{ border-bottom: none; }}
  .num {{ text-align: right; white-space: nowrap; }}
  .mono {{ font-family: Consolas, "Cascadia Code", monospace; }}
  .preview {{ font-size: 11px; color: #ffd9a3; max-width: 280px; word-break: break-all; }}
  .text-cell {{ max-width: 380px; color: #f8ecff; line-height: 1.45; }}
  .foot {{ margin-top: 10px; font-size: 11px; color: var(--muted); }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>向量知识库 embedding_metadata 数据</h1>
    <div class="subtitle">Embedding 模型：{model} · 知识库：{kb_dir} · 生成时间：{generated_at}</div>

    <div class="cards">
      <div class="card"><div class="label">知识片段数量</div><div class="value accent">{total}</div></div>
      <div class="card"><div class="label">向量维度</div><div class="value accent">{dim}</div></div>
      <div class="card"><div class="label">向量归一化</div><div class="value">L2 Norm = 1.0</div></div>
      <div class="card"><div class="label">索引方式</div><div class="value">Chroma HNSW cosine</div></div>
    </div>

    <div class="panel">
      <h2>embedding_metadata 样例（chunk_id = 0）</h2>
      <pre>{sample_html}</pre>
    </div>

    <div class="panel">
      <h2>全部知识片段 embedding_metadata（共 {total} 条）</h2>
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>doc_id</th>
            <th>source</th>
            <th>type</th>
            <th>字数</th>
            <th>dim</th>
            <th>norm</th>
            <th>embedding_preview（前 8 维）</th>
            <th>text</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
      <div class="foot">说明：embedding_preview 仅展示向量前 8 维；完整 512 维向量与全部元数据已保存到 embedding_metadata.json。</div>
    </div>
  </div>
</body>
</html>
"""


def main() -> int:
    print("=" * 72)
    print("向量知识库 embedding_metadata 数据生成")
    print("=" * 72)

    kb = KnowledgeBase()
    loaded = kb.load_from_directory()
    if loaded == 0:
        print("知识库为空，无法生成 embedding_metadata")
        return 1

    embed_model = EmbeddingModel()
    retriever = Retriever(embed_model, kb)
    retriever.build_index()
    records = retriever.build_embedding_metadata(include_full_embedding=True)
    if not records:
        print("未生成 embedding_metadata 记录")
        return 1

    payload = {
        "embedding_model": embed_model.model_name,
        "embedding_dim": records[0]["embedding_dim"],
        "total_chunks": len(records),
        "knowledge_base": Path(config.KNOWLEDGE_BASE_DIR).name,
        "index_type": "Chroma HNSW cosine (persistent)",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "embedding_metadata": records,
    }

    json_path = PROJECT_ROOT / "embedding_metadata.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    html_path = PROJECT_ROOT / "embedding_metadata_report.html"
    html_path.write_text(render_report_html(payload), encoding="utf-8")

    print(f"\n知识库目录: {config.KNOWLEDGE_BASE_DIR}")
    print(f"Embedding 模型: {embed_model.model_name}")
    print(f"向量维度: {payload['embedding_dim']}")
    print(f"知识片段数量: {len(records)}")

    sample = _sample_public(records[0])
    print("\nembedding_metadata 样例（第 1 条）:")
    print(json.dumps(sample, ensure_ascii=False, indent=2))

    print("\n全部片段摘要:")
    for rec in records:
        text = rec["text"].replace("\n", " ")
        short = text if len(text) <= 34 else text[:34] + "…"
        print(
            f"  [{rec['chunk_id']:02d}] {rec['source']:<26} "
            f"dim={rec['embedding_dim']} norm={rec['embedding_norm']:.4f}  {short}"
        )

    print(f"\nJSON 已写入: {json_path}")
    print(f"HTML 报告已写入: {html_path}")
    print("打开 embedding_metadata_report.html 即可截取第 3 张作业截图。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
