"""知识库加载与文本分块。

支持 .txt / .md / .docx / .pdf，按句子切分出适合检索的短片段，
并保留来源、片段编号、字数等 metadata 供向量检索和报告展示使用。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from app import config

# 中文章节标题：一、xxx / 二、xxx ...
SECTION_RE = re.compile(r"^[一二三四五六七八九十]+、")
SENTENCE_RE = re.compile(r"(?<=[。！？!?；;])")


class KnowledgeBase:
    """向量知识库的文档管理类。"""

    CHUNK_SIZE = 160  # 中文文本每段建议最大字数

    def __init__(self, kb_dir: Optional[str] = None):
        self.kb_dir = Path(kb_dir or config.Config.KNOWLEDGE_BASE_DIR)
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, object]] = []
        self.embedding_model = None
        self.embeddings = None

    # ------------------------------------------------------------
    # 文本切分
    # ------------------------------------------------------------
    def _split_text(self, text: str, max_length: int = CHUNK_SIZE) -> List[str]:
        """按中文/英文句末标点切句，再合并成不超过 max_length 的片段。"""
        text = re.sub(r"[ \t]+", " ", text).strip()
        if not text:
            return []

        sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
        if not sentences:
            sentences = [text]

        chunks: List[str] = []
        current = ""

        for sentence in sentences:
            # 单句过长时单独按长度硬切
            if len(sentence) > max_length:
                if current:
                    chunks.append(current)
                    current = ""
                for start in range(0, len(sentence), max_length):
                    piece = sentence[start : start + max_length].strip()
                    if piece:
                        chunks.append(piece)
                continue

            if len(current) + len(sentence) <= max_length:
                current += sentence
            else:
                if current:
                    chunks.append(current.strip())
                current = sentence

        if current.strip():
            chunks.append(current.strip())

        return [c for c in chunks if c]

    # ------------------------------------------------------------
    # 内部添加
    # ------------------------------------------------------------
    def _add_documents(self, docs: List[str], source: str) -> int:
        """把一组原始文档切块后加入知识库，返回新增片段数。"""
        suffix = Path(source).suffix.lower().lstrip(".")
        source_type = suffix if suffix else "txt"

        added = 0
        for doc in docs:
            if not doc or not str(doc).strip():
                continue
            for chunk in self._split_text(str(doc)):
                index = len(self.documents)
                self.documents.append(chunk)
                self.metadatas.append(
                    {
                        "doc_id": f"doc_{index:03d}",
                        "chunk_id": index,
                        "source": source,
                        "source_type": source_type,
                        "type": source_type,
                        "char_count": len(chunk),
                    }
                )
                added += 1
        return added

    def add_documents(self, docs: List[str], source: str = "手动添加") -> int:
        """公开的添加接口，用于手动补充知识或测试。"""
        return self._add_documents(docs, source)

    # ------------------------------------------------------------
    # 各类文件加载
    # ------------------------------------------------------------
    @staticmethod
    def _read_text(path: Path) -> str:
        for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return path.read_text(encoding="utf-8", errors="ignore")

    @staticmethod
    def _is_skippable_line(line: str) -> bool:
        s = line.strip()
        if not s:
            return True
        if s.startswith("#"):
            return True
        if s.startswith("【") and s.endswith("】"):
            return True
        if SECTION_RE.match(s):
            return True
        return False

    def _load_text_file(self, path: Path) -> List[str]:
        raw = self._read_text(path)
        lines = [ln.strip() for ln in raw.splitlines() if not self._is_skippable_line(ln)]
        return ["\n".join(lines)] if lines else []

    def _load_docx_file(self, path: Path) -> List[str]:
        try:
            from docx import Document
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("读取 docx 需要安装 python-docx") from exc

        document = Document(str(path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        if not paragraphs:
            return []

        # 保留章节标题：标题单独成段，与后续正文一起参与分块
        sections: List[str] = []
        current = ""
        for para in paragraphs:
            if SECTION_RE.match(para):
                if current.strip():
                    sections.append(current.strip())
                current = para + "\n"
            else:
                current += para + "\n"
        if current.strip():
            sections.append(current.strip())
        return sections

    def _load_pdf_file(self, path: Path) -> List[str]:
        try:
            from pypdf import PdfReader
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("读取 PDF 需要安装 pypdf") from exc

        reader = PdfReader(str(path))
        pages: List[str] = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                pages.append(text.strip())
        return pages

    # ------------------------------------------------------------
    # 目录加载与查询
    # ------------------------------------------------------------
    def load_from_directory(self, kb_dir: Optional[str] = None) -> int:
        """加载目录下的所有支持文件，返回读取条目数量。"""
        directory = Path(kb_dir) if kb_dir else self.kb_dir
        if not directory.exists():
            raise FileNotFoundError(f"知识库目录不存在: {directory}")

        supported = {".txt", ".md", ".docx", ".pdf"}
        files = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in supported),
            key=lambda p: p.name.lower(),
        )

        total = 0
        for path in files:
            suffix = path.suffix.lower()
            if suffix in {".txt", ".md"}:
                docs = self._load_text_file(path)
            elif suffix == ".docx":
                docs = self._load_docx_file(path)
            elif suffix == ".pdf":
                docs = self._load_pdf_file(path)
            else:
                continue

            count = self._add_documents(docs, path.name)
            total += count
            print(f"  - {path.name}: {count} 条")

        print(f"知识库加载完成：{directory}，共 {total} 个知识片段")
        return total

    def get_all(self) -> List[str]:
        return list(self.documents)

    def get_sources(self) -> List[str]:
        return [str(meta.get("source", "")) for meta in self.metadatas]

    def get_metadatas(self) -> List[Dict[str, object]]:
        return [dict(meta) for meta in self.metadatas]

    def size(self) -> int:
        return len(self.documents)

    def __len__(self) -> int:
        return len(self.documents)

    def set_embeddings(self, embeddings) -> None:
        """兼容旧接口：保存外部计算好的向量。"""
        self.embedding_model = embeddings
        self.embeddings = embeddings
