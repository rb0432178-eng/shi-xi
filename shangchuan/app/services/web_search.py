"""联网搜索服务：使用 Bing RSS 搜索结果，无需额外 API Key。"""

import html
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import requests
from langchain_core.tools import tool
from lxml import etree
from lxml import html as lxml_html

from app.config import config


class WebSearchError(RuntimeError):
    """联网搜索失败。"""


def _clean_text(value: str | None) -> str:
    """去掉 HTML 标签和多余空白。"""
    if not value:
        return ""
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


class WebSearchService:
    """Bing RSS 联网搜索封装。"""

    def __init__(
        self,
        max_results: int | None = None,
        timeout: float | None = None,
        endpoint: str | None = None,
    ):
        self.max_results = max(
            1,
            min(10, max_results or config.WEB_SEARCH_MAX_RESULTS),
        )
        self.timeout = timeout or config.WEB_SEARCH_TIMEOUT
        self.fetch_pages = max(0, min(5, config.WEB_SEARCH_FETCH_PAGES))
        self.page_timeout = config.WEB_SEARCH_PAGE_TIMEOUT
        self.content_chars = max(200, config.WEB_SEARCH_CONTENT_CHARS)
        self.endpoint = endpoint or config.WEB_SEARCH_ENDPOINT
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,*/*;q=0.8"
            ),
            "Referer": "https://www.bing.com/",
        }

    def search(self, query: str, max_results: int | None = None) -> List[Dict]:
        """搜索公开网页并返回标题、链接、摘要、发布时间。"""
        query = query.strip()
        if not query:
            raise WebSearchError("搜索关键词不能为空")

        count = max(
            1,
            min(10, max_results or self.max_results),
        )
        params = {
            "q": query,
            "format": "rss",
            "count": count,
            "setlang": "zh-hans",
            "cc": "CN",
        }

        try:
            response = requests.get(
                self.endpoint,
                params=params,
                headers=self.headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise WebSearchError(f"联网搜索请求失败: {exc}") from exc

        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise WebSearchError(f"搜索结果解析失败: {exc}") from exc

        results: List[Dict] = []
        for item in root.findall(".//item"):
            title = _clean_text(item.findtext("title"))
            url = (item.findtext("link") or "").strip()
            snippet = _clean_text(item.findtext("description"))[:500]
            published = _clean_text(item.findtext("pubDate"))
            if not title or not url:
                continue

            results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "published": published,
                    "provider": "Bing",
                }
            )
            if len(results) >= count:
                break

        if results and self.fetch_pages > 0:
            targets = results[: self.fetch_pages]
            with ThreadPoolExecutor(max_workers=min(3, len(targets))) as pool:
                contents = list(
                    pool.map(lambda item: self.fetch_page(item["url"]), targets)
                )
            for item, content in zip(targets, contents):
                item["content"] = content
                if not item["snippet"] and content:
                    item["snippet"] = content[:300]

        for item in results:
            item.setdefault("content", "")

        return results

    def fetch_page(self, url: str) -> str:
        """抓取搜索结果页面的正文，失败时返回空字符串。"""
        if not url.startswith(("http://", "https://")):
            return ""

        try:
            response = requests.get(
                url,
                headers=self.headers,
                timeout=self.page_timeout,
            )
            response.raise_for_status()
        except requests.RequestException:
            return ""

        content_type = response.headers.get("content-type", "").lower()
        if content_type and "html" not in content_type and "xml" not in content_type:
            return ""

        try:
            tree = lxml_html.fromstring(response.content)
        except (ValueError, etree.ParserError):
            return ""

        for bad in tree.xpath(
            "//script|//style|//noscript|//nav|//footer|//header"
            "|//aside|//form|//svg|//iframe"
        ):
            bad.drop_tree()

        # 优先取正文节点，取不到再退回整页文本
        candidates = tree.xpath("//article") or tree.xpath("//main")
        if candidates:
            text = " ".join(node.text_content() for node in candidates)
        else:
            text = tree.text_content()

        text = _clean_text(text)
        return text[: self.content_chars]


@tool
def web_search(query: str) -> str:
    """联网搜索公开网页，适用于最新新闻、实时信息、天气、汇率、近期事件等知识库没有的内容。

    Args:
        query: 搜索关键词，尽量简洁明确，例如"DeepSeek 最新消息"、"上海今天天气"。

    返回结果包含标题、链接、摘要、发布时间，以及前几个结果页面的正文摘录。
    """
    try:
        results = WebSearchService().search(query)
        return json.dumps(
            {
                "query": query,
                "results": results,
                "provider": "Bing RSS",
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps(
            {
                "query": query,
                "results": [],
                "error": f"联网搜索失败: {exc}",
            },
            ensure_ascii=False,
        )
