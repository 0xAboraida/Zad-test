"""tools.py
----------
External tool definitions for the four fatwa/verdict websites:

- IslamWeb (islamweb.net)
- IslamQA (islamqa.info)
- Ibn Baz (binbaz.org.sa)
- Ibn Uthaymeen (binothaimeen.net)

Each tool is a thin adapter over a search page. Parsing is deliberately
defensive: it first tries a JSON payload (if the site/search proxy returns JSON),
then falls back to a heuristic HTML anchor extractor. Failures are isolated per
site by the service layer.

The search URL template for any site can be overridden with an environment
variable, e.g. ``FATWA_MCP_ISLAMQA_URL=https://example.test/search?q={query}``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus, urljoin, urlparse

from bs4 import BeautifulSoup

from .client import ExternalToolError, HttpToolClient
from .normalizer import normalize_fatwa_item

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FatwaSource:
    name: str
    label: str
    scholar: str
    base_url: str
    search_url: str

    @property
    def env_url_var(self) -> str:
        return f"FATWA_MCP_{self.name.upper()}_URL"

    def resolved_search_url(self) -> str:
        override = (os.getenv(self.env_url_var) or "").strip()
        return override or self.search_url

    def search_url_for(self, query: str) -> tuple[str, Dict[str, str]]:
        template = self.resolved_search_url()
        encoded = quote_plus(query.strip())
        if "{query}" in template:
            return template.replace("{query}", encoded), {}
        return template, {"q": query.strip()}


DEFAULT_FATWA_SOURCES: tuple[FatwaSource, ...] = (
    FatwaSource(
        name="islamweb",
        label="إسلام ويب",
        scholar="فتاوى إسلام ويب",
        base_url="https://www.islamweb.net",
        search_url="https://www.islamweb.net/ar/fatwa/search/?q={query}",
    ),
    FatwaSource(
        name="islamqa",
        label="الإسلام سؤال وجواب",
        scholar="موقع الإسلام سؤال وجواب",
        base_url="https://islamqa.info",
        search_url="https://islamqa.info/ar/search?q={query}",
    ),
    FatwaSource(
        name="ibn_baz",
        label="موقع الإمام ابن باز",
        scholar="الإمام عبد العزيز بن باز",
        base_url="https://binbaz.org.sa",
        search_url="https://binbaz.org.sa/search?q={query}",
    ),
    FatwaSource(
        name="ibn_uthaymeen",
        label="موقع الإمام ابن عثيمين",
        scholar="الإمام محمد بن صالح العثيمين",
        base_url="https://binothaimeen.net",
        search_url="https://binothaimeen.net/search?q={query}",
    ),
)

_ITEM_CONTAINER_KEYS = ("results", "data", "items", "fatwas", "articles", "hits", "rows", "list")
_NAV_SKIP_PATHS = ("/search", "/login", "/register", "/contact", "/about", "/privacy", "/terms")


def _extract_list_from_json(payload: Any) -> List[Dict[str, Any]]:
    """Finds the first list of dict results inside an arbitrary JSON payload."""
    if isinstance(payload, list):
        items = [p for p in payload if isinstance(p, dict)]
        return items
    if not isinstance(payload, dict):
        return []
    for key in _ITEM_CONTAINER_KEYS:
        if key in payload:
            found = _extract_list_from_json(payload[key])
            if found:
                return found
    # Common nested envelope: {"data": {"results": [...]}}
    for value in payload.values():
        if isinstance(value, (dict, list)):
            found = _extract_list_from_json(value)
            if found:
                return found
    return []


def _looks_like_navigation(href: str, title: str) -> bool:
    if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
        return True
    path = urlparse(href).path.lower()
    if any(path.startswith(skip) or path == skip for skip in _NAV_SKIP_PATHS):
        return True
    if len(title) < 8 or len(title) > 240:
        return True
    return False


def parse_fatwa_html(
    html: str,
    source: FatwaSource,
    limit: int = 5,
) -> List[Dict[str, str]]:
    """Heuristically extracts fatwa result cards from a search HTML page."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    items: List[Dict[str, str]] = []
    seen_urls: set[str] = set()

    preferred = soup.select(
        "[class*='result'] a[href], [class*='fatwa'] a[href], [class*='article'] a[href], "
        "article a[href], main a[href]"
    )
    anchors = preferred or soup.select("a[href]")

    for anchor in anchors:
        title = " ".join(anchor.get_text(" ", strip=True).split())
        href = (anchor.get("href") or "").strip()
        if not title or _looks_like_navigation(href, title):
            continue
        absolute = urljoin(source.base_url + "/", href)
        if absolute in seen_urls:
            continue
        seen_urls.add(absolute)

        snippet = ""
        container = anchor.find_parent(["article", "li", "div"])
        if container is not None:
            container_text = " ".join(container.get_text(" ", strip=True).split())
            if container_text.startswith(title):
                container_text = container_text[len(title):].strip(" -–—|")
            elif title and title in container_text:
                container_text = container_text.replace(title, " ", 1).strip(" -–—|")
            snippet = container_text

        normalized = normalize_fatwa_item(
            {"title": title, "url": absolute, "snippet": snippet},
            source=source.name,
            source_label=source.label,
            scholar=source.scholar,
            base_url=source.base_url,
        )
        if normalized:
            items.append(normalized)
        if len(items) >= limit:
            break
    return items


class FatwaTool:
    """One external fatwa source adapter."""

    def __init__(self, source: FatwaSource):
        self.source = source

    async def search(
        self,
        client: HttpToolClient,
        query: str,
        limit: int = 5,
    ) -> List[Dict[str, str]]:
        url, params = self.source.search_url_for(query)
        try:
            text = await client.fetch_text(url, params=params or None)
        except ExternalToolError:
            return []

        stripped = (text or "").strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                payload = json.loads(stripped)
                raw_items = _extract_list_from_json(payload)
                normalized_items: List[Dict[str, str]] = []
                for raw in raw_items:
                    item = normalize_fatwa_item(
                        raw,
                        source=self.source.name,
                        source_label=self.source.label,
                        scholar=self.source.scholar,
                        base_url=self.source.base_url,
                    )
                    if item:
                        normalized_items.append(item)
                    if len(normalized_items) >= limit:
                        break
                if normalized_items:
                    return normalized_items
            except (ValueError, TypeError):
                # Not JSON despite the prefix; fall through to HTML parsing.
                pass

        try:
            return parse_fatwa_html(text, self.source, limit=limit)
        except Exception as exc:  # noqa: BLE001 - per-site graceful degradation
            logger.warning("[FatwaMCP] HTML parse failed for %s: %s", self.source.name, exc)
            return []


def build_default_tools() -> List[FatwaTool]:
    return [FatwaTool(source) for source in DEFAULT_FATWA_SOURCES]
