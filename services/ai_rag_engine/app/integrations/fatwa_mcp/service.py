"""service.py
-----------
Coordinates the fatwa tools, merges results round-robin across sources, dedupes
them, and converts each item into a ``RetrievedParent`` compatible object so the
existing citation + prompt pipeline can consume it unchanged.

Citations produced from fatwa items carry:
- ``source_type = "fatwa"``
- ``book_title`` = fatwa title
- ``author`` = scholar / site
- ``source_url`` = fatwa URL
- ``snippet`` = short answer excerpt
- ``engine = "fatwa_mcp"``
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Dict, List, Optional, Sequence

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent

from .client import HttpToolClient, TTLCache
from .normalizer import dedupe_fatwa_items
from .tools import FatwaSource, FatwaTool, build_default_tools

logger = logging.getLogger(__name__)


def _stable_id(item: Dict[str, str]) -> str:
    seed = (item.get("url") or "").strip() or f"{item.get('source', '')}:{item.get('title', '')}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
    return f"fatwa_{item.get('source') or 'site'}_{digest}"


def fatwa_item_to_parent(item: Dict[str, str]) -> RetrievedParent:
    """Converts a normalized fatwa item into a RetrievedParent-like object."""
    snippet = (item.get("snippet") or item.get("title") or "").strip()
    title = (item.get("title") or snippet[:80] or "فتوى").strip()
    source_label = item.get("source_label") or item.get("source") or "فتوى"
    scholar = item.get("scholar") or source_label
    url = item.get("url") or ""
    parent_id = _stable_id(item)

    metadata: Dict[str, object] = {
        "book_title": title,
        "author": scholar,
        "author_death": None,
        "chapter_title": source_label,
        "hierarchy": [source_label],
        "snippet": snippet,
        "source_url": url,
        "source": item.get("source") or "",
        "source_label": source_label,
        "source_type": "fatwa",
        "date": item.get("date") or "",
        "engine": "fatwa_mcp",
        "domain": "فتوى",
        "madhhab": "",
        "parent_id": parent_id,
        "chunk_id": parent_id,
    }
    return RetrievedParent(
        parent_id=parent_id,
        content=snippet or title,
        original_content=snippet or title,
        metadata=metadata,
        best_child_score=1.0,
        triggered_by=[parent_id],
    )


class FatwaService:
    def __init__(
        self,
        *,
        client: Optional[HttpToolClient] = None,
        tools: Optional[Sequence[FatwaTool]] = None,
        max_results: Optional[int] = None,
    ):
        self._client = client
        self._tools = list(tools) if tools is not None else build_default_tools()
        self._max_results = max_results

    @property
    def enabled(self) -> bool:
        return bool(getattr(settings, "ENABLE_FATWA_MCP", False))

    def _get_client(self) -> HttpToolClient:
        if self._client is None:
            self._client = HttpToolClient(
                timeout=float(getattr(settings, "FATWA_MCP_TIMEOUT_SECONDS", 4.0) or 4.0),
                max_retries=int(getattr(settings, "FATWA_MCP_MAX_RETRIES", 1) or 0),
                cache_ttl=float(getattr(settings, "FATWA_MCP_CACHE_TTL", 1800) or 0),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def search_items(self, query: str, limit: Optional[int] = None) -> List[Dict[str, str]]:
        query = (query or "").strip()
        if not query or not self._tools:
            return []
        total_limit = max(1, int(limit or self._max_results or getattr(settings, "FATWA_MCP_MAX_RESULTS", 3)))
        client = self._get_client()

        results = await asyncio.gather(
            *(tool.search(client, query, limit=total_limit) for tool in self._tools),
            return_exceptions=True,
        )

        per_source: List[List[Dict[str, str]]] = []
        for tool, result in zip(self._tools, results):
            if isinstance(result, Exception):
                logger.warning(
                    "[FatwaMCP] Source '%s' failed quietly: %s",
                    getattr(tool.source, "name", "unknown"),
                    result,
                )
                continue
            if result:
                per_source.append(result)

        # Interleave round-robin so one site never monopolizes the citation list.
        interleaved: List[Dict[str, str]] = []
        idx = 0
        while len(interleaved) < total_limit:
            added = False
            for items in per_source:
                if idx < len(items):
                    interleaved.append(items[idx])
                    added = True
                    if len(interleaved) >= total_limit:
                        break
            if not added:
                break
            idx += 1

        return dedupe_fatwa_items(interleaved)[:total_limit]

    async def search(self, query: str, limit: Optional[int] = None) -> List[RetrievedParent]:
        """Returns normalized fatwa results as RetrievedParent objects."""
        if not self.enabled:
            return []
        try:
            items = await self.search_items(query, limit=limit)
        except Exception as exc:  # noqa: BLE001 - never break the main RAG pipeline
            logger.warning("[FatwaMCP] Search failed quietly: %s", exc)
            return []
        return [fatwa_item_to_parent(item) for item in items]


fatwa_service = FatwaService()
