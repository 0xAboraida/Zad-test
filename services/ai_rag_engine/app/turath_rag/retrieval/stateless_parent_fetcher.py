"""
stateless_parent_fetcher.py
---------------------------
Stateless Parent Fetcher: Dynamically retrieves parent sections from
Turath CDN/API in real-time concurrently with zero disk storage.
Uses an in-memory RAM LRU cache for millisecond-level repeated hits.
"""

import httpx
import asyncio
import logging
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict

from ..config import turath_config
from ..models import RetrievedParentLive
from ..reader_links import build_zad_reader_url
from ..ingestion.heading_slicer import TurathHeadingAnchorSlicer

logger = logging.getLogger(__name__)


class TurathStatelessParentFetcher:
    """
    Fetches full parent chapters from Turath on-the-fly during RAG retrieval.
    Zero disk usage: only caches pages temporarily in RAM.
    """

    def __init__(self, max_ram_cache_pages: int = 2500):
        # In-memory RAM LRU Cache: (book_id, page_num) -> page_text
        self._cache: OrderedDict[Tuple[int, int], str] = OrderedDict()
        self.max_cache_size = max_ram_cache_pages
        self.api_url = turath_config.api_base_url
        self.ver = turath_config.api_version
        self.slicer = TurathHeadingAnchorSlicer()
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(max_keepalive_connections=40, max_connections=60)
            self._client = httpx.AsyncClient(timeout=8.0, limits=limits)
        return self._client

    def _get_from_cache(self, book_id: int, page: int) -> Optional[str]:
        key = (book_id, page)
        if key in self._cache:
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _put_in_cache(self, book_id: int, page: int, text: str) -> None:
        key = (book_id, page)
        self._cache[key] = text
        self._cache.move_to_end(key)
        if len(self._cache) > self.max_cache_size:
            # Evict oldest item
            self._cache.popitem(last=False)

    async def fetch_page(self, client: httpx.AsyncClient, book_id: int, page: int) -> str:
        """Fetches a single page with RAM cache check."""
        cached = self._get_from_cache(book_id, page)
        if cached is not None:
            return cached

        url = f"{self.api_url}/page?book_id={book_id}&pg={page}&{self.ver}"
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("text", "")
                self._put_in_cache(book_id, page, text)
                return text
        except Exception as e:
            logger.warning(f"[TurathParentFetcher] Failed to fetch page {page} for book {book_id}: {e}")

        return ""

    async def fetch_pages_window(
        self,
        book_id: int,
        start_page: int,
        end_page: int,
    ) -> List[Tuple[int, str]]:
        """Fetches a small page range concurrently and returns ``(page, labeled_text)``."""
        if start_page > end_page:
            return []
        page_nums = list(range(max(1, int(start_page)), int(end_page) + 1))
        client = self._get_client()
        texts = await asyncio.gather(
            *(self.fetch_page(client, book_id, page) for page in page_nums),
            return_exceptions=True,
        )
        pages: List[Tuple[int, str]] = []
        for page, raw in zip(page_nums, texts):
            if not isinstance(raw, str) or not raw.strip():
                continue
            labeled = self.slicer.format_page_slice(raw, page)
            if labeled:
                pages.append((page, labeled))
        return pages

    async def fetch_parent_content(
        self,
        book_id: int,
        start_page: int,
        end_page: int,
        chapter_title: Optional[str] = None,
        next_chapter_title: Optional[str] = None,
        target_page: Optional[int] = None
    ) -> str:
        """
        Concurrently fetches pages spanning the parent chapter, merges them,
        and applies smart heading slicing if chapter_title is provided.
        - Dynamically centers window around target_page for large multi-page chapters.
        - Uses next_chapter_title to trim subsequent chapter leakage on the end page.
        """
        span_length = max(1, end_page - start_page + 1)
        if span_length <= 8:
            actual_start = start_page
            actual_end = end_page
        else:
            # Large chapter spanning > 8 pages: center 8-page window around target child page
            if target_page and target_page >= start_page:
                actual_start = max(start_page, target_page - 2)
                actual_end = min(end_page, actual_start + 7)
            else:
                actual_start = start_page
                actual_end = min(end_page, start_page + 7)

        page_nums = list(range(actual_start, actual_end + 1))

        client = self._get_client()
        tasks = [self.fetch_page(client, book_id, p) for p in page_nums]
        pages_texts = await asyncio.gather(*tasks, return_exceptions=True)

        valid_texts = []
        for res in pages_texts:
            if isinstance(res, str) and res.strip():
                valid_texts.append(res.strip())

        if not valid_texts:
            return ""

        if chapter_title:
            # Only trim next title if fetched window reaches the chapter end
            next_anchor = next_chapter_title if (actual_end >= end_page and next_chapter_title) else None
            # Only trim start if our window begins at the chapter start
            curr_anchor = chapter_title if actual_start == start_page else ""

            sliced = self.slicer.slice_section(
                raw_pages=valid_texts,
                start_page=1,
                end_page=len(valid_texts),
                current_title=curr_anchor or chapter_title,
                next_title=next_anchor
            )
            if sliced and len(sliced) > 30:
                return sliced

        return "\n\n".join(valid_texts)

    async def enrich_retrieved_parents(
        self,
        parents_data: List[Dict[str, Any]]
    ) -> List[RetrievedParentLive]:
        """
        Enriches a list of candidate parents (from Qdrant search) with live Turath content concurrently.
        """
        async def process_single(p: Dict[str, Any]) -> RetrievedParentLive:
            book_id = p.get("book_id", 0)
            start_p = p.get("start_page", 1)
            end_p = p.get("end_page", start_p)
            c_title = p.get("chapter_title", "")
            next_c_title = p.get("next_chapter_title", "")
            target_p = p.get("target_page") or start_p
            source_type = str(p.get("source_type") or "book").strip().lower()
            source = p.get("source") or ""
            external_url = p.get("url") or p.get("source_url") or ""
            is_external = source_type in ("article", "fatwa") or bool(source) or bool(p.get("url"))

            if is_external:
                # Articles/fatwas already ship their full clean text in the payload.
                final_content = p.get("fallback_content", "")
            else:
                live_text = await self.fetch_parent_content(
                    book_id,
                    start_p,
                    end_p,
                    chapter_title=c_title,
                    next_chapter_title=next_c_title,
                    target_page=target_p
                )
                # Fallback to child text if network request failed
                final_content = live_text if live_text.strip() else p.get("fallback_content", "")

            source_url = (
                external_url
                if is_external
                else build_zad_reader_url(book_id, target_p)
            )

            return RetrievedParentLive(
                parent_id=p.get("parent_id", ""),
                book_id=book_id,
                book_title=p.get("book_title", ""),
                author=p.get("author", ""),
                chapter_title=p.get("chapter_title", ""),
                hierarchy=p.get("hierarchy", []),
                start_page=start_p,
                end_page=end_p,
                content=final_content,
                best_child_score=p.get("best_score", 0.0),
                triggered_by_chunk_ids=p.get("child_ids", []),
                source_url=source_url,
                domain=p.get("domain", ""),
                madhhab=p.get("madhhab", ""),
                matched_page=int(target_p or start_p),
                snippet=p.get("snippet", ""),
                source_type=source_type,
                source=source,
                date=p.get("date", "") or "",
                tags=list(p.get("tags") or []),
                collection=p.get("collection", "") or "",
                url=external_url,
            )

        tasks = [process_single(p) for p in parents_data]
        return await asyncio.gather(*tasks)
