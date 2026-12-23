"""neighbor_expander.py
---------------------
Deterministic local context expansion for child-window retrieval.

Strategy:
1. Primary: Qdrant scroll for sibling chunks sharing ``parent_id`` with
   ``child_index`` in ``[i - N, i + N]`` (no vector search).
2. Fallback: fetch a small page window around the centre child's pages from
   the Turath API/CDN using the existing RAM-cached parent fetcher.
3. Last resort: return the centre child content itself with a page marker.
"""

import logging
from typing import Any, Dict, List, Optional

from ..ingestion.heading_slicer import TurathHeadingAnchorSlicer
from ..storage.collection_registry import TurathCollectionRegistry
from ..storage.qdrant_client_manager import TurathQdrantManager
from .collection_search import map_qdrant_point
from .stateless_parent_fetcher import TurathStatelessParentFetcher

logger = logging.getLogger(__name__)


class TurathNeighborExpander:
    """Expands a selected child chunk into a small, page-aware context window."""

    def __init__(
        self,
        cluster_managers: Dict[str, TurathQdrantManager],
        parent_fetcher: Optional[TurathStatelessParentFetcher] = None,
        max_neighbor_span: int = 12,
    ):
        self.cluster_managers = cluster_managers
        self.parent_fetcher = parent_fetcher or TurathStatelessParentFetcher()
        self.max_neighbor_span = max(1, int(max_neighbor_span))

    @staticmethod
    def _as_int(value: Any) -> Optional[int]:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _center_pages(cls, center: Dict[str, Any]) -> tuple[int, int]:
        pages = TurathHeadingAnchorSlicer.extract_page_numbers(center.get("fallback_content", ""))
        if pages:
            return min(pages), max(pages)
        start = cls._as_int(center.get("child_start_page")) or cls._as_int(center.get("start_page")) or 1
        end = cls._as_int(center.get("child_end_page")) or start
        return start, max(start, end)

    @staticmethod
    def _ensure_page_marker(content: str, page: int) -> str:
        if not content:
            return ""
        if TurathHeadingAnchorSlicer.PAGE_MARKER_REGEX.search(content):
            return content
        return f"[ص: {page}]\n{content}"

    async def _scroll_neighbors(
        self,
        center: Dict[str, Any],
        neighbors: int,
        direction: str = "both",
    ) -> List[Dict[str, Any]]:
        parent_id = center.get("parent_id")
        center_index = self._as_int(center.get("child_index"))
        collection_name = center.get("collection")
        if not parent_id or center_index is None or not collection_name:
            return []

        cluster_id = TurathCollectionRegistry.get_cluster_for_collection(collection_name)
        qdrant = self.cluster_managers.get(cluster_id) or self.cluster_managers.get("cluster_1")
        if not qdrant or not qdrant.async_client:
            return []

        from qdrant_client.http import models

        norm_dir = (direction or "both").strip().lower()
        if norm_dir == "prev":
            low = max(1, center_index - neighbors)
            high = center_index
        elif norm_dir == "next":
            low = center_index
            high = center_index + neighbors
        else:
            low = max(1, center_index - neighbors)
            high = center_index + neighbors

        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="parent_id",
                    match=models.MatchValue(value=parent_id),
                ),
                models.FieldCondition(
                    key="child_index",
                    range=models.Range(gte=low, lte=high),
                ),
            ]
        )

        async def _scroll_with_filter(scroll_filter, limit: int) -> List[Dict[str, Any]]:
            result = await qdrant.async_client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            points = result[0] if isinstance(result, tuple) else result
            chunks: List[Dict[str, Any]] = []
            for point in points or []:
                chunk = map_qdrant_point(point, collection_name)
                idx = self._as_int(chunk.get("child_index"))
                if idx is not None and low <= idx <= high:
                    chunk["child_index"] = idx
                    chunks.append(chunk)
            chunks.sort(key=lambda c: c.get("child_index", 0))
            return chunks

        chunks = await _scroll_with_filter(scroll_filter, max(5, high - low + 2))
        if chunks:
            return chunks

        # Compatibility path for collections that store the index only inside
        # chunk_id (no top-level child_index payload field): scan the parent and
        # filter locally instead of returning zero neighbors.
        try:
            parent_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="parent_id",
                        match=models.MatchValue(value=parent_id),
                    )
                ]
            )
            return await _scroll_with_filter(parent_filter, max(256, high - low + 2))
        except Exception:
            return []

    async def _fetch_cdn_window(
        self,
        center: Dict[str, Any],
        neighbors: int,
    ) -> Optional[Dict[str, Any]]:
        book_id = self._as_int(center.get("book_id"))
        if not book_id:
            return None
        page_start, page_end = self._center_pages(center)
        low = max(1, page_start - neighbors)
        high = page_end + neighbors
        if high - low + 1 > self.max_neighbor_span:
            high = low + self.max_neighbor_span - 1

        pages = await self.parent_fetcher.fetch_pages_window(book_id, low, high)
        if not pages:
            return None
        text = "\n\n".join(
            TurathNeighborExpander._ensure_page_marker((page_text or "").strip(), page)
            for page, page_text in pages
            if (page_text or "").strip()
        )
        if not text.strip():
            return None
        return {
            "source": "cdn",
            "text": text,
            "chunk_ids": [],
            "pages": [page for page, _ in pages],
        }

    @staticmethod
    def _center_fallback(center: Dict[str, Any]) -> Dict[str, Any]:
        page_start, _ = TurathNeighborExpander._center_pages(center)
        raw = center.get("fallback_content", "") or ""
        text = TurathNeighborExpander._ensure_page_marker(raw, page_start)
        chunk_id = center.get("chunk_id", "")
        return {
            "source": "center",
            "text": text,
            "chunk_ids": [chunk_id] if chunk_id else [],
            "pages": [page_start],
        }

    async def expand(
        self,
        center: Dict[str, Any],
        neighbors: int = 1,
        direction: str = "both",
    ) -> Dict[str, Any]:
        """Returns ``{source, text, chunk_ids, pages, direction, steps}`` for the centre child."""
        norm_dir = (direction or "both").strip().lower()
        if norm_dir not in ("keep", "prev", "next", "both"):
            norm_dir = "both"

        neighbor_count = 0 if norm_dir == "keep" else max(0, min(int(neighbors or 0), self.max_neighbor_span))
        page_start, _ = self._center_pages(center)

        if neighbor_count > 0:
            try:
                chunks = await self._scroll_neighbors(center, neighbor_count, direction=norm_dir)
                if chunks:
                    parts: List[str] = []
                    chunk_ids: List[str] = []
                    pages: List[int] = []
                    for chunk in chunks:
                        chunk_page, _ = self._center_pages(chunk)
                        content = self._ensure_page_marker(
                            chunk.get("fallback_content", "") or "",
                            chunk_page,
                        )
                        if content.strip():
                            parts.append(content)
                        if chunk.get("chunk_id"):
                            chunk_ids.append(str(chunk["chunk_id"]))
                        if chunk_page not in pages:
                            pages.append(chunk_page)
                    if parts:
                        return {
                            "source": "qdrant",
                            "text": "\n\n".join(parts),
                            "chunk_ids": chunk_ids,
                            "chunks": chunks,
                            "pages": sorted(pages),
                            "direction": norm_dir,
                            "steps": neighbor_count,
                        }
            except Exception as exc:
                logger.warning(
                    "[TurathNeighborExpander] Qdrant neighbor scroll failed for %s: %s",
                    center.get("parent_id"),
                    exc,
                )

            try:
                cdn_window = await self._fetch_cdn_window(center, neighbor_count)
                if cdn_window:
                    cdn_window["direction"] = norm_dir
                    cdn_window["steps"] = neighbor_count
                    return cdn_window
            except Exception as exc:
                logger.warning(
                    "[TurathNeighborExpander] CDN neighbor fallback failed for book=%s page=%s: %s",
                    center.get("book_id"),
                    page_start,
                    exc,
                )

        fallback = self._center_fallback(center)
        fallback["direction"] = "keep"
        fallback["steps"] = 0
        return fallback
