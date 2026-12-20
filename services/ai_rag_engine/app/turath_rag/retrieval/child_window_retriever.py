"""child_window_retriever.py
--------------------------
Turath coordinator for the child-window retrieval path (Phase 2).

Pipeline (single LLM generation afterwards, no second LLM pass):
1. Hybrid dense+sparse search across target collections (shared searcher).
2. RRF fusion across collections.
3. Select top-N child chunks with relative score threshold + dedupe.
4. Expand each selected child deterministically (Qdrant siblings, CDN fallback).
5. Build ``RetrievedWindow`` objects with exact page + snippet metadata.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.pipeline.retrieval.child_windows import (
    select_best_windows,
)
from services.ai_rag_engine.app.pipeline.retrieval.retrieved_window import (
    RetrievedWindow,
)
from ..config import turath_config
from ..reader_links import build_zad_reader_url
from ..ingestion.chunk_metadata import build_snippet, resolve_child_page_range
from ..ingestion.heading_slicer import TurathHeadingAnchorSlicer
from .collection_search import TurathCollectionSearcher
from .neighbor_expander import TurathNeighborExpander
from .result_fusion import ResultFusion
from .stateless_parent_fetcher import TurathStatelessParentFetcher

logger = logging.getLogger(__name__)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_turath_window(
    center: Dict[str, Any],
    expansion: Dict[str, Any],
    fallback_domain: str = "",
    fallback_madhhab: str = "",
) -> RetrievedWindow:
    """Builds a ``RetrievedWindow`` from a centre child candidate + expansion."""
    meta_raw = center.get("metadata") or {}
    raw_content = center.get("fallback_content", "") or ""
    source_type = str(meta_raw.get("source_type") or center.get("source_type") or "book").strip().lower()
    is_external = source_type in ("article", "fatwa") or bool(meta_raw.get("source") or center.get("source"))

    fallback_start = _as_int(
        center.get("child_start_page") or center.get("start_page"),
        default=1,
    ) or 1
    fallback_end = _as_int(center.get("child_end_page"), default=fallback_start) or fallback_start
    markers = TurathHeadingAnchorSlicer.extract_page_numbers(raw_content)
    if markers:
        page_start, page_end = min(markers), max(markers)
    else:
        page_start, page_end = resolve_child_page_range(
            raw_content,
            fallback_start=fallback_start,
            fallback_end=max(fallback_start, fallback_end),
        )

    snippet = (center.get("snippet") or "").strip() or build_snippet(raw_content)
    book_id_raw = center.get("book_id") or meta_raw.get("book_id")
    book_id = _as_int(book_id_raw) if book_id_raw else None

    category = meta_raw.get("category") or meta_raw.get("domain") or ""
    madhhab = meta_raw.get("sub_category") or meta_raw.get("madhhab") or fallback_madhhab or ""
    external_url = (
        meta_raw.get("url")
        or meta_raw.get("source_url")
        or center.get("url")
        or ""
    )
    if is_external:
        source_url = external_url
        chapter_url = external_url
    else:
        source_url = build_zad_reader_url(book_id, page_start) if book_id else meta_raw.get("source_url", "")
        chapter_url = (
            build_zad_reader_url(book_id, fallback_start) if book_id else ""
        )
    window_text = expansion.get("text") or raw_content
    if is_external:
        # Articles/fatwas are not page-indexed; strip synthetic Turath page markers.
        window_text = TurathHeadingAnchorSlicer.PAGE_MARKER_REGEX.sub(" ", window_text)
        window_text = "\n".join(line.strip() for line in window_text.splitlines() if line.strip())
        citation_pages = []
    else:
        # The LLM reads the full window (centre child + expanded neighbours), so
        # every page marker present in that text is a valid citation target.
        # Restricting citations to the centre child alone rejected accurate
        # neighbour-page citations and stripped them from the answer.
        window_markers = TurathHeadingAnchorSlicer.extract_page_numbers(window_text)
        citation_pages = sorted(set(window_markers)) or sorted(set(markers))
    chunk_id = center.get("chunk_id", "") or ""
    expansion_ids = [str(cid) for cid in (expansion.get("chunk_ids") or []) if cid]

    metadata: Dict[str, Any] = {
        "book_title": meta_raw.get("book_title", ""),
        "author": meta_raw.get("author", ""),
        "author_death": meta_raw.get("author_death"),
        "category": category,
        "sub_category": meta_raw.get("sub_category") or madhhab,
        "madhhab": madhhab,
        "hierarchy": center.get("hierarchy") or [],
        "chapter_title": center.get("chapter_title", ""),
        "snippet": snippet,
        "source_url": source_url,
        "chapter_url": chapter_url,
        "domain": category or meta_raw.get("domain") or fallback_domain,
        "engine": "turath_child_windows",
        "retrieval_mode": "child_windows",
        "collection": center.get("collection", ""),
        "window_source": expansion.get("source", "center"),
        "window_chunk_ids": expansion_ids,
        "citation_pages": citation_pages,
    }
    if is_external:
        normalized_source_type = source_type if source_type in ("article", "fatwa") else "article"
        metadata.update({
            "source_type": normalized_source_type,
            "source": meta_raw.get("source") or center.get("source") or "",
            "url": source_url,
            "date": meta_raw.get("date") or center.get("date") or "",
            "tags": meta_raw.get("tags") or center.get("tags") or [],
        })
    else:
        metadata.update({
            "book_id": book_id,
            "start_page": page_start,
            "end_page": page_end,
            "page_id": page_start,
            "matched_page": page_start,
            "source_type": "book",
        })

    score = center.get("rrf_score")
    if score is None:
        score = center.get("score", 0.0)

    return RetrievedWindow(
        parent_id=str(center.get("parent_id", "") or ""),
        content=window_text,
        original_content=window_text,
        metadata=metadata,
        best_child_score=_as_float(score),
        triggered_by=[chunk_id] if chunk_id else [],
        chunk_id=chunk_id,
        page_start=page_start,
        page_end=page_end,
        snippet=snippet,
        neighbor_chunk_ids=[cid for cid in expansion_ids if cid != chunk_id],
    )


class TurathChildWindowRetriever:
    """Retrieves focused Turath child windows instead of full parent chapters."""

    def __init__(
        self,
        cluster_managers: Dict[str, Any],
        parent_fetcher: Optional[TurathStatelessParentFetcher] = None,
        searcher: Optional[TurathCollectionSearcher] = None,
        expander: Optional[TurathNeighborExpander] = None,
    ):
        self.cluster_managers = cluster_managers
        self.parent_fetcher = parent_fetcher or TurathStatelessParentFetcher()
        self.searcher = searcher or TurathCollectionSearcher(cluster_managers)
        self.expander = expander or TurathNeighborExpander(cluster_managers, self.parent_fetcher)

    async def retrieve(
        self,
        query: str,
        dense_query: List[float],
        sparse_query: Optional[Dict[str, float]] = None,
        target_cluster: Optional[str] = None,
        target_collection: Optional[str] = None,
        book_id: Optional[int] = None,
        book_title: Optional[Any] = None,
        author: Optional[Any] = None,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
        source_scope: Optional[str] = None,
    ) -> List[RetrievedWindow]:
        """Returns selected child windows (possibly empty, never raises on empty)."""
        t0 = time.time()

        top_n = max(1, _as_int(settings.CHILD_WINDOW_TOP_N, 6))
        candidates_limit = max(top_n, _as_int(settings.CHILD_WINDOW_CANDIDATES, 24))
        neighbors = max(0, _as_int(settings.CHILD_WINDOW_NEIGHBORS, 1))
        score_ratio = _as_float(settings.CHILD_WINDOW_SCORE_RATIO, 0.7)

        collections = self.searcher.resolve_target_collections(
            domain=domain,
            madhhab=madhhab,
            target_cluster=target_cluster,
            target_collection=target_collection,
            source_scope=source_scope,
        )
        if not collections:
            return []

        candidate_lists = await self.searcher.search_collections(
            collections=collections,
            dense_query=dense_query,
            sparse_query=sparse_query,
            top_k=candidates_limit,
            book_id=book_id,
            author=author,
            book_title=book_title,
            domain=domain,
            madhhab=madhhab,
        )
        fused = ResultFusion.rrf_merge(
            candidate_lists,
            k=turath_config.rrf_k,
            top_n=candidates_limit,
        )
        selected = select_best_windows(
            fused,
            top_n=top_n,
            score_ratio=score_ratio,
        )
        if not selected:
            logger.info("[TurathChildWindowRetriever] No candidates for query=%r", query[:80])
            return []

        expansions = await asyncio.gather(
            *(self.expander.expand(center, neighbors) for center in selected),
            return_exceptions=True,
        )

        windows: List[RetrievedWindow] = []
        seen_chunk_ids: set = set()
        for center, expansion in zip(selected, expansions):
            if isinstance(expansion, Exception):
                logger.warning(
                    "[TurathChildWindowRetriever] Expansion failed for %s: %s",
                    center.get("chunk_id"),
                    expansion,
                )
                expansion = TurathNeighborExpander._center_fallback(center)
            window = build_turath_window(
                center=center,
                expansion=expansion,
                fallback_domain=domain or "",
                fallback_madhhab=madhhab or "",
            )
            if window.chunk_id and window.chunk_id in seen_chunk_ids:
                continue
            if window.chunk_id:
                seen_chunk_ids.add(window.chunk_id)
            windows.append(window)

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        logger.info(
            "[TurathChildWindowRetriever] query=%r | collections=%d fused=%d selected=%d windows=%d latency=%.1fms",
            query[:60],
            len(collections),
            len(fused),
            len(selected),
            len(windows),
            elapsed_ms,
        )
        return windows
