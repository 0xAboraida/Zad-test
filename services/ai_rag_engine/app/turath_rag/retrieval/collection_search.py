"""collection_search.py
---------------------
Shared Qdrant search layer for Turath collections.

Extracted from ``TurathFanoutRetriever`` so both the legacy parent-based path
and the new child-window path use the exact same dense + sparse hybrid search,
metadata filters, and strict-filter fallback behaviour.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..storage.collection_registry import TurathCollectionRegistry
from ..storage.qdrant_client_manager import TurathQdrantManager
from ..config import turath_config

logger = logging.getLogger(__name__)


def map_qdrant_point(point: Any, collection_name: str = "") -> Dict[str, Any]:
    """Maps a Qdrant scored point into the internal candidate chunk dict."""
    payload = getattr(point, "payload", None) or {}
    point_id = getattr(point, "id", None)
    return {
        "chunk_id": payload.get("chunk_id", str(point_id) if point_id is not None else ""),
        "previous_chunk_id": payload.get("previous_chunk_id"),
        "next_chunk_id": payload.get("next_chunk_id"),
        "score": getattr(point, "score", None),
        "parent_id": payload.get("parent_id", ""),
        "book_id": payload.get("book_id", 0),
        "child_index": payload.get("child_index"),
        "start_page": payload.get("start_page", 1),
        "end_page": payload.get("end_page", 1),
        "child_start_page": payload.get("child_start_page"),
        "child_end_page": payload.get("child_end_page"),
        "snippet": payload.get("snippet", ""),
        "chapter_title": payload.get("chapter_title", ""),
        "next_chapter_title": payload.get("next_chapter_title", ""),
        "hierarchy": payload.get("hierarchy", []),
        "fallback_content": payload.get("content", "") or payload.get("clean_content", ""),
        "metadata": payload.get("metadata", {}) or {},
        "collection": collection_name,
        # Phase 7: external article/fatwa source fields (kept additive for books).
        "source_type": payload.get("source_type")
        or (payload.get("metadata", {}) or {}).get("source_type")
        or "book",
        "source": payload.get("source")
        or (payload.get("metadata", {}) or {}).get("source")
        or "",
        "url": payload.get("url")
        or (payload.get("metadata", {}) or {}).get("url")
        or (payload.get("metadata", {}) or {}).get("source_url")
        or "",
        "date": payload.get("date")
        or (payload.get("metadata", {}) or {}).get("date")
        or "",
        "tags": payload.get("tags")
        or (payload.get("metadata", {}) or {}).get("tags")
        or [],
    }


class TurathCollectionSearcher:
    """Executes hybrid dense + sparse searches against Turath Qdrant collections."""

    _verified_collections: set = set()

    def __init__(self, cluster_managers: Dict[str, TurathQdrantManager]):
        self.cluster_managers = cluster_managers

    @staticmethod
    def resolve_target_collections(
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
        target_cluster: Optional[str] = None,
        target_collection: Optional[str] = None,
        source_scope: Optional[str] = None,
    ) -> List[str]:
        """Resolves the list of collections to query (same rules as fanout)."""
        if target_collection:
            return [target_collection]

        if source_scope:
            scoped = TurathCollectionRegistry.get_collections_for_query(
                domain=domain,
                madhhab=madhhab,
                source_scope=source_scope,
            )
            if scoped and scoped[0] == TurathCollectionRegistry.get_salafi_dawah_collection():
                return scoped

        if target_cluster:
            all_meta = TurathCollectionRegistry.get_all_collections_meta()
            return [
                name for name, meta in all_meta.items()
                if meta.get("cluster_id") == target_cluster
            ] or ["c1_zad_fiqh_hanbali_1"]

        return TurathCollectionRegistry.get_collections_for_query(domain, madhhab, source_scope=source_scope)

    async def search_single_collection(
        self,
        collection_name: str,
        dense_query: List[float],
        sparse_query: Optional[Dict[str, float]],
        top_k: int,
        book_id: Optional[int] = None,
        author: Optional[Any] = None,
        book_title: Optional[Any] = None,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Searches a single collection on its assigned cluster via async client."""
        cluster_id = TurathCollectionRegistry.get_cluster_for_collection(collection_name)
        qdrant = self.cluster_managers.get(cluster_id) or self.cluster_managers.get("cluster_1")
        if not qdrant or not qdrant.async_client:
            return []

        try:
            if collection_name not in self._verified_collections:
                exists = await qdrant.async_client.collection_exists(collection_name)
                if not exists:
                    logger.warning(
                        f"[TurathCollectionSearcher] Collection '{collection_name}' not found on cluster "
                        f"'{cluster_id}' ({str(qdrant.url)[:30]}...)."
                    )
                    return []
                self._verified_collections.add(collection_name)

            from qdrant_client.http import models

            conditions = []
            if book_id:
                conditions.append(models.FieldCondition(key="book_id", match=models.MatchValue(value=book_id)))

            def _build_field_condition(key: str, val: Any):
                if not val:
                    return None
                if isinstance(val, (list, tuple, set)):
                    clean_items = [str(x).strip() for x in val if x and str(x).strip()]
                    if not clean_items:
                        return None
                    if len(clean_items) == 1:
                        return models.FieldCondition(key=key, match=models.MatchValue(value=clean_items[0]))
                    return models.FieldCondition(key=key, match=models.MatchAny(any=clean_items))
                val_str = str(val).strip()
                if val_str:
                    return models.FieldCondition(key=key, match=models.MatchValue(value=val_str))
                return None

            if author:
                cond_author = _build_field_condition("metadata.author", author)
                if cond_author:
                    conditions.append(cond_author)

            if book_title:
                cond_book = _build_field_condition("metadata.book_title", book_title)
                if cond_book:
                    conditions.append(cond_book)

            if domain:
                cond_domain = _build_field_condition("metadata.category", domain) or _build_field_condition("metadata.domain", domain)
                if cond_domain:
                    conditions.append(cond_domain)

            if madhhab:
                cond_madhhab = _build_field_condition("metadata.sub_category", madhhab) or _build_field_condition("metadata.madhhab", madhhab)
                if cond_madhhab:
                    conditions.append(cond_madhhab)

            query_filter = models.Filter(must=conditions) if conditions else None

            def _to_results(points) -> List[Dict[str, Any]]:
                return [map_qdrant_point(p, collection_name) for p in points]

            async def _dense_search() -> List[Dict[str, Any]]:
                res = await qdrant.async_client.query_points(
                    collection_name=collection_name,
                    query=dense_query,
                    using="dense",
                    query_filter=query_filter,
                    limit=top_k,
                    with_payload=True,
                )
                points = res.points if hasattr(res, "points") else (res or [])

                # Filter fallback: if strict metadata filter matched 0 points, fallback to broad search
                if not points and query_filter:
                    logger.warning(
                        f"[TurathCollectionSearcher] Strict filters on {collection_name} returned 0 results. "
                        "Triggering broad semantic search fallback (filters=None)."
                    )
                    fallback_res = await qdrant.async_client.query_points(
                        collection_name=collection_name,
                        query=dense_query,
                        using="dense",
                        query_filter=None,
                        limit=top_k,
                        with_payload=True,
                    )
                    points = fallback_res.points if hasattr(fallback_res, "points") else (fallback_res or [])
                results = _to_results(points)
                for item in results:
                    item["dense_score"] = item.get("score")
                return results

            async def _sparse_search() -> List[Dict[str, Any]]:
                if not sparse_query:
                    return []
                try:
                    sparse_vector = models.SparseVector(
                        indices=[int(k) for k in sparse_query.keys()],
                        values=[float(v) for v in sparse_query.values()],
                    )
                    res = await qdrant.async_client.query_points(
                        collection_name=collection_name,
                        query=sparse_vector,
                        using="sparse",
                        query_filter=query_filter,
                        limit=top_k,
                        with_payload=True,
                    )
                    points = res.points if hasattr(res, "points") else (res or [])
                    results = _to_results(points)
                    for item in results:
                        item["sparse_score"] = item.get("score")
                    return results
                except Exception as se:
                    logger.warning(
                        f"[TurathCollectionSearcher] Sparse search failed on {collection_name} ({se}). "
                        "Falling back to dense only."
                    )
                    return []

            use_sparse = turath_config.use_sparse and bool(sparse_query)
            if use_sparse:
                dense_results, sparse_results = await asyncio.gather(_dense_search(), _sparse_search())
            else:
                dense_results = await _dense_search()
                sparse_results = []

            logger.info(
                f"[TurathCollectionSearcher] {collection_name}: dense={len(dense_results)} "
                f"sparse={len(sparse_results)} (use_sparse={use_sparse})"
            )

            if sparse_results:
                from .result_fusion import ResultFusion
                fused = ResultFusion.rrf_merge(
                    [dense_results, sparse_results],
                    k=turath_config.rrf_k,
                    top_n=top_k * 2,
                )
                for item in fused:
                    item["collection_rrf_score"] = item.get("rrf_score")
                return fused
            return dense_results

        except Exception as e:
            logger.warning(f"[TurathCollectionSearcher] Search error on collection {collection_name}: {e}")
            return []

    async def search_collections(
        self,
        collections: List[str],
        dense_query: List[float],
        sparse_query: Optional[Dict[str, float]],
        top_k: int,
        **filters: Any,
    ) -> List[List[Dict[str, Any]]]:
        """Runs the single-collection search over all target collections in parallel."""
        tasks = [
            self.search_single_collection(
                collection_name=col,
                dense_query=dense_query,
                sparse_query=sparse_query,
                top_k=top_k,
                **filters,
            )
            for col in collections
        ]
        return list(await asyncio.gather(*tasks))
