"""collection_search.py
---------------------
Shared Qdrant search layer for Turath collections.

Extracted from ``TurathFanoutRetriever`` so both the legacy parent-based path
and the new child-window path use the exact same dense + sparse hybrid search,
metadata filters, and strict-filter fallback behaviour.
"""

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ..storage.collection_registry import TurathCollectionRegistry
from ..storage.qdrant_client_manager import TurathQdrantManager
from ..config import turath_config

logger = logging.getLogger(__name__)


def _as_positive_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_book_id_from_ids(payload: Dict[str, Any]) -> Optional[int]:
    """Extracts the Turath book id from legacy chunk/parent ids when absent in payload."""
    for key in ("chunk_id", "parent_id"):
        raw = str(payload.get(key) or "")
        match = re.match(r"^(?:child|parent|turath_[cp])_(\d+)", raw)
        if match:
            return _as_positive_int(match.group(1))
    return None


def _parse_child_index_from_chunk_id(chunk_id: Any) -> Optional[int]:
    """Extracts the trailing child index from ids like ``child_3162_6021_396_5``."""
    match = re.search(r"_(\d+)$", str(chunk_id or ""))
    if not match:
        return None
    parsed = int(match.group(1))
    return parsed if parsed >= 0 else None


def map_qdrant_point(point: Any, collection_name: str = "") -> Dict[str, Any]:
    """Maps a Qdrant scored point into the internal candidate chunk dict."""
    payload = getattr(point, "payload", None) or {}
    point_id = getattr(point, "id", None)
    raw_meta = payload.get("metadata", {}) or {}
    chunk_id = payload.get("chunk_id", str(point_id) if point_id is not None else "")

    book_id = _as_positive_int(payload.get("book_id")) or _as_positive_int(raw_meta.get("book_id"))
    if not book_id:
        book_id = _parse_book_id_from_ids(payload) or 0

    child_index = payload.get("child_index")
    if child_index is None:
        child_index = _parse_child_index_from_chunk_id(chunk_id)

    hierarchy = payload.get("hierarchy")
    if not hierarchy:
        hierarchy = raw_meta.get("hierarchy") or []
    chapter_title = payload.get("chapter_title") or ""
    if not chapter_title and isinstance(raw_meta.get("hierarchy"), dict):
        chapter_title = str(raw_meta["hierarchy"].get("kitab") or "")

    return {
        "chunk_id": chunk_id,
        "previous_chunk_id": payload.get("previous_chunk_id"),
        "next_chunk_id": payload.get("next_chunk_id"),
        "score": getattr(point, "score", None),
        "parent_id": payload.get("parent_id", ""),
        "book_id": book_id,
        "child_index": child_index,
        "total_children": payload.get("total_children"),
        "start_page": payload.get("start_page", 1),
        "end_page": payload.get("end_page", 1),
        "child_start_page": payload.get("child_start_page"),
        "child_end_page": payload.get("child_end_page"),
        "snippet": payload.get("snippet", ""),
        "chapter_title": chapter_title,
        "next_chapter_title": payload.get("next_chapter_title", ""),
        "hierarchy": hierarchy,
        "fallback_content": payload.get("content", "") or payload.get("clean_content", ""),
        "metadata": raw_meta,
        "collection": collection_name,
        # Phase 7: external article/fatwa source fields (kept additive for books).
        "source_type": payload.get("source_type")
        or raw_meta.get("source_type")
        or "book",
        "source": payload.get("source")
        or raw_meta.get("source")
        or "",
        "url": payload.get("url")
        or raw_meta.get("url")
        or raw_meta.get("source_url")
        or "",
        "date": payload.get("date")
        or raw_meta.get("date")
        or "",
        "tags": payload.get("tags")
        or raw_meta.get("tags")
        or [],
    }


# Payload field mapping per collection. Only fields and values that actually
# exist in the stored points are used; unrelated filters are skipped instead of
# sending guaranteed-zero exact-match conditions.
_COLLECTION_FILTER_SCHEMA: Dict[str, Dict[str, Any]] = {
    "c1_zad_fiqh": {
        "book_id_field": "book_id",
        "domain": (
            "metadata.category",
            {
                "فقه": "الفقه الحنبلي",
                "الفقه": "الفقه الحنبلي",
                "الفقه الحنبلي": "الفقه الحنبلي",
                "أصول الفقه": "الفقه الحنبلي",
                "اصول الفقه": "الفقه الحنبلي",
                "fiqh": "الفقه الحنبلي",
            },
        ),
        "madhhab": (
            "metadata.sub_category",
            {
                "حنبلي": "الفقه الحنبلي",
                "الحنبلي": "الفقه الحنبلي",
                "حنابلي": "الفقه الحنبلي",
                "الحنابلي": "الفقه الحنبلي",
                "حنابلة": "الفقه الحنبلي",
                "الحنابلة": "الفقه الحنبلي",
                "hanbali": "الفقه الحنبلي",
                "fiqh_hanbali": "الفقه الحنبلي",
            },
        ),
    },
    "zad_hadith_collection": {
        "book_id_field": None,
        "domain": (
            "metadata.domain",
            {
                "الحديث": "الحديث",
                "حديث": "الحديث",
                "علوم الحديث": "الحديث",
                "hadith": "الحديث",
            },
        ),
        "madhhab": None,
    },
    "zad_nahwSarf_collection": {
        "book_id_field": None,
        "domain": (
            "metadata.domain",
            {
                "علوم اللغة": "النحو والصرف",
                "النحو والصرف": "النحو والصرف",
                "النحو": "النحو والصرف",
                "الصرف": "النحو والصرف",
                "اللغة": "النحو والصرف",
                "اللغة العربية": "النحو والصرف",
                "lugha": "النحو والصرف",
            },
        ),
        "madhhab": None,
    },
    "zad_tarikh_collection": {
        "book_id_field": None,
        "domain": (
            "metadata.domain",
            {
                "التاريخ": "التاريخ",
                "تاريخ": "التاريخ",
                "tarikh": "التاريخ",
            },
        ),
        "madhhab": None,
    },
}


def _resolve_schema_value(schema: Optional[Tuple[str, Dict[str, str]]], value: Any) -> Optional[Tuple[str, str]]:
    """Maps an input label to ``(payload_field, stored_value)`` or ``None``."""
    if not schema or value is None:
        return None
    field, mapping = schema
    key = str(value).strip()
    if not key:
        return None
    stored = mapping.get(key)
    if stored is None:
        stored = mapping.get(key.lower())
    if stored is None:
        return None
    return field, stored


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
        """Resolves target collections for the new child-window path.

        Only new-schema collections are eligible. Legacy collections
        (hadith/nahw/tarikh) stay exclusive to the legacy parent path, so a
        domain without a new-system collection resolves to an empty list and
        the orchestrator can fall back to the legacy system instead of mixing
        payload schemas.
        """
        if target_collection:
            if TurathCollectionRegistry.is_new_system_collection(target_collection):
                return [target_collection]
            if (
                TurathCollectionRegistry.is_salafi_dawah_enabled()
                and target_collection == TurathCollectionRegistry.get_salafi_dawah_collection()
            ):
                return [target_collection]
            logger.warning(
                "[TurathCollectionSearcher] Ignoring target_collection='%s' in child_windows mode: "
                "it is not a new-system collection.",
                target_collection,
            )

        collections = TurathCollectionRegistry.get_new_system_collections(
            domain=domain,
            madhhab=madhhab,
            source_scope=source_scope,
        )
        if target_cluster:
            collections = [
                name
                for name in collections
                if TurathCollectionRegistry.get_cluster_for_collection(name) == target_cluster
            ]
        return collections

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

            schema = _COLLECTION_FILTER_SCHEMA.get(collection_name) or {}
            conditions = []
            applied_filters: List[str] = []
            skipped_filters: List[str] = []

            if book_id:
                if schema.get("book_id_field"):
                    conditions.append(models.FieldCondition(key="book_id", match=models.MatchValue(value=book_id)))
                    applied_filters.append(f"book_id={book_id}")
                else:
                    skipped_filters.append(f"book_id={book_id} (unsupported by collection payload)")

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
                    applied_filters.append(f"author={author}")

            if book_title:
                cond_book = _build_field_condition("metadata.book_title", book_title)
                if cond_book:
                    conditions.append(cond_book)
                    applied_filters.append(f"book_title={book_title}")

            if domain:
                resolved_domain = _resolve_schema_value(schema.get("domain"), domain)
                if resolved_domain:
                    field, value = resolved_domain
                    conditions.append(models.FieldCondition(key=field, match=models.MatchValue(value=value)))
                    applied_filters.append(f"{field}={value} (from domain={domain})")
                else:
                    skipped_filters.append(f"domain={domain} (not mapped for collection)")

            if madhhab:
                resolved_madhhab = _resolve_schema_value(schema.get("madhhab"), madhhab)
                if resolved_madhhab:
                    field, value = resolved_madhhab
                    conditions.append(models.FieldCondition(key=field, match=models.MatchValue(value=value)))
                    applied_filters.append(f"{field}={value} (from madhhab={madhhab})")
                else:
                    skipped_filters.append(f"madhhab={madhhab} (not mapped for collection)")

            query_filter = models.Filter(must=conditions) if conditions else None
            if skipped_filters:
                logger.debug(
                    "[TurathCollectionSearcher] %s skipped filters: %s",
                    collection_name,
                    ", ".join(skipped_filters),
                )

            def _to_results(points) -> List[Dict[str, Any]]:
                return [map_qdrant_point(p, collection_name) for p in points]

            async def _dense_search(filter_obj) -> List[Dict[str, Any]]:
                res = await qdrant.async_client.query_points(
                    collection_name=collection_name,
                    query=dense_query,
                    using="dense",
                    query_filter=filter_obj,
                    limit=top_k,
                    with_payload=True,
                )
                points = res.points if hasattr(res, "points") else (res or [])
                results = _to_results(points)
                for item in results:
                    item["dense_score"] = item.get("score")
                return results

            async def _sparse_search(filter_obj) -> List[Dict[str, Any]]:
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
                        query_filter=filter_obj,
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
            dense_results: List[Dict[str, Any]] = []
            sparse_results: List[Dict[str, Any]] = []
            fallback_used = False

            if use_sparse:
                dense_results, sparse_results = await asyncio.gather(
                    _dense_search(query_filter),
                    _sparse_search(query_filter),
                )
            else:
                dense_results = await _dense_search(query_filter)

            # Filter fallback: if strict metadata filter matched 0 dense points,
            # retry with filters=None. Sparse search must follow the exact same
            # effective filter, otherwise hybrid fusion loses sparse hits.
            if not dense_results and query_filter:
                fallback_used = True
                logger.warning(
                    "[TurathCollectionSearcher] Strict filters on %s returned 0 dense results. "
                    "Triggering broad semantic search fallback (filters=None). failed_filters=[%s]",
                    collection_name,
                    ", ".join(applied_filters) or "-",
                )
                dense_results = await _dense_search(None)
                if use_sparse and not sparse_results:
                    sparse_results = await _sparse_search(None)

            logger.info(
                f"[TurathCollectionSearcher] {collection_name}: dense={len(dense_results)} "
                f"sparse={len(sparse_results)} (use_sparse={use_sparse}, "
                f"filter_fallback={fallback_used}, filters=[{', '.join(applied_filters) or '-'}])"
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
