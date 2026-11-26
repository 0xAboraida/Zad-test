"""
fanout_retriever.py
-------------------
Parallel Multi-Collection Hybrid Retriever for Turath RAG.
Performs simultaneous fan-out queries across targeted Qdrant collections
and dynamically expands results into live Turath parent documents with real-time trace logs.
"""

import time
import asyncio
import logging
from typing import List, Dict, Any, Optional, Tuple, AsyncGenerator

from ..storage.qdrant_client_manager import TurathQdrantManager
from ..storage.collection_registry import TurathCollectionRegistry
from .stateless_parent_fetcher import TurathStatelessParentFetcher
from .result_fusion import ResultFusion
from ..ingestion.heading_slicer import TurathHeadingAnchorSlicer
from ..models import RetrievedParentLive
from ..config import turath_config

logger = logging.getLogger(__name__)


class TurathFanoutRetriever:
    """
    High-performance parallel retriever querying multiple domain/madhhab collections
    and synthesizing live parents with zero disk storage and detailed execution logs.
    """

    _verified_collections: set = set()

    def __init__(
        self,
        cluster_managers: Dict[str, TurathQdrantManager],
        parent_fetcher: Optional[TurathStatelessParentFetcher] = None
    ):
        self.cluster_managers = cluster_managers
        self.parent_fetcher = parent_fetcher or TurathStatelessParentFetcher()

    async def _search_single_collection(
        self,
        collection_name: str,
        dense_query: List[float],
        sparse_query: Optional[Dict[str, float]],
        top_k: int,
        book_id: Optional[int] = None,
        author: Optional[Any] = None,
        book_title: Optional[Any] = None,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None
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
                        f"[TurathFanoutRetriever] Collection '{collection_name}' not found on cluster '{cluster_id}' ({str(qdrant.url)[:30]}...)."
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

            # Execute query_points for dense vector search
            res = await qdrant.async_client.query_points(
                collection_name=collection_name,
                query=dense_query,
                using="dense",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True
            )
            points = res.points if hasattr(res, "points") else (res or [])

            # Filter fallback: if strict metadata filter matched 0 points, fallback to broad search
            if not points and query_filter:
                logger.warning(
                    f"[TurathFanoutRetriever] Strict filters on {collection_name} returned 0 results. "
                    "Triggering broad semantic search fallback (filters=None)."
                )
                fallback_res = await qdrant.async_client.query_points(
                    collection_name=collection_name,
                    query=dense_query,
                    using="dense",
                    query_filter=None,
                    limit=top_k,
                    with_payload=True
                )
                points = fallback_res.points if hasattr(fallback_res, "points") else (fallback_res or [])

            results = []
            for p in points:
                payload = p.payload or {}
                results.append({
                    "chunk_id": payload.get("chunk_id", str(p.id)),
                    "score": p.score,
                    "parent_id": payload.get("parent_id", ""),
                    "book_id": payload.get("book_id", 0),
                    "start_page": payload.get("start_page", 1),
                    "end_page": payload.get("end_page", 1),
                    "chapter_title": payload.get("chapter_title", ""),
                    "next_chapter_title": payload.get("next_chapter_title", ""),
                    "hierarchy": payload.get("hierarchy", []),
                    "fallback_content": payload.get("content", "") or payload.get("clean_content", ""),
                    "metadata": payload.get("metadata", {}),
                    "collection": collection_name
                })
            return results

        except Exception as e:
            logger.warning(f"[TurathFanoutRetriever] Search error on collection {collection_name}: {e}")
            return []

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
        child_top_k: int = 15,
        parent_top_k: int = 5
    ) -> Tuple[List[RetrievedParentLive], List[Dict[str, Any]], List[str]]:
        """
        Executes parallel multi-collection retrieval and enriches with live Turath parents.
        Returns: (enriched_parents, formatted_children, execution_logs)
        """
        logs: List[str] = []
        t0 = time.time()
        logs.append(f"🔍 [0ms] استلام الاستعلام: '{query}'")

        # 1. Determine target collections
        if target_collection:
            target_collections = [target_collection]
            logs.append(f"🎯 [{(time.time()-t0)*1000:.1f}ms] تحديد المجموعة المستهدفة حصراً: {target_collection}")
        else:
            # Query active registered collections
            all_meta = TurathCollectionRegistry.get_all_collections_meta()
            if target_cluster:
                target_collections = [
                    k for k, v in all_meta.items()
                    if v.get("cluster_id") == target_cluster
                ] or ["c1_zad_fiqh_hanbali_1"]
                logs.append(f"🎯 [{(time.time()-t0)*1000:.1f}ms] تصفية المجموعات حسب الكلاستر ({target_cluster}): {target_collections}")
            else:
                target_collections = TurathCollectionRegistry.get_collections_for_query(domain, madhhab)
                logs.append(f"🌐 [{(time.time()-t0)*1000:.1f}ms] توجيه الاستعلام عبر المجموعات النشطة: {target_collections}")

        # Filter info log
        if book_id or author or book_title or madhhab:
            filter_desc = []
            if book_id: filter_desc.append(f"كتاب رقم: {book_id}")
            if book_title: filter_desc.append(f"كتاب: {book_title}")
            if author: filter_desc.append(f"مؤلف: {author}")
            if madhhab: filter_desc.append(f"مذهب: {madhhab}")
            logs.append(f"🛡️ [{(time.time()-t0)*1000:.1f}ms] تطبيق فلاتر الميتاداتا: {', '.join(filter_desc)}")

        # 2. Fire concurrent queries in parallel across collections
        t_search_start = time.time()
        tasks = [
            self._search_single_collection(
                collection_name=col,
                dense_query=dense_query,
                sparse_query=sparse_query,
                top_k=child_top_k,
                book_id=book_id,
                author=author,
                book_title=book_title,
                domain=domain,
                madhhab=madhhab
            )
            for col in target_collections
        ]
        all_candidate_lists = await asyncio.gather(*tasks)
        total_found = sum(len(lst) for lst in all_candidate_lists)
        logs.append(f"⚡ [{(time.time()-t0)*1000:.1f}ms] اكتمل البحث في Qdrant Cloud! تم العثور على {total_found} قطعة مطابقة (استغرق {(time.time()-t_search_start)*1000:.1f}ms)")

        # 3. Fuse results using RRF (Reciprocal Rank Fusion)
        fused_chunks = ResultFusion.rrf_merge(all_candidate_lists, k=turath_config.rrf_k, top_n=child_top_k * 2)

        if not fused_chunks:
            logs.append(f"⚠️ [{(time.time()-t0)*1000:.1f}ms] لم تتطابق أي قطعة في المجموعات المفحوصة.")
            return [], [], logs

        # Format matched child chunks
        formatted_children = [
            {
                "chunk_id": chunk.get("chunk_id", ""),
                "parent_id": chunk.get("parent_id", ""),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "rrf_score": round(float(chunk.get("rrf_score", 0.0)), 4),
                "book_id": chunk.get("book_id", 0),
                "book_title": chunk.get("metadata", {}).get("book_title", ""),
                "author": chunk.get("metadata", {}).get("author", ""),
                "chapter_title": chunk.get("chapter_title", ""),
                "hierarchy": chunk.get("hierarchy", []),
                "start_page": chunk.get("start_page", 1),
                "end_page": chunk.get("end_page", 1),
                "content": TurathHeadingAnchorSlicer.clean_turath_html(chunk.get("fallback_content", "")),
                "collection": chunk.get("collection", ""),
                "source_url": f"https://app.turath.io/book/{chunk.get('book_id', 0)}?page={chunk.get('start_page', 1)}"
            }
            for chunk in fused_chunks
        ]

        # 4. Group unique parents
        parent_candidates: Dict[str, Dict[str, Any]] = {}
        for chunk in fused_chunks:
            p_id = chunk.get("parent_id")
            if not p_id:
                continue

            if p_id not in parent_candidates:
                parent_candidates[p_id] = {
                    "parent_id": p_id,
                    "book_id": chunk.get("book_id", 0),
                    "start_page": chunk.get("start_page", 1),
                    "end_page": chunk.get("end_page", 1),
                    "chapter_title": chunk.get("chapter_title", ""),
                    "next_chapter_title": chunk.get("next_chapter_title", ""),
                    "target_page": chunk.get("start_page", 1),
                    "hierarchy": chunk.get("hierarchy", []),
                    "book_title": chunk.get("metadata", {}).get("book_title", ""),
                    "author": chunk.get("metadata", {}).get("author", ""),
                    "category": chunk.get("metadata", {}).get("category") or chunk.get("metadata", {}).get("domain", ""),
                    "sub_category": chunk.get("metadata", {}).get("sub_category") or chunk.get("metadata", {}).get("madhhab", ""),
                    "domain": chunk.get("metadata", {}).get("category") or chunk.get("metadata", {}).get("domain", ""),
                    "madhhab": chunk.get("metadata", {}).get("sub_category") or chunk.get("metadata", {}).get("madhhab", ""),
                    "chapter_url": chunk.get("metadata", {}).get("chapter_url") or f"https://app.turath.io/book/{chunk.get('book_id', 0)}?page={chunk.get('start_page', 1)}",
                    "best_score": chunk.get("rrf_score", chunk.get("score", 0.0)),
                    "fallback_content": chunk.get("fallback_content", ""),
                    "child_ids": [chunk.get("chunk_id")]
                }
            else:
                existing = parent_candidates[p_id]
                existing["child_ids"].append(chunk.get("chunk_id"))
                if chunk.get("rrf_score", 0.0) > existing["best_score"]:
                    existing["best_score"] = chunk.get("rrf_score")

        sorted_parents = sorted(parent_candidates.values(), key=lambda p: p["best_score"], reverse=True)[:parent_top_k]
        top_score = sorted_parents[0]["best_score"] if sorted_parents else 0.0
        logs.append(f"📊 [{(time.time()-t0)*1000:.1f}ms] تم دمج وترتيب النتائج بخوارزم RRF -> تجميع في {len(sorted_parents)} أبواب فقهية فريدة (أعلى تطابق: {top_score:.4f})")

        # 5. Stateless live parent enrichment (parallel CDN/API fetch + RAM Cache)
        t_enrich_start = time.time()
        enriched_parents = await self.parent_fetcher.enrich_retrieved_parents(sorted_parents)
        logs.append(f"📖 [{(time.time()-t0)*1000:.1f}ms] تم جلب نصوص الأبواب الأصلية من شبكة تراث CDN (استغرق {(time.time()-t_enrich_start)*1000:.1f}ms)")

        # 6. Optional Cross-Encoder Reranker
        try:
            from services.ai_rag_engine.app.config.engine_runtime import engine_manager
            from services.ai_rag_engine.app.models.embedding_models.reranker import reranker_service
            if engine_manager.get_use_reranker() and enriched_parents:
                t_rerank_start = time.time()
                logs.append(f"⚡ [{(time.time()-t0)*1000:.1f}ms] جاري تطبيق نموذج إعادة الترتيب الدقيق (Cross-Encoder Reranker)...")
                enriched_parents = await reranker_service.arerank(query, enriched_parents, score_threshold=-2.0)
                logs.append(f"🎯 [{(time.time()-t0)*1000:.1f}ms] تم الانتهاء من إعادة الترتيب بنجاح في {(time.time()-t_rerank_start)*1000:.1f}ms")
        except Exception as re_err:
            logger.warning(f"[TurathFanoutRetriever] Reranker notice: {re_err}")

        logs.append(f"✅ [{(time.time()-t0)*1000:.1f}ms] تم إنهاء عملية الاسترجاع بنجاح وإعداد {len(enriched_parents)} نتيجة جاهزة للاستشهاد!")

        return enriched_parents, formatted_children, logs

    async def retrieve_stream(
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
        child_top_k: int = 15,
        parent_top_k: int = 5
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Progressive streaming generator for RAG retrieval.
        Emits each step immediately (logs, children, then parents as they arrive)
        so the UI can display live progress without waiting for completion.
        """
        t0 = time.time()
        yield {"event": "log", "data": f"🔍 [0ms] استلام الاستعلام: '{query}'"}

        # 1. Determine target collections
        if target_collection:
            target_collections = [target_collection]
            yield {"event": "log", "data": f"🎯 [{(time.time()-t0)*1000:.1f}ms] تحديد المجموعة المستهدفة حصراً: {target_collection}"}
        else:
            all_meta = TurathCollectionRegistry.get_all_collections_meta()
            if target_cluster:
                target_collections = [
                    k for k, v in all_meta.items()
                    if v.get("cluster_id") == target_cluster
                ] or ["c1_zad_fiqh_hanbali_1"]
                yield {"event": "log", "data": f"🎯 [{(time.time()-t0)*1000:.1f}ms] تصفية المجموعات حسب الكلاستر ({target_cluster}): {target_collections}"}
            else:
                target_collections = TurathCollectionRegistry.get_collections_for_query(domain, madhhab)
                yield {"event": "log", "data": f"🌐 [{(time.time()-t0)*1000:.1f}ms] توجيه الاستعلام عبر المجموعات النشطة: {target_collections}"}

        if book_id or author or book_title or madhhab:
            filter_desc = []
            if book_id: filter_desc.append(f"كتاب رقم: {book_id}")
            if book_title: filter_desc.append(f"كتاب: {book_title}")
            if author: filter_desc.append(f"مؤلف: {author}")
            if madhhab: filter_desc.append(f"مذهب: {madhhab}")
            yield {"event": "log", "data": f"🛡️ [{(time.time()-t0)*1000:.1f}ms] تطبيق فلاتر الميتاداتا: {', '.join(filter_desc)}"}

        yield {"event": "log", "data": f"☁️ [{(time.time()-t0)*1000:.1f}ms] جاري استعلام فهارس المتجهات في Qdrant Cloud متوازياً..."}

        # 2. Parallel query
        t_search_start = time.time()
        tasks = [
            self._search_single_collection(
                collection_name=col,
                dense_query=dense_query,
                sparse_query=sparse_query,
                top_k=child_top_k,
                book_id=book_id,
                author=author,
                book_title=book_title,
                domain=domain,
                madhhab=madhhab
            )
            for col in target_collections
        ]
        all_candidate_lists = await asyncio.gather(*tasks)
        total_found = sum(len(lst) for lst in all_candidate_lists)
        yield {"event": "log", "data": f"⚡ [{(time.time()-t0)*1000:.1f}ms] اكتمل البحث في Qdrant Cloud! تم العثور على {total_found} قطعة مطابقة (استغرق {(time.time()-t_search_start)*1000:.1f}ms)"}

        # 3. Fuse results
        fused_chunks = ResultFusion.rrf_merge(all_candidate_lists, k=turath_config.rrf_k, top_n=child_top_k * 2)
        if not fused_chunks:
            yield {"event": "log", "data": f"⚠️ [{(time.time()-t0)*1000:.1f}ms] لم تتطابق أي قطعة في المجموعات المفحوصة."}
            yield {"event": "complete", "data": {"status": "no_results", "parents_count": 0, "children_count": 0}}
            return

        # Format matched child chunks and emit them IMMEDIATELY!
        formatted_children = [
            {
                "chunk_id": chunk.get("chunk_id", ""),
                "parent_id": chunk.get("parent_id", ""),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "rrf_score": round(float(chunk.get("rrf_score", 0.0)), 4),
                "book_id": chunk.get("book_id", 0),
                "book_title": chunk.get("metadata", {}).get("book_title", ""),
                "author": chunk.get("metadata", {}).get("author", ""),
                "chapter_title": chunk.get("chapter_title", ""),
                "hierarchy": chunk.get("hierarchy", []),
                "start_page": chunk.get("start_page", 1),
                "end_page": chunk.get("end_page", 1),
                "content": TurathHeadingAnchorSlicer.clean_turath_html(chunk.get("fallback_content", "")),
                "collection": chunk.get("collection", ""),
                "source_url": f"https://app.turath.io/book/{chunk.get('book_id', 0)}?page={chunk.get('start_page', 1)}"
            }
            for chunk in fused_chunks
        ]
        yield {"event": "children", "data": formatted_children}
        yield {"event": "log", "data": f"📦 [{(time.time()-t0)*1000:.1f}ms] تم بث {len(formatted_children)} قطعة فقهية فرعية (Child Chunks) مباشرة للواجهة!"}

        # 4. Group unique parents
        parent_candidates: Dict[str, Dict[str, Any]] = {}
        for chunk in fused_chunks:
            p_id = chunk.get("parent_id")
            if not p_id:
                continue

            if p_id not in parent_candidates:
                parent_candidates[p_id] = {
                    "parent_id": p_id,
                    "book_id": chunk.get("book_id", 0),
                    "start_page": chunk.get("start_page", 1),
                    "end_page": chunk.get("end_page", 1),
                    "chapter_title": chunk.get("chapter_title", ""),
                    "next_chapter_title": chunk.get("next_chapter_title", ""),
                    "target_page": chunk.get("start_page", 1),
                    "hierarchy": chunk.get("hierarchy", []),
                    "book_title": chunk.get("metadata", {}).get("book_title", ""),
                    "author": chunk.get("metadata", {}).get("author", ""),
                    "category": chunk.get("metadata", {}).get("category") or chunk.get("metadata", {}).get("domain", ""),
                    "sub_category": chunk.get("metadata", {}).get("sub_category") or chunk.get("metadata", {}).get("madhhab", ""),
                    "domain": chunk.get("metadata", {}).get("category") or chunk.get("metadata", {}).get("domain", ""),
                    "madhhab": chunk.get("metadata", {}).get("sub_category") or chunk.get("metadata", {}).get("madhhab", ""),
                    "chapter_url": chunk.get("metadata", {}).get("chapter_url") or f"https://app.turath.io/book/{chunk.get('book_id', 0)}?page={chunk.get('start_page', 1)}",
                    "best_score": chunk.get("rrf_score", chunk.get("score", 0.0)),
                    "fallback_content": chunk.get("fallback_content", ""),
                    "child_ids": [chunk.get("chunk_id")]
                }
            else:
                existing = parent_candidates[p_id]
                existing["child_ids"].append(chunk.get("chunk_id"))
                if chunk.get("rrf_score", 0.0) > existing["best_score"]:
                    existing["best_score"] = chunk.get("rrf_score")

        sorted_parents = sorted(parent_candidates.values(), key=lambda p: p["best_score"], reverse=True)[:parent_top_k]
        top_score = sorted_parents[0]["best_score"] if sorted_parents else 0.0
        yield {"event": "log", "data": f"📊 [{(time.time()-t0)*1000:.1f}ms] دمج النتائج وتجميعها في {len(sorted_parents)} أبواب فقهية فريدة (أعلى تطابق: {top_score:.4f})"}

        # 5. Progressively fetch and emit each parent as soon as it arrives!
        yield {"event": "log", "data": f"📖 [{(time.time()-t0)*1000:.1f}ms] جاري استجلاب نصوص الأبواب الشرعية الحية وتنقيتها من شبكة CDN..."}
        
        enriched_parents_list = []
        for idx, p in enumerate(sorted_parents):
            t_p_start = time.time()
            book_id_p = p.get("book_id", 0)
            start_p = p.get("start_page", 1)
            end_p = p.get("end_page", start_p)
            c_title = p.get("chapter_title", "")
            next_c_title = p.get("next_chapter_title", "")
            target_p = p.get("target_page")

            live_text = await self.parent_fetcher.fetch_parent_content(
                book_id_p,
                start_p,
                end_p,
                chapter_title=c_title,
                next_chapter_title=next_c_title,
                target_page=target_p
            )
            final_content = live_text if live_text.strip() else p.get("fallback_content", "")
            cleaned_content = TurathHeadingAnchorSlicer.clean_turath_html(final_content)

            parent_dict = {
                "parent_id": p.get("parent_id", ""),
                "book_id": book_id_p,
                "book_title": p.get("book_title", ""),
                "author": p.get("author", ""),
                "chapter_title": c_title,
                "hierarchy": p.get("hierarchy", []),
                "start_page": start_p,
                "end_page": end_p,
                "content_preview": cleaned_content[:400] + ("..." if len(cleaned_content) > 400 else ""),
                "full_content": cleaned_content,
                "score": round(float(p.get("best_score", 0.0)), 4),
                "source_url": f"https://app.turath.io/book/{book_id_p}?page={start_p}",
                "child_ids": p.get("child_ids", [])
            }
            enriched_parents_list.append(parent_dict)
            yield {"event": "parent", "data": parent_dict}
            yield {"event": "log", "data": f"📄 [{(time.time()-t0)*1000:.1f}ms] تم جلب وتصفية الباب #{idx+1}: '{c_title}' (ص {start_p}) في {(time.time()-t_p_start)*1000:.1f}ms"}

        total_ms = round((time.time() - t0) * 1000)
        yield {"event": "complete", "data": {
            "status": "success",
            "parents_count": len(enriched_parents_list),
            "children_count": len(formatted_children),
            "latency_ms": total_ms
        }}
        yield {"event": "log", "data": f"✅ [{(time.time()-t0)*1000:.1f}ms] تم إنهاء عملية الاسترجاع بنجاح في {total_ms}ms! جاهز للاستشهاد العلمي."}
