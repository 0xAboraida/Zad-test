import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from .base_retriever import RetrievedChunk
from .hybrid_search import HybridRetriever
from .parent_child import RetrievedParent
from ...infrastructure.sqlite_db.sqlite_manager import TurathDBManager
from ...config.settings import settings

logger = logging.getLogger(__name__)


def _log_chunks_metadata(stage_name: str, items: List[Any], limit: int = None):
    """Helper to cleanly print chunks/parents metadata without content."""
    if not items:
        return

    # If verbose is disabled, only print a clean 1-line summary for Final Parents stage
    if not settings.VERBOSE_RETRIEVAL_LOGS:
        if "Final Parents" in stage_name:
            books_gen = (getattr(item, "metadata", {}).get("book_title") for item in items)
            unique_books = list(dict.fromkeys(b for b in books_gen if b))
            books_str = ", ".join(unique_books) if unique_books else "N/A"
            logger.info(f"      🟢 [Retrieval] {stage_name}: {len(items)} docs from ({books_str})")
        return

    items_to_log = items[:limit] if limit else items
    logger.info(f"      [RetrievalService] [Log - {stage_name}] Total: {len(items)}")
    for i, item in enumerate(items_to_log, 1):
        if hasattr(item, "best_child_score"):
            score = item.best_child_score
        else:
            score = getattr(item, "score", 0.0)
            
        meta = getattr(item, "metadata", {})
        book = meta.get("book_title", "N/A")
        hierarchy = meta.get("hierarchy", "N/A")
        
        if isinstance(hierarchy, list):
            hierarchy_str = " > ".join([str(h) for h in hierarchy])
        else:
            hierarchy_str = str(hierarchy)
            
        if len(hierarchy_str) > 60:
            hierarchy_str = hierarchy_str[:60] + "..."
            
        logger.info(f"      [RetrievalService]      {i}. [Score: {score:.4f}] Book: {book} | {hierarchy_str}")


class ParentChildRetrieverV2:
    """
    V2 Retriever that expands results from child chunks (in Qdrant)
    to full parent documents fetched from SQLite (TurathDBManager).
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        sqlite_manager: TurathDBManager,
        child_top_k: int = 30,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.sqlite_manager = sqlite_manager
        self.child_top_k = child_top_k
        from ...pipeline.preprocessing.data_preprocessing.cleaner import ArabicTextCleaner
        self._cleaner = ArabicTextCleaner(remove_tashkeel=True)

    def retrieve(
        self,
        query: str,
        collection_name: str,
        child_top_k: int = 10,
        parent_top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedParent]:
        # ── Step 1: Retrieve child chunks from Qdrant via Hybrid Search ──────
        logger.info(f"[ParentChild V2] Step 1: Sync Hybrid search | child_top_k={child_top_k}")
        child_chunks: List[RetrievedChunk] = self.hybrid_retriever.retrieve(
            query=query,
            collection_name=collection_name,
            top_k=child_top_k,
            filters=filters,
        )

        if not child_chunks:
            logger.warning("[ParentChild V2] No child chunks returned from Qdrant.")
            return []

        _log_chunks_metadata("Stage 1 - Raw Child Chunks (Hybrid Search)", child_chunks)

        from services.ai_rag_engine.app.models.embedding_models.reranker import reranker_service
        if reranker_service.enabled:
            logger.info(f"[ParentChild V2] Reranking {len(child_chunks)} child chunks...")
            child_chunks = reranker_service.rerank(query, child_chunks, score_threshold=-1.5)
            _log_chunks_metadata("Stage 1.5 - Reranked Child Chunks", child_chunks)

        # ── Step 2: Identify unique parents ──────────
        logger.info("[ParentChild V2] Step 2: Grouping parents")

        parent_map: Dict[str, Dict] = {}

        for chunk in child_chunks:
            parent_id = chunk.parent_id
            if not parent_id:
                logger.debug(f"  Chunk '{chunk.chunk_id}' has no parent_id, skipping.")
                continue

            if parent_id not in parent_map:
                parent_map[parent_id] = {
                    "score":     chunk.score,
                    "child_ids": [chunk.chunk_id],
                    "metadata":  chunk.metadata,
                }
            else:
                existing = parent_map[parent_id]
                if chunk.score > existing["score"]:
                    existing["score"] = chunk.score
                existing["child_ids"].append(chunk.chunk_id)

        logger.info(f"[ParentChild V2] Grouping complete | {len(parent_map)} unique parents identified")

        # ── Step 3: Fast Bulk Fetch parents from SQLite ───────────────────────
        logger.info(f"[ParentChild V2] Step 3: Bulk Fetching {len(parent_map)} parents from SQLite")
        sqlite_t = time.time()
        
        parent_ids = list(parent_map.keys())
        fetched_docs = self.sqlite_manager.get_parent_chunks_bulk(parent_ids)

        results: List[RetrievedParent] = []
        for parent_id, info in parent_map.items():
            doc = fetched_docs.get(parent_id)
            if not doc:
                logger.warning(f"[ParentChild V2] Parent {parent_id} not found in SQLite.")
                continue

            original_content = doc.get("content", "")
            content = self._cleaner.clean(original_content)

            # Standardize metadata keys to match what Generation/Citations expect
            meta = {
                "book_title": doc.get("title", info["metadata"].get("book_title", "")),
                "author": doc.get("author", info["metadata"].get("author", "")),
                "author_death": doc.get("author_death", info["metadata"].get("author_death", "")),
                "hijri_century": doc.get("hijri_century", info["metadata"].get("hijri_century", 15)),
                "domain": doc.get("domain", info["metadata"].get("domain", "")),
                "madhhab": doc.get("madhhab", info["metadata"].get("madhhab", "")),
                "page_id": doc.get("page_id", info["metadata"].get("page_id", 1)),
                "part": doc.get("part", info["metadata"].get("part", 1)),
                "total_parts": doc.get("total_parts", info["metadata"].get("total_parts", 1)),
                "source_url": doc.get("source_url", info["metadata"].get("source_url", "")),
                "hierarchy": doc.get("hierarchy", info["metadata"].get("hierarchy", [])),
            }

            results.append(
                RetrievedParent(
                    parent_id=parent_id,
                    content=content,
                    original_content=original_content,
                    metadata=meta,
                    best_child_score=info["score"],
                    triggered_by=info["child_ids"],
                )
            )

        logger.info(f"[Timer] SQLite bulk fetching ({len(results)} parents) took {time.time() - sqlite_t:.4f}s")

        _log_chunks_metadata("Stage 2 - Raw Parents (Pre-Rerank)", results)

        # Sort the fetched parents by the highest child score that triggered them
        results.sort(key=lambda p: p.best_child_score, reverse=True)
        results = results[:parent_top_k]

        _log_chunks_metadata(f"Stage 3 - Final Parents (Top {len(results)})", results)

        logger.info(f"[ParentChild V2] Sync Retrieval Complete | Returning {len(results)} parent documents")
        return results

    async def aretrieve(self, *args, **kwargs):
        import asyncio
        return await asyncio.to_thread(self.retrieve, *args, **kwargs)

    def close(self):
        """Not strictly needed for SQLite, but kept for compatibility."""
        pass
