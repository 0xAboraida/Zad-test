"""
retrieval_service.py
--------------------
The Entry Point for the Document Retrieval Pipeline.

Flow:
    1. Initialization & Warmup: Eagerly creates embedding models and database clients.
    2. Multi-Query Execution: Receives multiple extracted questions from the preprocessor.
    3. Delegation: Spawns parallel tasks for each question and sends them to the `ParentChildRetriever`.
    4. Aggregation: Collects all retrieved parent documents across all questions, deduplicates them (keeping the highest score), and returns the final sorted context.

Why a Retrieval Service?
    Managing multiple Qdrant clusters, multiple MongoDB databases, Dense vs Sparse vectors, 
    and Reranking models can get extremely complex. This service acts as a clean facade. 
    The Orchestrator just calls `retrieve_multi()` and this service handles the parallel execution 
    and aggregation automatically.
"""

import os
import logging
import time
import asyncio
from typing import List, Dict, Any, Optional

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.models.embedding_models.factory import get_embedding_model, ModelType
from services.ai_rag_engine.app.infrastructure.qdrant_db.qdrant_router import qdrant_router
from services.ai_rag_engine.app.pipeline.retrieval.dense_retriever import DenseRetriever
from services.ai_rag_engine.app.pipeline.retrieval.sparse_retriever import SparseRetriever
from services.ai_rag_engine.app.pipeline.retrieval.hybrid_search import HybridRetriever
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import ParentChildRetriever, RetrievedParent
from services.ai_rag_engine.app.pipeline.retrieval.parent_child_v2 import ParentChildRetrieverV2
from services.ai_rag_engine.app.infrastructure.sqlite_db.sqlite_manager import TurathDBManager
from services.ai_rag_engine.app.infrastructure.hf_data.hf_data_manager import HFDataManager

logger = logging.getLogger(__name__)

class RetrievalService:
    def __init__(self):
        logger.info(f"[RetrievalService] Initializing RetrievalService | Backend: '{settings.RAG_STORAGE_BACKEND}'")
        self.embedding_model = get_embedding_model(ModelType.BGE_M3)
        self.storage_backend = settings.RAG_STORAGE_BACKEND
        self._retrievers: Dict[str, Any] = {}
        self._sqlite_manager: Optional[TurathDBManager] = None
        self._hf_data_manager: Optional[HFDataManager] = None

        if self.storage_backend == "hf_data":
            logger.info("[RetrievalService] Mode is 'hf_data'. Initializing Hugging Face Data manager.")
            self._hf_data_manager = HFDataManager(
                repo_id=settings.HF_DATASET_REPO,
                token=settings.HF_TOKEN,
                local_db_path=settings.SQLITE_DB_PATH or None
            )

    def _get_sqlite_manager(self) -> TurathDBManager:
        if self._sqlite_manager is None:
            db_path = None
            if self._hf_data_manager:
                db_path = self._hf_data_manager.ensure_local_db()
            elif settings.SQLITE_DB_PATH:
                db_path = settings.SQLITE_DB_PATH
            self._sqlite_manager = TurathDBManager(db_path=db_path)
        return self._sqlite_manager

    def _get_or_create_retriever(self, domain: str):
        if domain in self._retrievers:
            return self._retrievers[domain]
        
        qdrant_client, _ = qdrant_router.get_client_and_collection(domain)
        
        hybrid_retriever = HybridRetriever(
            self.embedding_model,
            qdrant_client,
            rrf_k=settings.RAG_RRF_K,
            dense_top_k_multiplier=settings.RAG_DENSE_MULTIPLIER
        )
        
        # ── Dual-Path Strategy ──────────────────────────────────────────────
        if self.storage_backend == "hf_data":
            logger.info(f"[RetrievalService] Creating ParentChildRetrieverV2 (HF Data / SQLite) for domain='{domain}'")
            sqlite_mgr = self._get_sqlite_manager()
            parent_retriever = ParentChildRetrieverV2(
                hybrid_retriever=hybrid_retriever,
                sqlite_manager=sqlite_mgr,
                child_top_k=getattr(settings, "RAG_SINGLE_QUERY_CHILD_TOP_K", 20)
            )
        else:
            # Default "mongo" path (Production unchanged)
            logger.info(f"[RetrievalService] Creating ParentChildRetriever (MongoDB) for domain='{domain}'")
            parent_retriever = ParentChildRetriever(
                hybrid_retriever=hybrid_retriever,
                env_vars=dict(os.environ),
                child_top_k=getattr(settings, "RAG_SINGLE_QUERY_CHILD_TOP_K", 20)
            )

        self._retrievers[domain] = parent_retriever
        return parent_retriever

    async def warm_up_all(self):
        """Eagerly load and connect clients asynchronously."""
        if self.storage_backend == "hf_data":
            logger.info("[RetrievalService] Starting eager warmup for HF Data mode")
            if self._hf_data_manager:
                await asyncio.to_thread(self._hf_data_manager.ensure_local_db)
            self._get_sqlite_manager()
            logger.info("[RetrievalService] HF Data mode warmup complete! (Skipped 12 MongoDB clusters)")
            return

        # Old Mongo warmup path
        logger.info("[RetrievalService] Starting eager warmup for all MongoDB databases")
        sem = asyncio.Semaphore(2)

        async def warm_domain(domain):
            async with sem:
                try:
                    retriever = self._get_or_create_retriever(domain)
                    if hasattr(retriever, "warm_up_mongo"):
                        await asyncio.to_thread(retriever.warm_up_mongo, domain)
                except Exception as e:
                    logger.warning(f"[RetrievalService] Warmup failed for domain='{domain}': {e}")

        tasks = [warm_domain(domain) for domain in settings.SUPPORTED_DOMAINS]
        await asyncio.gather(*tasks)
        logger.info("[RetrievalService] All MongoDB databases warmed up successfully")



    async def retrieve_multi(self, queries: List[str], domain: str, madhhab: Optional[str] = None, custom_filters: Optional[Dict[str, Any]] = None, multi_filters: Optional[List[Dict[str, Any]]] = None) -> List[RetrievedParent]:
        logger.info(f"[RetrievalService] Parallel retrieval started: queries={len(queries)} domain='{domain}'")
        start_t = time.time()
        
        if not queries:
            return []

        if len(queries) == 1:
            parent_top_k = getattr(settings, "RAG_SINGLE_QUERY_PARENT_TOP_K", 7)
            child_top_k = getattr(settings, "RAG_SINGLE_QUERY_CHILD_TOP_K", 20)
        else:
            parent_top_k = getattr(settings, "RAG_MULTI_QUERY_PARENT_TOP_K", 5)
            child_top_k = getattr(settings, "RAG_MULTI_QUERY_CHILD_TOP_K", 15)

        base_filters = {}
        if custom_filters:
            base_filters.update(custom_filters)

        parent_retriever = self._get_or_create_retriever(domain)
        _, collection_name = qdrant_router.get_client_and_collection(domain)

        tasks = []
        for i, q in enumerate(queries):
            q_filters = base_filters.copy()
            if multi_filters and i < len(multi_filters) and multi_filters[i]:
                q_filters.update(multi_filters[i])
                
            tasks.append(
                parent_retriever.aretrieve(
                    query=q,
                    collection_name=collection_name,
                    child_top_k=child_top_k,
                    parent_top_k=parent_top_k,
                    filters=q_filters
                )
            )

        results_lists = await asyncio.gather(*tasks)

        all_parents: Dict[str, RetrievedParent] = {}
        for res_list in results_lists:
            for parent in res_list:
                if parent.parent_id in all_parents:
                    if parent.best_child_score > all_parents[parent.parent_id].best_child_score:
                        all_parents[parent.parent_id] = parent
                else:
                    all_parents[parent.parent_id] = parent

        final_results = list(all_parents.values())
        final_results.sort(key=lambda p: p.best_child_score, reverse=True)
        return final_results

try:
    retrieval_service = RetrievalService()
except Exception as _e:
    logger.critical(
        f"[RetrievalService] Failed to initialize at startup: {_e}. "
        "Check QDRANT URLs, API keys, and embedding model availability.",
        exc_info=True
    )
    raise

