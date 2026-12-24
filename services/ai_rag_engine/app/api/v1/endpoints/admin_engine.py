"""
admin_engine.py
---------------
API endpoints for managing, toggling, testing, and comparing RAG engines:
1. GET  /api/v1/admin/engine/status   -> Current active mode, cluster health, and stats.
2. POST /api/v1/admin/engine/mode     -> Set active mode ('auto', 'turath', 'mongo', 'hosted_corpus').
3. POST /api/v1/admin/engine/test     -> Test a query on a specific engine.
4. POST /api/v1/admin/engine/compare  -> Run query concurrently on the engines via asyncio.gather and compare results!
"""

import time
import asyncio
import logging
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, BackgroundTasks

from services.ai_rag_engine.app.config.engine_runtime import engine_manager
from services.ai_rag_engine.app.turath_rag.storage.cluster_registry import TurathClusterRegistry
from services.ai_rag_engine.app.pipeline.retrieval.retrieval_service import retrieval_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/admin/engine", tags=["Admin Engine Control"])


class SetModeRequest(BaseModel):
    mode: str = Field(..., description="Engine mode: 'auto', 'turath', 'mongo', or 'hosted_corpus'")


class TestQueryRequest(BaseModel):
    query: str
    domain: Optional[str] = "فقه"
    engine: Optional[str] = Field("turath", description="'turath', 'mongo', or 'hosted_corpus'")
    response_mode: Optional[str] = "student"
    retrieval_mode: Optional[str] = Field(
        None,
        description="Optional retrieval mode override: 'parent', 'child_windows', or 'hosted_passages'",
    )
    genres: Optional[List[str]] = Field(
        None,
        max_length=20,
        description="Optional book-genre slugs (hosted path only). See GET /genres.",
    )


class CompareQueryRequest(BaseModel):
    query: str
    domain: Optional[str] = "فقه"
    response_mode: Optional[str] = "student"
    retrieval_mode: Optional[str] = None
    genres: Optional[List[str]] = Field(None, max_length=20)


class SetRerankerRequest(BaseModel):
    enabled: bool


class SetRetrievalModeRequest(BaseModel):
    mode: str = Field(..., description="Retrieval mode: 'parent', 'child_windows', or 'hosted_passages'")


@router.get("/genres")
async def get_book_genres():
    """Lists the canonical book-genre filter options for the hosted path."""
    from services.ai_rag_engine.app.integrations.hosted_corpus import list_book_genres

    genres = list_book_genres()
    return {"status": "success", "count": len(genres), "genres": genres}


@router.get("/status")
async def get_engine_status():
    """Returns the runtime engine mode and health metrics for both Mongo and Turath."""
    status_info = engine_manager.get_status()
    from services.ai_rag_engine.app.integrations.hosted_corpus import (
        get_hosted_corpus_status,
    )

    hosted_status = get_hosted_corpus_status()

    # Turath Clusters stats
    cluster_reg = TurathClusterRegistry()
    turath_info = cluster_reg.get_all_clusters_info()
    turath_points = sum(c.get("points_count", 0) for c in turath_info)
    turath_healthy = all(c.get("is_healthy", False) for c in turath_info) if turath_info else False

    # Mongo stats
    from services.ai_rag_engine.app.pipeline.retrieval.parent_child import mongo_pool
    mongo_active_clients = len(getattr(mongo_pool, '_pool', {}))
    mongo_warmed = mongo_active_clients > 0

    return {
        "status": "success",
        "engine_mode": status_info["active_mode"],
        "use_reranker": status_info.get("use_reranker", False),
        "retrieval_mode": status_info.get("retrieval_mode", "parent"),
        "valid_retrieval_modes": status_info.get("valid_retrieval_modes", []),
        "retrieval_mode_description": status_info.get("retrieval_mode_description", ""),
        "description": status_info["description"],
        "valid_modes": status_info["valid_modes"],
        "turath": {
            "healthy": turath_healthy,
            "clusters_count": len(turath_info),
            "total_points": turath_points,
            "clusters": turath_info
        },
        "mongo": {
            "is_active_in_current_mode": status_info["is_mongo_active"],
            "warmed_up": mongo_warmed,
            "active_clients": mongo_active_clients
        },
        "hosted_corpus": {
            **hosted_status,
            "is_active_in_current_mode": status_info.get("is_hosted_corpus_active", False),
        },
    }


@router.post("/mode")
async def set_engine_mode(req: SetModeRequest, bg_tasks: BackgroundTasks):
    """Switches the active RAG engine ('auto', 'turath', 'mongo')."""
    try:
        res = engine_manager.set_mode(req.mode)

        # If switching to mongo or auto, warm up MongoDB in the background if not already warmed up
        if req.mode.lower() in ["mongo", "auto"]:
            from services.ai_rag_engine.app.pipeline.retrieval.parent_child import mongo_pool
            if len(getattr(mongo_pool, '_pool', {})) == 0:
                bg_tasks.add_task(retrieval_service.warm_up_all)

        return res
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"[AdminEngine] Error changing mode: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to change engine mode: {e}")


@router.post("/reranker")
async def set_reranker_status(req: SetRerankerRequest):
    """Enables or disables the Cross-Encoder Reranker across all engines."""
    try:
        return engine_manager.set_use_reranker(req.enabled)
    except Exception as e:
        logger.error(f"[AdminEngine] Error toggling reranker: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to toggle reranker: {e}")


@router.post("/retrieval-mode")
async def set_retrieval_mode(req: SetRetrievalModeRequest):
    """Switches the global retrieval path between legacy 'parent' and 'child_windows'."""
    try:
        return engine_manager.set_retrieval_mode(req.mode)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"[AdminEngine] Error changing retrieval mode: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to change retrieval mode: {e}")


@router.post("/test")
async def test_single_engine(req: TestQueryRequest):
    """Executes a query against a specific engine and returns the response with timing and details."""
    from services.ai_rag_engine.app.pipeline.orchestrator import orchestrator

    target_engine = req.engine.lower().strip()
    if target_engine not in ["turath", "mongo", "hosted_corpus"]:
        raise HTTPException(
            status_code=400,
            detail="engine must be one of 'turath', 'mongo', or 'hosted_corpus'",
        )

    t0 = time.time()
    try:
        response_data = await orchestrator.generate_chat_response(
            query=req.query,
            domain=req.domain or "فقه",
            session_id=None,
            response_mode=req.response_mode or "student",
            preferred_engine=target_engine,
            retrieval_mode=req.retrieval_mode,
            genres=req.genres,
        )
        latency_ms = round((time.time() - t0) * 1000, 1)

        return {
            "status": "success",
            "engine": target_engine,
            "latency_ms": latency_ms,
            "query": req.query,
            "domain": req.domain,
            "answer": response_data.get("answer", ""),
            "citations": response_data.get("citations", {}),
            "engine_used": response_data.get("engine_used", target_engine),
            "retrieval_mode_used": response_data.get("retrieval_mode_used"),
            "context": response_data.get("context", [])
        }
    except Exception as e:
        latency_ms = round((time.time() - t0) * 1000, 1)
        logger.error(f"[AdminEngine] Test query error on {target_engine}: {e}", exc_info=True)
        return {
            "status": "error",
            "engine": target_engine,
            "latency_ms": latency_ms,
            "error": str(e)
        }


@router.post("/compare")
async def compare_both_engines(req: CompareQueryRequest):
    """
    Executes the query concurrently on BOTH engines (Turath and Mongo) using asyncio.gather.
    Returns side-by-side results, latencies, citations, and performance comparison.
    """
    from services.ai_rag_engine.app.pipeline.orchestrator import orchestrator

    domain = req.domain or "فقه"
    response_mode = req.response_mode or "student"

    t_global_start = time.time()

    async def run_turath():
        t0 = time.time()
        try:
            res = await orchestrator.generate_chat_response(
                query=req.query,
                domain=domain,
                session_id=None,
                response_mode=response_mode,
                preferred_engine="turath",
                retrieval_mode=req.retrieval_mode,
                genres=req.genres,
            )
            return {
                "status": "success",
                "engine": "turath",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "answer": res.get("answer", ""),
                "citations": res.get("citations", {}),
                "engine_used": res.get("engine_used", "turath"),
                "retrieval_mode_used": res.get("retrieval_mode_used"),
                "context": res.get("context", [])
            }
        except Exception as e:
            return {
                "status": "error",
                "engine": "turath",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "error": str(e)
            }

    async def run_mongo():
        t0 = time.time()
        try:
            res = await orchestrator.generate_chat_response(
                query=req.query,
                domain=domain,
                session_id=None,
                response_mode=response_mode,
                preferred_engine="mongo",
                retrieval_mode="parent",
                genres=req.genres,
            )
            return {
                "status": "success",
                "engine": "mongo",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "answer": res.get("answer", ""),
                "citations": res.get("citations", {}),
                "engine_used": res.get("engine_used", "mongo"),
                "retrieval_mode_used": res.get("retrieval_mode_used", "parent"),
                "context": res.get("context", [])
            }
        except Exception as e:
            return {
                "status": "error",
                "engine": "mongo",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "error": str(e)
            }

    async def run_hosted_corpus():
        from services.ai_rag_engine.app.integrations.hosted_corpus import (
            get_hosted_corpus_status,
        )

        if not get_hosted_corpus_status().get("available"):
            return {
                "status": "disabled",
                "engine": "hosted_corpus",
                "latency_ms": 0.0,
                "error": "Hosted corpus is disabled or not configured",
            }
        t0 = time.time()
        try:
            res = await orchestrator.generate_chat_response(
                query=req.query,
                domain=domain,
                session_id=None,
                response_mode=response_mode,
                preferred_engine="hosted_corpus",
                retrieval_mode="hosted_passages",
                genres=req.genres,
            )
            return {
                "status": "success",
                "engine": "hosted_corpus",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "answer": res.get("answer", ""),
                "citations": res.get("citations", {}),
                "engine_used": res.get("engine_used", "hosted_corpus"),
                "retrieval_mode_used": res.get("retrieval_mode_used", "hosted_passages"),
                "context": res.get("context", []),
            }
        except Exception as e:
            return {
                "status": "error",
                "engine": "hosted_corpus",
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "error": str(e),
            }

    # Run concurrently via asyncio.gather!
    turath_res, mongo_res, hosted_corpus_res = await asyncio.gather(
        run_turath(),
        run_mongo(),
        run_hosted_corpus(),
        return_exceptions=False
    )

    total_latency_ms = round((time.time() - t_global_start) * 1000, 1)

    # Calculate winner and performance delta
    turath_lat = turath_res.get("latency_ms", 999999)
    mongo_lat = mongo_res.get("latency_ms", 999999)

    winner = "tie"
    speedup_pct = 0.0
    if turath_res.get("status") == "success" and mongo_res.get("status") == "success":
        if turath_lat < mongo_lat:
            winner = "turath"
            speedup_pct = round(((mongo_lat - turath_lat) / max(mongo_lat, 1)) * 100, 1)
        elif mongo_lat < turath_lat:
            winner = "mongo"
            speedup_pct = round(((turath_lat - mongo_lat) / max(turath_lat, 1)) * 100, 1)

    return {
        "query": req.query,
        "domain": domain,
        "total_wall_time_ms": total_latency_ms,
        "winner_speed": winner,
        "speedup_percentage": speedup_pct,
        "turath": turath_res,
        "mongo": mongo_res,
        "hosted_corpus": hosted_corpus_res,
    }


# ==============================================================================
# TURATH CATALOG MANAGEMENT ENDPOINTS
# ==============================================================================

class AddCatalogBookRequest(BaseModel):
    title: str
    author: Optional[str] = "مؤلف معتمد"
    domain: str = "فقه"
    madhhab: Optional[str] = "حنبلي"
    collection: Optional[str] = "c1_zad_fiqh"
    aliases: Optional[List[str]] = None


class DeleteCatalogBookRequest(BaseModel):
    title: str


@router.get("/catalog")
async def get_turath_catalog():
    """Returns the list of active books and authors registered in Turath Qdrant catalog."""
    from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
    books = turath_catalog_manager.get_all_books()
    return {
        "status": "success",
        "total_books": len(books),
        "books": books
    }


@router.post("/catalog/sync")
async def sync_turath_catalog():
    """Scans all registered active Qdrant collections to automatically extract and register indexed books."""
    from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
    result = await turath_catalog_manager.sync_from_qdrant()
    return result


@router.post("/catalog/add")
async def add_book_to_catalog(req: AddCatalogBookRequest):
    """Manually adds or updates a book in the Turath catalog."""
    from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
    entry = turath_catalog_manager.add_book(
        title=req.title,
        author=req.author,
        domain=req.domain,
        madhhab=req.madhhab,
        collection=req.collection,
        aliases=req.aliases or []
    )
    return {
        "status": "success",
        "message": f"تمت إضافة الكتاب '{req.title}' بنجاح إلى فهرس تراث المعتمد.",
        "book": entry
    }


@router.delete("/catalog")
async def delete_book_from_catalog(req: DeleteCatalogBookRequest):
    """Deletes a book from the Turath catalog."""
    from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
    success = turath_catalog_manager.delete_book(req.title)
    if not success:
        raise HTTPException(status_code=404, detail=f"Book '{req.title}' not found in Turath catalog.")
    return {
        "status": "success",
        "message": f"تم حذف الكتاب '{req.title}' من فهرس تراث."
    }

