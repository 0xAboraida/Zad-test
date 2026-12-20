"""
routes.py
---------
FastAPI router for Turath Stateless RAG Admin Hub and Retrieval Bench.
Isolated and decoupled from Mongo RAG endpoints.
Supports dynamic multi-account Qdrant clusters, per-cluster collection management,
real-time book ingestion tracking, structural inspection with app.turath.io links,
and headless automated execution on Kaggle T4 GPU.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from pathlib import Path
import asyncio
import json
import os
import logging

from ..storage.qdrant_client_manager import TurathQdrantManager
from ..storage.collection_registry import TurathCollectionRegistry
from ..storage.cluster_registry import TurathClusterRegistry
from ..ingestion.chunk_batcher import TurathChunkBatcher
from ..ingestion.turath_inspector import TurathBookInspector
from ..ingestion.kaggle_runner import TurathKaggleRunner
from ..retrieval.fanout_retriever import TurathFanoutRetriever
from ..retrieval.stateless_parent_fetcher import TurathStatelessParentFetcher
from ..config import turath_config

router = APIRouter(prefix="/api/v1/turath-rag", tags=["Turath Stateless RAG"])
logger = logging.getLogger(__name__)

# Singletons
cluster_reg = TurathClusterRegistry()
book_inspector = TurathBookInspector()
kaggle_runner = TurathKaggleRunner()

# In-memory progress tracking for Admin UI
_ingest_progress: Dict[int, Dict[str, Any]] = {}

parent_fetcher = TurathStatelessParentFetcher(max_ram_cache_pages=turath_config.ram_cache_max_pages)
fanout_retriever = TurathFanoutRetriever(
    cluster_managers=cluster_reg.get_all_managers(),
    parent_fetcher=parent_fetcher
)


class IngestRequest(BaseModel):
    book_id: int
    target_collection: Optional[str] = None
    target_cluster: Optional[str] = None


class AddClusterRequest(BaseModel):
    name: str
    url: str
    api_key: str


class CreateCollectionRequest(BaseModel):
    collection_name: str
    arabic_name: Optional[str] = None
    icon: Optional[str] = "📚"
    description: Optional[str] = None


class AssignCollectionRequest(BaseModel):
    collection_name: str
    cluster_id: str


class GenerateScriptRequest(BaseModel):
    book_ids: List[int]
    target_collection: Optional[str] = None
    target_cluster: Optional[str] = None


class QueryRequest(BaseModel):
    query: str
    domain: Optional[str] = None
    madhhab: Optional[str] = None
    target_cluster: Optional[str] = None
    target_collection: Optional[str] = None
    book_id: Optional[int] = None
    author: Optional[str] = None
    source_scope: Optional[str] = None
    top_k: int = 5


class IngestArticleItem(BaseModel):
    url: Optional[str] = None
    title: Optional[str] = None
    html: Optional[str] = None
    content: Optional[str] = None
    author: Optional[str] = None
    date: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    source: Optional[str] = None
    source_type: Optional[str] = None
    article_id: Optional[str] = None


class IngestArticlesRequest(BaseModel):
    articles: List[IngestArticleItem]
    target_collection: Optional[str] = None
    cluster_id: str = "cluster_1"


class PreviewChunksRequest(BaseModel):
    book_id: int
    max_chunks: int = 80


class LaunchKaggleJobRequest(BaseModel):
    book_id: Optional[int] = None
    book_ids: Optional[List[int]] = None
    target_collection: Optional[str] = None
    target_cluster: Optional[str] = None
    books_metadata: Optional[Dict[str, Any]] = None


class UpdateKaggleCredentialsRequest(BaseModel):
    username: str
    key: str


@router.get("/cluster-status")
async def get_cluster_status():
    """
    Returns diagnostics, collections list, and vector counts for all registered clusters.
    """
    clusters_info = cluster_reg.get_all_clusters_info()
    total_collections = sum(c.get("collections_count", 0) for c in clusters_info)
    total_points = sum(c.get("points_count", 0) for c in clusters_info)
    all_healthy = all(c.get("is_healthy", False) for c in clusters_info) if clusters_info else False

    return {
        "is_healthy": all_healthy,
        "clusters": clusters_info,
        "total_collections": total_collections,
        "total_points": total_points
    }


@router.post("/clusters/add")
async def add_cluster(req: AddClusterRequest):
    """
    Connects and adds a new Qdrant Cloud cluster / account.
    """
    try:
        new_c = cluster_reg.add_cluster(name=req.name, url=req.url, api_key=req.api_key)
        fanout_retriever.cluster_managers = cluster_reg.get_all_managers()
        return {"status": "success", "cluster": new_c}
    except Exception as e:
        # Never log the request body or API key. Qdrant's response/status and
        # traceback are useful to distinguish auth failures from transport errors.
        logger.exception(
            "Failed to add Qdrant cluster name=%r url=%r",
            req.name,
            req.url.split("@")[-1].split("?")[0],
        )
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/clusters/{cluster_id}")
async def remove_cluster(cluster_id: str):
    """
    Removes a cluster from the active registry.
    """
    success = cluster_reg.remove_cluster(cluster_id)
    if not success:
        raise HTTPException(status_code=404, detail="Cluster not found")
    fanout_retriever.cluster_managers = cluster_reg.get_all_managers()
    return {"status": "success", "removed": cluster_id}


@router.post("/clusters/{cluster_id}/collections/create")
async def create_collection(cluster_id: str, req: CreateCollectionRequest):
    """
    Creates a new collection on the specified cluster with int8 quantization.
    Also saves metadata (Arabic name, icon, description, cluster mapping).
    """
    try:
        coll_name = req.collection_name.strip()
        created = cluster_reg.create_collection(cluster_id, coll_name)
        if not created:
            raise RuntimeError(
                f"فشل إنشاء المجموعة '{coll_name}' على Qdrant. راجع سجل خدمة RAG لمعرفة سبب الرفض."
            )
        TurathCollectionRegistry.save_collection_meta(
            name=coll_name,
            arabic_name=req.arabic_name or coll_name,
            icon=req.icon or "📚",
            description=req.description or "",
            cluster_id=cluster_id
        )
        return {
            "status": "success",
            "cluster_id": cluster_id,
            "collection": coll_name,
            "arabic_name": req.arabic_name or coll_name
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/clusters/{cluster_id}/collections/{collection_name}")
async def delete_collection(cluster_id: str, collection_name: str):
    """
    Drops a collection and its vectors from the specified cluster.
    """
    try:
        cluster_reg.delete_collection(cluster_id, collection_name)
        return {"status": "success", "deleted": collection_name, "from_cluster": cluster_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/clusters/{cluster_id}/collections/{collection_name}/books")
def get_collection_books(cluster_id: str, collection_name: str):
    """
    Returns list of books ingested into this collection with timestamps.
    """
    books = cluster_reg.get_ingested_books(cluster_id, collection_name)
    return {"cluster_id": cluster_id, "collection": collection_name, "books": books}


@router.delete("/clusters/{cluster_id}/collections/{collection_name}/books/{book_id}")
def delete_book_from_collection(cluster_id: str, collection_name: str, book_id: int):
    """
    Deletes all vector points belonging to a specific book from Qdrant Cloud collection.
    """
    success = cluster_reg.delete_book_from_collection(cluster_id, collection_name, book_id)
    if not success:
        raise HTTPException(status_code=500, detail="فشل مسح الكتاب من الكلاستر")
    return {
        "status": "success",
        "deleted_book_id": book_id,
        "cluster_id": cluster_id,
        "collection": collection_name,
        "message": f"تم حذف كتاب #{book_id} من مجموعة {collection_name} بنجاح"
    }


@router.get("/all-ingested-books")
def get_all_ingested_books():
    """
    Returns global lookup map of all ingested books across all clusters and collections.
    """
    return cluster_reg.get_all_ingested_books_map()


@router.get("/collections")
async def list_collections():
    """Returns standard collections taxonomy."""
    return {
        "collections": TurathCollectionRegistry.list_all_collections(),
        "mappings": {
            str(k.value): v for k, v in TurathCollectionRegistry.COLLECTIONS.items()
        }
    }


@router.get("/collections-meta")
async def get_collections_meta():
    """Returns dynamic custom collection metadata including Arabic names and icons."""
    return TurathCollectionRegistry.get_all_collections_meta()


@router.get("/cluster-assignments")
async def get_cluster_assignments():
    """Returns the routing table mapping each collection to its assigned Qdrant cluster."""
    return {
        "assignments": TurathCollectionRegistry.get_all_assignments()
    }


@router.post("/assign-collection")
async def assign_collection_to_cluster(req: AssignCollectionRequest):
    """Dynamically routes a collection to a specific Qdrant cluster."""
    TurathCollectionRegistry.set_cluster_for_collection(req.collection_name, req.cluster_id)
    return {
        "status": "success",
        "collection": req.collection_name,
        "assigned_to": req.cluster_id,
        "all_assignments": TurathCollectionRegistry.get_all_assignments()
    }


@router.post("/generate-kaggle-script")
async def generate_kaggle_script(req: GenerateScriptRequest):
    """
    Generates tailored Python script ready to copy-paste into Kaggle/Colab with GPU.
    Automatically injects the exact URL, Key, target collection, and book IDs.
    """
    target_cluster = req.target_cluster or "cluster_1"
    if req.target_collection and not req.target_cluster:
        target_cluster = TurathCollectionRegistry.get_cluster_for_collection(req.target_collection)

    clusters_info = cluster_reg.get_all_clusters_info()
    c_data = next((c for c in clusters_info if c["id"] == target_cluster), None)

    qdrant_url = c_data.get("full_url", "") if c_data else ""
    qdrant_key = cluster_reg._clusters_data.get(target_cluster, {}).get("api_key", "")

    books_repr = ", ".join(str(b) for b in req.book_ids)
    coll_override = f'"{req.target_collection}"' if req.target_collection else "None"

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_turath_ingest.py"
    if script_path.exists():
        with open(script_path, "r", encoding="utf-8") as f:
            template = f.read()

        import re
        template = re.sub(r'QDRANT_URL\s*=\s*".*?"', f'QDRANT_URL = "{qdrant_url}"', template)
        template = re.sub(r'QDRANT_API_KEY\s*=\s*".*?"', f'QDRANT_API_KEY = "{qdrant_key}"', template)
        template = re.sub(r'BOOKS_TO_INGEST\s*=\s*\[[\s\S]*?\]', f'BOOKS_TO_INGEST = [{books_repr}]', template)
        template = re.sub(r'TARGET_COLLECTION\s*=\s*.*', f'TARGET_COLLECTION = {coll_override}', template)
        script = template
    else:
        script = f'# Error: script template not found at {script_path}'

    return {
        "target_cluster": target_cluster,
        "books_count": len(req.book_ids),
        "script": script
    }


@router.get("/ingest-status/{book_id}")
async def get_ingest_status(book_id: int):
    """Returns current real-time ingestion stage and progress percentage."""
    if book_id not in _ingest_progress:
        return {"status": "idle", "percentage": 0, "message": "لم تبدأ المعالجة بعد"}
    return _ingest_progress[book_id]


async def _run_ingest_background(book_id: int, target_collection: Optional[str], target_cluster: Optional[str] = None):
    cluster_id = target_cluster
    if not cluster_id and target_collection:
        cluster_id = TurathCollectionRegistry.get_cluster_for_collection(target_collection)
    if not cluster_id:
        cluster_id = "cluster_1"

    selected_qdrant = cluster_reg.get_manager(cluster_id) or cluster_reg.get_manager("cluster_1")
    if not selected_qdrant:
        _ingest_progress[book_id] = {
            "stage": "failed",
            "percentage": 0,
            "message": f"الكلاستر '{cluster_id}' غير متصل."
        }
        return

    try:
        from ...models.embedding_models.factory import get_embedding_model
        embedder = get_embedding_model()
    except Exception as e:
        _ingest_progress[book_id] = {
            "stage": "failed",
            "percentage": 0,
            "message": f"تعذر تحميل نموذج التضمين: {str(e)}"
        }
        return

    batcher = TurathChunkBatcher(qdrant_manager=selected_qdrant, embedding_model=embedder)

    def on_progress(stage: str, current: int, total: int, message: str):
        pct = int((current / max(total, 1)) * 100) if total > 0 else current
        _ingest_progress[book_id] = {
            "stage": stage,
            "percentage": pct,
            "message": message,
            "book_id": book_id,
            "cluster": cluster_id
        }

    try:
        res = await batcher.ingest_book(
            book_id=book_id,
            target_collection=target_collection,
            on_progress=on_progress
        )

        cluster_reg.record_ingested_book(
            cluster_id=cluster_id,
            collection_name=res.get("collection") or target_collection or "general",
            book_id=book_id,
            title=res.get("book_title", f"Book {book_id}"),
            author=res.get("author", ""),
            chunks_count=res.get("chunks_count", 0),
            pages_count=res.get("pages_count", 1)
        )

        _ingest_progress[book_id] = {
            "stage": "completed",
            "percentage": 100,
            "message": f"اكتمل الاستدخال بنجاح في {cluster_id}!",
            "result": res
        }
    except Exception as e:
        _ingest_progress[book_id] = {
            "stage": "failed",
            "percentage": 0,
            "message": f"حدث خطأ أثناء الاستدخال: {str(e)}"
        }


@router.post("/ingest")
async def trigger_ingestion(req: IngestRequest, bg_tasks: BackgroundTasks):
    _ingest_progress[req.book_id] = {
        "stage": "started",
        "percentage": 5,
        "message": f"بدء المعالجة الذكية لكتاب {req.book_id}..."
    }
    bg_tasks.add_task(_run_ingest_background, req.book_id, req.target_collection, req.target_cluster)
    return {"status": "enqueued", "book_id": req.book_id}


@router.post("/query")
async def test_turath_query(req: QueryRequest):
    dense_vec = [0.0] * turath_config.dense_vector_size
    sparse_vec = None

    try:
        from ...models.embedding_models.factory import get_embedding_model
        embedder = get_embedding_model()
        if hasattr(embedder, "aembed_query"):
            emb_res = await embedder.aembed_query(req.query)
        else:
            emb_res = await asyncio.to_thread(embedder.embed_query, req.query)
        dense_vec = emb_res.dense
        sparse_vec = getattr(emb_res, "sparse", None)
    except Exception:
        pass

    target_collection = req.target_collection
    if not target_collection and req.source_scope:
        scoped = TurathCollectionRegistry.get_collections_for_query(
            req.domain, req.madhhab, source_scope=req.source_scope
        )
        if scoped:
            target_collection = scoped[0]

    fanout_retriever.cluster_managers = cluster_reg.get_all_managers()
    results, children, logs = await fanout_retriever.retrieve(
        query=req.query,
        dense_query=dense_vec,
        sparse_query=sparse_vec,
        target_cluster=req.target_cluster,
        target_collection=target_collection,
        book_id=req.book_id,
        author=req.author,
        domain=req.domain,
        madhhab=req.madhhab,
        parent_top_k=req.top_k
    )

    return {
        "query": req.query,
        "target_collections": [target_collection] if target_collection else TurathCollectionRegistry.get_collections_for_query(req.domain, req.madhhab),
        "results_count": len(results),
        "children_count": len(children),
        "logs": logs,
        "children": children,
        "parents": [
            {
                "parent_id": p.parent_id,
                "book_id": p.book_id,
                "book_title": p.book_title,
                "author": p.author,
                "chapter_title": p.chapter_title,
                "hierarchy": p.hierarchy,
                "start_page": p.start_page,
                "end_page": p.end_page,
                "matched_page": p.matched_page,
                "content_preview": p.content[:400] + ("..." if len(p.content) > 400 else ""),
                "full_content": p.content,
                "score": round(p.best_child_score, 4),
                "source_url": p.source_url,
                "child_ids": p.triggered_by_chunk_ids
            }
            for p in results
        ]
    }


@router.post("/query-stream")
async def test_turath_query_stream(req: QueryRequest):
    """
    Streams multi-stage RAG retrieval progressive events in real time.
    Emits execution logs, child chunks, candidate parents, and enriched parents progressively.
    """
    dense_vec = [0.0] * turath_config.dense_vector_size
    sparse_vec = None

    try:
        from ...models.embedding_models.factory import get_embedding_model
        embedder = get_embedding_model()
        if hasattr(embedder, "aembed_query"):
            emb_res = await embedder.aembed_query(req.query)
        else:
            emb_res = await asyncio.to_thread(embedder.embed_query, req.query)
        dense_vec = emb_res.dense
        sparse_vec = getattr(emb_res, "sparse", None)
    except Exception:
        pass

    fanout_retriever.cluster_managers = cluster_reg.get_all_managers()

    target_collection = req.target_collection
    if not target_collection and req.source_scope:
        scoped = TurathCollectionRegistry.get_collections_for_query(
            req.domain, req.madhhab, source_scope=req.source_scope
        )
        if scoped:
            target_collection = scoped[0]

    async def event_generator():
        try:
            async for ev in fanout_retriever.retrieve_stream(
                query=req.query,
                dense_query=dense_vec,
                sparse_query=sparse_vec,
                target_cluster=req.target_cluster,
                target_collection=target_collection,
                book_id=req.book_id,
                author=req.author,
                domain=req.domain,
                madhhab=req.madhhab,
                parent_top_k=req.top_k
            ):
                payload_str = json.dumps(ev, ensure_ascii=False)
                yield f"data: {payload_str}\n\n"
        except Exception as e:
            err_dict = {"event": "error", "data": str(e)}
            yield f"data: {json.dumps(err_dict, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/inspect-book/{book_id}")
async def inspect_book_structure(book_id: int):
    """
    Step 1: Inspects TOC hierarchy, chapters list, and direct links to App.Turath.io reader.
    """
    try:
        data = await book_inspector.inspect_book_structure(book_id)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"فشل فحص بنية الكتاب: {str(e)}")


@router.post("/preview-chunks")
async def preview_chunks_with_originals(req: PreviewChunksRequest):
    """
    Step 2: Previews 300-word chunks sliced with TurathHeadingAnchorSlicer,
    providing side-by-side comparison with the full original chapter and app.turath.io links.
    """
    try:
        data = await book_inspector.preview_chunks_with_originals(
            book_id=req.book_id,
            max_chunks=req.max_chunks
        )
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"فشل استعراض القطع الفقهية: {str(e)}")


@router.post("/kaggle/launch")
def launch_kaggle_gpu_job(req: LaunchKaggleJobRequest):
    """
    Step 3: Dispatches headless automated ingestion job to Kaggle Cloud T4 GPU.
    Supports single book or multiple books simultaneously.
    """
    target_cluster = req.target_cluster or "cluster_1"
    if req.target_collection and not req.target_cluster:
        target_cluster = TurathCollectionRegistry.get_cluster_for_collection(req.target_collection)

    clusters_info = cluster_reg.get_all_clusters_info()
    c_data = next((c for c in clusters_info if c["id"] == target_cluster), None)

    qdrant_url = c_data.get("full_url", "") if c_data else ""
    qdrant_key = cluster_reg._clusters_data.get(target_cluster, {}).get("api_key", "")
    target_coll = req.target_collection or "zad_turath_general"

    mgr = cluster_reg.get_manager(target_cluster)
    if mgr:
        mgr.ensure_collection(target_coll)

    res = kaggle_runner.launch_job(
        book_id=req.book_id,
        book_ids=req.book_ids,
        target_collection=target_coll,
        qdrant_url=qdrant_url,
        qdrant_key=qdrant_key,
        books_metadata=req.books_metadata
    )
    return res


@router.get("/kaggle/credentials/status")
def get_kaggle_credentials_status():
    """Returns verification status of currently configured Kaggle credentials."""
    return kaggle_runner.verify_credentials()


@router.post("/kaggle/credentials/update")
def update_kaggle_credentials(req: UpdateKaggleCredentialsRequest):
    """Updates active Kaggle credentials and persists in runtime environment."""
    kaggle_runner.username = req.username.strip()
    kaggle_runner.token = req.key.strip()
    os.environ["KAGGLE_USERNAME"] = req.username.strip()
    os.environ["KAGGLE_KEY"] = req.key.strip()
    os.environ["KAGGLE_API_TOKEN"] = req.key.strip()
    result = kaggle_runner.verify_credentials()
    if result.get("valid"):
        kaggle_runner.persist_credentials(kaggle_runner.username, kaggle_runner.token)
    return result


@router.get("/kaggle/status/{kernel_slug:path}")
def get_kaggle_job_status(kernel_slug: str):
    """
    Polls live kernel state ('queued', 'running', 'completed', 'failed') and terminal logs from Kaggle Cloud.
    """
    return kaggle_runner.get_job_status(kernel_slug)


@router.get("/kaggle/logs/{kernel_slug:path}")
def get_kaggle_job_logs(kernel_slug: str):
    """
    Retrieves latest terminal logs emitted by the Kaggle GPU kernel.
    """
    return kaggle_runner.get_job_logs(kernel_slug)


@router.get("/active-jobs")
@router.get("/kaggle/active-jobs")
def get_active_ingestion_jobs():
    """
    Returns real-time list of all active Kaggle GPU ingestion jobs and book IDs currently being processed.
    """
    return kaggle_runner.get_active_jobs_summary()


@router.delete("/active-jobs/{book_id}")
def cancel_active_ingestion_job(book_id: int):
    """
    Cancels/resets an active job for a specific book.
    """
    return kaggle_runner.cancel_active_job(book_id=book_id)


# ---------------------------------------------------------------------------
# Phase 7: Salafi Da'wah articles (flag-gated via ENABLE_SALAFI_DAWAH)
# ---------------------------------------------------------------------------

@router.get("/salafi-dawah/status")
async def salafi_dawah_status():
    """Returns the Salafi Da'wah collection configuration and flag state."""
    from ...config.settings import settings

    return {
        "enabled": TurathCollectionRegistry.is_salafi_dawah_enabled(),
        "collection": TurathCollectionRegistry.get_salafi_dawah_collection(),
        "chunk_words": int(getattr(settings, "SALAFI_DAWAH_CHUNK_WORDS", 300)),
        "overlap_words": int(getattr(settings, "SALAFI_DAWAH_OVERLAP_WORDS", 50)),
    }


async def _hydrate_article_payloads(req: IngestArticlesRequest):
    """Fills missing HTML from article URLs; returns (payloads, errors)."""
    payloads: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    async def prepare_one(item: IngestArticleItem):
        data = item.model_dump()
        if not (data.get("html") or data.get("content")):
            url = (data.get("url") or "").strip()
            if not url:
                return None, {"error": "Article requires html/content or url."}
            if not url.lower().startswith(("http://", "https://")):
                return None, {"url": url, "error": "Only http/https article URLs are allowed."}
            try:
                import httpx

                async with httpx.AsyncClient(
                    timeout=15.0,
                    follow_redirects=True,
                    headers={"User-Agent": "ZadRAG-SalafiDawah/1.0", "Accept-Language": "ar,en;q=0.5"},
                ) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    data["html"] = resp.text
            except Exception as exc:  # noqa: BLE001 - report per-article error
                return None, {"url": url, "error": str(exc)}
        return data, None

    results = await asyncio.gather(*(prepare_one(item) for item in req.articles))
    for data, err in results:
        if err:
            errors.append(err)
        elif data:
            payloads.append(data)
    return payloads, errors


@router.post("/salafi-dawah/ingest-articles")
async def ingest_salafi_dawah_articles(req: IngestArticlesRequest):
    """Ingests Salafi Da'wah articles (HTML → clean text → 300/50 chunks).

    Disabled unless ``ENABLE_SALAFI_DAWAH=true``; articles are stored in the
    dedicated collection and only retrieved when ``source_scope='salafi_dawah'``.
    """
    if not TurathCollectionRegistry.is_salafi_dawah_enabled():
        raise HTTPException(
            status_code=403,
            detail="Salafi Da'wah ingestion is disabled (set ENABLE_SALAFI_DAWAH=true).",
        )
    if not req.articles:
        raise HTTPException(status_code=400, detail="No articles provided.")

    cluster_id = (req.cluster_id or "cluster_1").strip() or "cluster_1"
    selected_qdrant = cluster_reg.get_manager(cluster_id) or cluster_reg.get_manager("cluster_1")
    if not selected_qdrant:
        raise HTTPException(status_code=503, detail=f"Qdrant cluster '{cluster_id}' is not connected.")

    try:
        from ...models.embedding_models.factory import get_embedding_model
        from ..ingestion.article_batcher import SalafiDawahArticleBatcher

        embedder = get_embedding_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Could not load embedding model: {exc}")

    payloads, errors = await _hydrate_article_payloads(req)
    if not payloads:
        return {
            "success": False,
            "collection": TurathCollectionRegistry.get_salafi_dawah_collection(),
            "articles_count": 0,
            "chunks_count": 0,
            "errors": errors,
        }

    batcher = SalafiDawahArticleBatcher(qdrant_manager=selected_qdrant, embedding_model=embedder)
    try:
        result = await batcher.ingest_articles(
            articles=payloads,
            target_collection=req.target_collection,
            cluster_id=cluster_id,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))

    if errors:
        result["errors"] = errors
    return result


