"""article_batcher.py
--------------------
Phase 7 ingestion adapter for Salafi Da'wah articles.

Flow:
    1. HTML → clean text: strips navigation/script/style boilerplate with
       BeautifulSoup while preserving paragraph boundaries.
    2. Chunking: reuses the Turath 300-word / 50-word overlap paragraph
       preserving chunker so articles share the same retrieval granularity.
    3. Unified metadata: every chunk carries ``source_type`` (``article``),
       ``source``, ``url``, ``author``, ``date`` and ``tags``.
    4. Batched upsert into the dedicated Salafi Da'wah collection with
       deterministic point ids and best-effort rollback on failure.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
from qdrant_client.http import models

from services.ai_rag_engine.app.config.settings import settings

from ..config import turath_config
from ..storage.collection_registry import TurathCollectionRegistry
from ..storage.qdrant_client_manager import TurathQdrantManager
from .chunk_metadata import build_snippet
from .turath_inspector import TurathBookInspector

logger = logging.getLogger(__name__)

_REMOVED_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "button",
)
_BLOCK_TAGS = (
    "p",
    "div",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "blockquote",
    "tr",
    "section",
    "article",
)
_DEFAULT_SOURCE = "salafi_dawah"
_ARTICLE_DOMAIN = "الدعوة السلفية"
_ARTICLE_CATEGORY = "دعوة"


def _normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v\u00a0]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def clean_article_html(html: str) -> Tuple[str, str]:
    """Extracts ``(title, clean_text)`` from an article HTML fragment/page."""
    if not html or not str(html).strip():
        return "", ""

    soup = BeautifulSoup(str(html), "html.parser")
    for tag in soup(_REMOVED_TAGS):
        tag.decompose()

    title = ""
    heading = soup.find("h1")
    if heading is not None:
        title = _normalize_whitespace(heading.get_text(" ", strip=True))
    if not title:
        meta = soup.find("meta", attrs={"property": "og:title"}) or soup.find(
            "meta", attrs={"name": "title"}
        )
        if meta is not None:
            title = _normalize_whitespace(meta.get("content", ""))
    if not title and soup.title is not None:
        title = _normalize_whitespace(soup.title.get_text(" ", strip=True))

    root = soup.find("article") or soup.find("main") or soup.body or soup
    for tag in root.find_all(_BLOCK_TAGS):
        tag.append("\n")
    for br in root.find_all("br"):
        br.replace_with("\n")

    text = _normalize_whitespace(root.get_text())
    return title, text


def chunk_article_text(
    text: str,
    max_words: Optional[int] = None,
    overlap_words: Optional[int] = None,
) -> List[str]:
    """Splits clean article text into 300-word chunks with 50-word overlap."""
    if not text or not text.strip():
        return []
    max_w = max(1, int(max_words or getattr(settings, "SALAFI_DAWAH_CHUNK_WORDS", 300) or 300))
    overlap_w = int(
        overlap_words
        if overlap_words is not None
        else (getattr(settings, "SALAFI_DAWAH_OVERLAP_WORDS", 50) or 0)
    )
    overlap_w = max(0, min(overlap_w, max_w - 1))
    return TurathBookInspector._chunk_preserving_paragraphs(
        text,
        max_words=max_w,
        overlap_words=overlap_w,
    )


def _stable_article_id(seed: str) -> str:
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def normalize_article(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes an article payload to the unified Salafi Da'wah shape."""
    if not isinstance(raw, dict):
        raise ValueError("Article must be a dictionary.")

    raw_html = raw.get("html") or raw.get("content") or raw.get("text") or ""
    extracted_title, clean_text = clean_article_html(str(raw_html))
    if not clean_text:
        raise ValueError("Article has no extractable text content.")

    url = str(raw.get("url") or raw.get("source_url") or "").strip()
    title = str(raw.get("title") or extracted_title or url or "مقال دعوي").strip()
    author = str(raw.get("author") or raw.get("scholar") or "").strip()
    date = str(raw.get("date") or raw.get("published_at") or "").strip()
    source = str(raw.get("source") or _DEFAULT_SOURCE).strip() or _DEFAULT_SOURCE
    source_type = str(raw.get("source_type") or "article").strip() or "article"

    raw_tags = raw.get("tags") or []
    if isinstance(raw_tags, str):
        raw_tags = [part.strip() for part in raw_tags.split(",")]
    tags = [str(tag).strip() for tag in raw_tags if str(tag).strip()]

    raw_id = raw.get("article_id") or raw.get("id")
    article_id = (
        _stable_article_id(str(raw_id))
        if raw_id
        else _stable_article_id(url or f"{source}:{title}")
    )

    return {
        "article_id": article_id,
        "title": title,
        "author": author,
        "date": date,
        "source": source,
        "source_type": source_type,
        "url": url,
        "tags": tags,
        "text": clean_text,
    }


class SalafiDawahArticleBatcher:
    """Atomic-ish batcher for Salafi Da'wah articles into a dedicated collection."""

    def __init__(
        self,
        qdrant_manager: TurathQdrantManager,
        embedding_model: Optional[Any] = None,
    ):
        self.qdrant = qdrant_manager
        self.embedder = embedding_model

    @staticmethod
    def resolve_collection(target_collection: Optional[str] = None, cluster_id: str = "cluster_1") -> str:
        if target_collection:
            return target_collection
        if TurathCollectionRegistry.is_salafi_dawah_enabled():
            return TurathCollectionRegistry.register_salafi_dawah_collection(cluster_id=cluster_id)
        return TurathCollectionRegistry.get_salafi_dawah_collection()

    def _embed(self, text: str) -> Tuple[List[float], Optional[Dict[str, float]]]:
        dense: List[float] = [0.0] * turath_config.dense_vector_size
        sparse: Optional[Dict[str, float]] = None
        if not self.embedder:
            return dense, sparse

        if hasattr(self.embedder, "embed_documents"):
            emb_res = self.embedder.embed_documents([text])[0]
            dense = list(getattr(emb_res, "dense", emb_res))
            sparse = getattr(emb_res, "sparse", None)
        elif hasattr(self.embedder, "embed_query"):
            emb_res = self.embedder.embed_query(text)
            dense = list(getattr(emb_res, "dense", emb_res))
            sparse = getattr(emb_res, "sparse", None)

        if sparse is not None and not isinstance(sparse, dict):
            # Already a SparseVector-like object.
            sparse = {
                str(idx): float(val)
                for idx, val in zip(sparse.indices, sparse.values)
            }
        return dense, sparse

    def build_points(
        self,
        article: Dict[str, Any],
        collection_name: Optional[str] = None,
    ) -> List[models.PointStruct]:
        normalized = normalize_article(article)
        return self._build_points_from_normalized(normalized, collection_name)

    def _build_points_from_normalized(
        self,
        normalized: Dict[str, Any],
        collection_name: Optional[str] = None,
    ) -> List[models.PointStruct]:
        collection = collection_name or TurathCollectionRegistry.get_salafi_dawah_collection()
        chunks = chunk_article_text(normalized["text"])
        if not chunks:
            raise ValueError("Article produced no chunks.")

        article_id = normalized["article_id"]
        parent_id = f"salafi_article_p_{article_id}"
        total_children = len(chunks)
        points: List[models.PointStruct] = []

        for idx, chunk_text in enumerate(chunks, start=1):
            chunk_id = f"salafi_article_c_{article_id}_{idx}"
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{collection}:{chunk_id}"))
            snippet = build_snippet(chunk_text)

            metadata: Dict[str, Any] = {
                "source_type": normalized["source_type"],
                "source": normalized["source"],
                "url": normalized["url"],
                "source_url": normalized["url"],
                "author": normalized["author"],
                "date": normalized["date"],
                "tags": normalized["tags"],
                "title": normalized["title"],
                "book_title": normalized["title"],
                "article_id": article_id,
                "domain": _ARTICLE_DOMAIN,
                "category": _ARTICLE_CATEGORY,
                "sub_category": _DEFAULT_SOURCE,
                "madhhab": "",
                "chapter_title": normalized["title"],
                "chapter_url": normalized["url"],
                "collection": collection,
            }

            payload: Dict[str, Any] = {
                "chunk_id": chunk_id,
                "parent_id": parent_id,
                "article_id": article_id,
                "child_index": idx,
                "total_children": total_children,
                "start_page": None,
                "end_page": None,
                "snippet": snippet,
                "chapter_title": normalized["title"],
                "hierarchy": [normalized["source"], normalized["title"]],
                "content": chunk_text,
                "clean_content": chunk_text,
                "source_type": normalized["source_type"],
                "source": normalized["source"],
                "url": normalized["url"],
                "date": normalized["date"],
                "tags": normalized["tags"],
                "metadata": metadata,
            }

            dense, sparse = self._embed(chunk_text)
            vector_dict: Dict[str, Any] = {"dense": dense}
            if sparse:
                vector_dict["sparse"] = models.SparseVector(
                    indices=[int(k) for k in sparse.keys()],
                    values=[float(v) for v in sparse.values()],
                )

            points.append(
                models.PointStruct(id=point_uuid, payload=payload, vector=vector_dict)
            )

        return points

    def _rollback_points(self, collection_name: str, points: List[models.PointStruct]) -> None:
        ids = [p.id for p in points]
        if not ids:
            return
        try:
            client = getattr(self.qdrant, "client", None)
            if client is not None:
                client.delete(
                    collection_name=collection_name,
                    points_selector=models.PointIdsList(points=ids),
                )
        except Exception as exc:  # noqa: BLE001 - rollback is best effort
            logger.warning("[SalafiDawahIngest] Rollback failed for %s: %s", collection_name, exc)

    async def ingest_articles(
        self,
        articles: List[Dict[str, Any]],
        target_collection: Optional[str] = None,
        cluster_id: str = "cluster_1",
        on_progress: Optional[Callable[[str, int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Ingests a batch of articles into the Salafi Da'wah collection."""
        collection_name = self.resolve_collection(target_collection, cluster_id)
        if not articles:
            return {
                "success": True,
                "collection": collection_name,
                "articles_count": 0,
                "chunks_count": 0,
                "article_ids": [],
                "titles": [],
            }

        if on_progress:
            on_progress("cleaning", 0, len(articles), "جاري تنظيف نصوص المقالات واستخراج العناوين...")

        all_points: List[models.PointStruct] = []
        article_ids: List[str] = []
        titles: List[str] = []
        for raw in articles:
            normalized = normalize_article(raw)
            article_ids.append(normalized["article_id"])
            titles.append(normalized["title"])
            all_points.extend(self._build_points_from_normalized(normalized, collection_name))

        if not all_points:
            return {
                "success": True,
                "collection": collection_name,
                "articles_count": len(articles),
                "chunks_count": 0,
                "article_ids": article_ids,
                "titles": titles,
            }

        if not self.qdrant.ensure_collection(collection_name):
            raise RuntimeError(f"Could not ensure collection '{collection_name}'.")

        if on_progress:
            on_progress("uploading", 0, len(all_points), "جاري رفع متجهات المقالات...")

        batch_sz = max(1, int(getattr(turath_config, "batch_size", 64) or 64))
        uploaded: List[models.PointStruct] = []
        try:
            for start in range(0, len(all_points), batch_sz):
                batch = all_points[start:start + batch_sz]
                self.qdrant.upsert_batch(collection_name, batch)
                uploaded.extend(batch)
                if on_progress:
                    pct = int((len(uploaded) / max(len(all_points), 1)) * 100)
                    on_progress("uploading", len(uploaded), len(all_points), f"تم رفع {len(uploaded)}/{len(all_points)} قطعة...")
            if on_progress:
                on_progress("completed", len(all_points), len(all_points), "اكتمل استدخال المقالات بنجاح ✅")
            return {
                "success": True,
                "collection": collection_name,
                "articles_count": len(articles),
                "chunks_count": len(all_points),
                "article_ids": article_ids,
                "titles": titles,
            }
        except Exception as exc:
            logger.error("[SalafiDawahIngest] Upload failed: %s", exc, exc_info=True)
            self._rollback_points(collection_name, uploaded)
            if on_progress:
                on_progress("failed", len(uploaded), len(all_points), "فشل الاستدخال وتم التراجع.")
            raise RuntimeError(f"Salafi Da'wah ingestion failed: {exc}") from exc
