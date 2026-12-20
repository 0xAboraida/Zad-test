"""
chunk_batcher.py
----------------
Atomic Book Ingestion Manager: Orchestrates CDN download, TOC parsing,
Hierarchy injection, embedding generation, batched Qdrant upserts,
and guaranteed rollback on failure.
"""

import uuid
import logging
from typing import List, Dict, Any, Optional, Callable
from qdrant_client.http import models

from .cdn_fetcher import TurathCDNFetcher
from .toc_parser import TurathTOCParser
from .hierarchy_injector import TurathHierarchyInjector
from .heading_slicer import TurathHeadingAnchorSlicer
from .chunk_metadata import resolve_child_page_range, build_child_metadata
from .turath_inspector import TurathBookInspector
from ..storage.qdrant_client_manager import TurathQdrantManager
from ..storage.collection_registry import TurathCollectionRegistry
from ..config import turath_config

logger = logging.getLogger(__name__)


class TurathChunkBatcher:
    """
    Atomic Ingestion Processor that ingests a book as a single cohesive unit.
    """

    def __init__(
        self,
        qdrant_manager: TurathQdrantManager,
        embedding_model: Optional[Any] = None
    ):
        self.qdrant = qdrant_manager
        self.embedder = embedding_model
        self.fetcher = TurathCDNFetcher()
        self.slicer = TurathHeadingAnchorSlicer()

    async def ingest_book(
        self,
        book_id: int,
        target_collection: Optional[str] = None,
        on_progress: Optional[Callable[[str, int, int, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Executes the atomic end-to-end ingestion of a Turath book.
        Guarantees that either all chunks are successfully stored in Qdrant,
        or a clean rollback is performed so no partial book remains.
        """
        if on_progress:
            on_progress("downloading", 0, 100, f"جاري تنزيل الكتاب رقم {book_id} من CDN تراث...")

        # 1. Download book bundle
        book_meta, titletree, raw_pages = await self.fetcher.fetch_book_bundle(book_id)
        if not book_meta.madhhab and "حنب" in (book_meta.sub_category or ""):
            book_meta.madhhab = "الفقه الحنبلي"

        # 2. Determine Collection
        collection_name = target_collection or TurathCollectionRegistry.resolve_collection_for_book(
            category=book_meta.category,
            madhhab=book_meta.madhhab,
            title=book_meta.title
        )

        # Ensure collection exists
        self.qdrant.ensure_collection(collection_name)

        if on_progress:
            on_progress("parsing", 20, 100, f"تحليل شجرة العناوين والأبواب الفقهية ({book_meta.title})...")

        # 3. Parse logical TOC boundaries
        boundaries = TurathTOCParser.parse_boundaries(titletree)
        if not boundaries:
            raise ValueError(f"Book {book_id} has no valid table of contents / headings.")

        # 4. Generate Chunks
        if on_progress:
            on_progress("chunking", 40, 100, f"إنشاء القطع الفقهية وحقن المسار والسياق...")

        points_to_upload: List[models.PointStruct] = []
        uploaded_batches = 0

        try:
            total_nodes = len(boundaries)
            for idx, node in enumerate(boundaries):
                parent_id = f"turath_p_{book_id}_{node.start_page}_{idx}"
                
                # Precise Heading Slicing: trim start_page before heading and end_page after next heading
                next_title = boundaries[idx + 1].title if idx + 1 < len(boundaries) else None
                node_text = self.slicer.slice_section(
                    raw_pages=raw_pages,
                    start_page=node.start_page,
                    end_page=node.end_page,
                    current_title=node.title,
                    next_title=next_title
                )

                # Clean raw HTML artifacts and preserve paragraph layout
                clean_node_text = TurathBookInspector._clean_turath_text(node_text)

                # Child chunking: 300 words per chunk with paragraph layout preserved
                CHILD_WORD_SIZE = 300
                OVERLAP_SIZE = 50

                child_slices = TurathBookInspector._chunk_preserving_paragraphs(
                    text=clean_node_text,
                    max_words=CHILD_WORD_SIZE,
                    overlap_words=OVERLAP_SIZE,
                    fallback_title=node.title
                )

                for child_idx, child_text in enumerate(child_slices, 1):
                    # Inject Context for embedding
                    enriched_content = TurathHierarchyInjector.inject(
                        raw_text=child_text,
                        book_meta=book_meta,
                        node=node
                    )

                    chunk_id = f"turath_c_{book_id}_{node.start_page}_{idx}_{child_idx}"
                    point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
                    previous_chunk_id = (
                        f"turath_c_{book_id}_{node.start_page}_{idx}_{child_idx - 1}"
                        if child_idx > 1
                        else None
                    )
                    next_chunk_id = (
                        f"turath_c_{book_id}_{node.start_page}_{idx}_{child_idx + 1}"
                        if child_idx < len(child_slices)
                        else None
                    )

                    child_start_page, child_end_page = resolve_child_page_range(
                        child_text,
                        fallback_start=node.start_page,
                        fallback_end=node.end_page,
                    )
                    descriptive_metadata = {
                        "book_title": book_meta.title,
                        "author": book_meta.author,
                        "author_death": book_meta.author_death,
                        "category": book_meta.category,
                        "sub_category": getattr(book_meta, "sub_category", "") or book_meta.category,
                    }

                    payload = {
                        # Stable identifiers and retrieval/page fields.
                        "chunk_id": chunk_id,
                        "previous_chunk_id": previous_chunk_id,
                        "next_chunk_id": next_chunk_id,
                        "parent_id": parent_id,
                        "book_id": book_id,
                        "child_index": child_idx,
                        "total_children": len(child_slices),
                        # Legacy chapter-level range (kept for backward compatibility).
                        "start_page": node.start_page,
                        "end_page": node.end_page,
                        # Exact page range of this child chunk.
                        "child_start_page": child_start_page,
                        "child_end_page": child_end_page,
                        # Content and hierarchy.
                        "chapter_title": node.title,
                        "hierarchy": node.hierarchy,
                        "content": child_text,
                        # Descriptive metadata is nested and contains no retrieval aliases.
                        "metadata": build_child_metadata(
                            book_meta=book_meta,
                            book_id=book_id,
                            child_start_page=child_start_page,
                            existing=descriptive_metadata,
                        ),
                    }

                    # Embedding (Dense + Sparse if embedder is injected)
                    dense_vec = [0.0] * turath_config.dense_vector_size
                    sparse_vec = None

                    if self.embedder:
                        emb_res = self.embedder.embed_documents([enriched_content])[0]
                        dense_vec = emb_res.dense
                        sparse_vec = emb_res.sparse

                    vector_dict = {"dense": dense_vec}
                    if sparse_vec:
                        vector_dict["sparse"] = models.SparseVector(
                            indices=[int(k) for k in sparse_vec.keys()],
                            values=list(sparse_vec.values())
                        )

                    point = models.PointStruct(
                        id=point_uuid,
                        payload=payload,
                        vector=vector_dict
                    )
                    points_to_upload.append(point)

            # 5. Batched Upload to Qdrant
            if on_progress:
                on_progress("uploading", 70, 100, f"رفع المتجهات السحابية إلى مجموعة {collection_name}...")

            batch_sz = turath_config.batch_size
            for i in range(0, len(points_to_upload), batch_sz):
                batch = points_to_upload[i: i + batch_sz]
                self.qdrant.upsert_batch(collection_name, batch)
                uploaded_batches += 1
                if on_progress:
                    pct = 70 + int((i / len(points_to_upload)) * 25)
                    on_progress("uploading", pct, 100, f"تم رفع {i + len(batch)}/{len(points_to_upload)} قطعة...")

            if on_progress:
                on_progress("completed", 100, 100, f"اكتمل استدخال كتاب ({book_meta.title}) بنجاح! ✅")

            return {
                "success": True,
                "book_id": book_id,
                "title": book_meta.title,
                "book_title": book_meta.title,
                "author": book_meta.author,
                "collection": collection_name,
                "chunks_count": len(points_to_upload),
                "pages_count": len(raw_pages)
            }

        except Exception as e:
            logger.error(f"[TurathChunkBatcher] Ingestion failed for book {book_id}: {e}", exc_info=True)
            # ATOMIC ROLLBACK: Purge all uploaded chunks for this book
            if uploaded_batches > 0:
                self.qdrant.rollback_book(collection_name, book_id)
            if on_progress:
                on_progress("failed", 0, 100, f"فشل الاستدخال: تم تنظيف الكلاستر والتراجع لضمان عدم التجزئة.")
            raise RuntimeError(f"Ingestion failed for book {book_id} and rollback executed: {e}")
