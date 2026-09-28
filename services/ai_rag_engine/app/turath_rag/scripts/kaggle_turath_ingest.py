"""
================================================================================
Kaggle / Colab Automated 1-Click Ingestion Script for Turath Multi-Collection RAG
================================================================================
Usage on Kaggle / Colab with GPU (T4):
1. Paste this script into a new Kaggle Notebook.
2. Fill your QDRANT_URL and QDRANT_API_KEY below.
3. List the Book IDs you selected from your Admin Hub in BOOKS_TO_INGEST.
4. Run All!
================================================================================
"""

import os
import sys
import logging
import uuid
import asyncio
from typing import List, Dict, Any, Optional, Tuple, Set

# Force unbuffered real-time stdout flushing for Kaggle terminal logs
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

# Setup logging with explicit stdout stream handler
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger = logging.getLogger("TurathIngest")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False

# ==============================================================================
# 1. CONFIGURATION: Qdrant Cloud Cluster Details & Target Books
# ==============================================================================
QDRANT_URL = "https://691340f7-8013-43f3-86ba-f6c0029d2026.us-east-1-1.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6YTlkNTA4NzAtMTk3NC00MTRjLTk0OTAtNzE4YTg5N2M0ZWM3In0.OLCoaOp1wud38GZGdoNt335a_pmWhMtYtcEMQCTidpI"

# Target Books: List of Turath Book IDs (as chosen in Admin Dashboard)
BOOKS_TO_INGEST = [
    11315,  # مثال: الروض المربع بشرح زاد المستقنع
]
TARGET_COLLECTION = None  # None for auto-routing, or explicit collection name
CUSTOM_BOOK_METADATA = {}  # Injected metadata map: {book_id: {"category": "...", "title": "..."}}

# ==============================================================================
# 2. AUTO-INSTALL MISSING DEPENDENCIES (Runs automatically in Kaggle/Colab)
# ==============================================================================
try:
    import qdrant_client
    import FlagEmbedding
    import httpx
except ImportError:
    logger.info("Installing required dependencies (qdrant-client, FlagEmbedding, httpx)...")
    os.system("pip install -q qdrant-client FlagEmbedding sentence-transformers httpx")
    import qdrant_client
    import FlagEmbedding
    import httpx

from qdrant_client import QdrantClient
from qdrant_client.http import models
from FlagEmbedding import BGEM3FlagModel

# ==============================================================================
# 3. COLLECTION TAXONOMY & AUTO-ROUTING
# ==============================================================================
COLLECTIONS_MAP = {
    "fiqh_hanbali": "zad_turath_fiqh_hanbali",
    "fiqh_shafii": "zad_turath_fiqh_shafii",
    "fiqh_maliki": "zad_turath_fiqh_maliki",
    "fiqh_hanafi": "zad_turath_fiqh_hanafi",
    "fiqh_aam": "zad_turath_fiqh_aam",
    "aqeedah": "zad_turath_aqeedah",
    "tafseer": "zad_turath_tafseer",
    "hadith": "zad_turath_hadith",
    "seerah": "zad_turath_seerah",
    "tarikh": "zad_turath_tarikh",
    "lugha": "zad_turath_lugha",
    "general": "zad_turath_general"
}

def resolve_collection(category: str, title: str = "") -> str:
    text = f"{category} {title}".lower()
    if any(k in text for k in ["حنبلي", "الحنابلة", "أحمد بن حنبل"]):
        return COLLECTIONS_MAP["fiqh_hanbali"]
    elif any(k in text for k in ["شافعي", "الشافعية"]):
        return COLLECTIONS_MAP["fiqh_shafii"]
    elif any(k in text for k in ["مالكي", "المالكية"]):
        return COLLECTIONS_MAP["fiqh_maliki"]
    elif any(k in text for k in ["حنفي", "الحنفية"]):
        return COLLECTIONS_MAP["fiqh_hanafi"]
    elif any(k in text for k in ["أصول الفقه", "قواعد فقهية", "فقه عام"]):
        return COLLECTIONS_MAP["fiqh_aam"]
    elif any(k in text for k in ["عقيدة", "التوحيد", "أصول الدين"]):
        return COLLECTIONS_MAP["aqeedah"]
    elif any(k in text for k in ["تفسير", "قرآن"]):
        return COLLECTIONS_MAP["tafseer"]
    elif any(k in text for k in ["حديث", "صحيح", "سنن"]):
        return COLLECTIONS_MAP["hadith"]
    elif any(k in text for k in ["سيرة", "شمائل"]):
        return COLLECTIONS_MAP["seerah"]
    elif any(k in text for k in ["تاريخ", "تراجم", "أعلام"]):
        return COLLECTIONS_MAP["tarikh"]
    elif any(k in text for k in ["نحو", "صرف", "لغة", "معاجم"]):
        return COLLECTIONS_MAP["lugha"]
    return COLLECTIONS_MAP["general"]

# ==============================================================================
# 3.5 SMART HEADING-ANCHOR SLICER (Trims previous/next chapter spillover)
# ==============================================================================
import re

class ArabicTextNormalizer:
    TASHKEEL_REGEX = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
    TATWEEL_REGEX = re.compile(r"\u0640")
    PUNCT_REGEX = re.compile(r"[\.,،؛:\(\)\[\]\{\}«»\"\'\-–—\?؟!\*\/\\]")
    MULTI_SPACE_REGEX = re.compile(r"\s+")

    @classmethod
    def clean(cls, text: str) -> str:
        if not text:
            return ""
        t = cls.TASHKEEL_REGEX.sub("", text)
        t = cls.TATWEEL_REGEX.sub("", t)
        t = re.sub(r"[إأآٱ]", "ا", t)
        t = re.sub(r"ة", "ه", t)
        t = re.sub(r"ى", "ي", t)
        t = cls.PUNCT_REGEX.sub(" ", t)
        return cls.MULTI_SPACE_REGEX.sub(" ", t).strip().lower()

class TurathHeadingAnchorSlicer:
    GENERIC_WORDS = {
        "فصل", "باب", "كتاب", "مساله", "مبحث", "مطلب", "فرع", "تنبيه",
        "خاتمه", "مقدمه", "فائده", "في", "من", "عن", "علي", "الي", "مع"
    }

    def __init__(self, min_match_words: int = 2):
        self.min_match_words = min_match_words

    def find_anchor_index(self, page_text: str, heading_title: str) -> Optional[int]:
        if not page_text or not heading_title:
            return None
        clean_heading = ArabicTextNormalizer.clean(heading_title)
        if not clean_heading:
            return None
        direct_idx = page_text.find(heading_title.strip())
        if direct_idx != -1:
            return direct_idx

        lines = page_text.split("\n")
        curr_offset = 0
        heading_words = [w for w in clean_heading.split() if len(w) > 1]
        distinctive_words = [w for w in heading_words if w not in self.GENERIC_WORDS]

        for line in lines:
            clean_line = ArabicTextNormalizer.clean(line)
            if not clean_line:
                curr_offset += len(line) + 1
                continue
            if clean_heading in clean_line:
                return curr_offset
            if distinctive_words:
                match_distinctive = sum(1 for w in distinctive_words if w in clean_line)
                if match_distinctive == len(distinctive_words):
                    return curr_offset
            elif len(heading_words) >= self.min_match_words:
                match_count = sum(1 for w in heading_words if w in clean_line)
                if match_count == len(heading_words):
                    return curr_offset
            curr_offset += len(line) + 1
        return None

    def slice_section(
        self,
        raw_pages: List[str],
        start_page: int,
        end_page: int,
        current_title: str,
        next_title: Optional[str] = None
    ) -> str:
        if not raw_pages:
            return current_title
        num_pages = len(raw_pages)
        start_idx = max(0, start_page - 1)
        end_idx = min(num_pages, end_page)
        if start_idx >= num_pages:
            return current_title

        if start_page == end_page:
            page_text = raw_pages[start_idx]
            anchor_start = self.find_anchor_index(page_text, current_title)
            anchor_end = self.find_anchor_index(page_text, next_title) if next_title else None
            s_pos = anchor_start if anchor_start is not None else 0
            e_pos = anchor_end if (anchor_end is not None and anchor_end > s_pos) else len(page_text)
            sliced = page_text[s_pos:e_pos].strip()
            return sliced if sliced else page_text

        collected_parts = []
        first_page_text = raw_pages[start_idx]
        anchor_start = self.find_anchor_index(first_page_text, current_title)
        collected_parts.append(first_page_text[anchor_start:].strip() if anchor_start is not None else first_page_text.strip())

        for p_idx in range(start_idx + 1, end_idx - 1):
            if p_idx < num_pages:
                collected_parts.append(raw_pages[p_idx].strip())

        if end_idx - 1 > start_idx and end_idx - 1 < num_pages:
            last_page_text = raw_pages[end_idx - 1]
            anchor_end = self.find_anchor_index(last_page_text, next_title) if next_title else None
            if anchor_end is not None:
                trimmed = last_page_text[:anchor_end].strip()
                if trimmed:
                    collected_parts.append(trimmed)
            else:
                collected_parts.append(last_page_text.strip())

        final_text = "\n".join(p for p in collected_parts if p).strip()
        return final_text if final_text else current_title

# Global standalone slicer
slicer = TurathHeadingAnchorSlicer()

def clean_turath_text(text: str) -> str:
    """Removes Turath HTML tags and normalizes spaces while preserving paragraphs."""
    import re
    if not text:
        return ""
    t = re.sub(r'</?(?:p|div|br|h[1-6])[^>]*>', '\n', text, flags=re.IGNORECASE)
    t = re.sub(r'<[^>]+>', '', t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n\n', t)
    return t.strip()

def chunk_preserving_paragraphs(text: str, max_words: int = 400, overlap_words: int = 50, fallback_title: str = "") -> list:
    """Chunks text while preserving line breaks and paragraph structure."""
    if not text:
        return [fallback_title] if fallback_title else []
    words_count = len(text.split())
    if words_count <= max_words + 50:
        return [text]

    lines = text.split("\n")
    chunks = []
    curr_lines = []
    curr_words = 0

    for line in lines:
        line_w_count = len(line.split())
        if curr_words + line_w_count > max_words and curr_lines:
            chunk_str = "\n".join(curr_lines).strip()
            if chunk_str:
                chunks.append(chunk_str)

            overlap_lines = []
            overlap_cnt = 0
            for prev_l in reversed(curr_lines):
                w_c = len(prev_l.split())
                if overlap_cnt + w_c <= overlap_words:
                    overlap_lines.insert(0, prev_l)
                    overlap_cnt += w_c
                else:
                    break
            curr_lines = overlap_lines
            curr_words = overlap_cnt

        curr_lines.append(line)
        curr_words += line_w_count

    if curr_lines:
        chunk_str = "\n".join(curr_lines).strip()
        if chunk_str:
            chunks.append(chunk_str)

    return chunks if chunks else [text]

# ==============================================================================
# 4. QDRANT MANAGER: Ensures Scalar Quantization (4x Memory Saving) & Rollback
# ==============================================================================
class StandaloneQdrantIngestor:
    def __init__(self, url: str, api_key: str):
        self.client = QdrantClient(url=url, api_key=api_key, timeout=30.0)

    def ensure_collection(self, collection_name: str):
        if self.client.collection_exists(collection_name):
            logger.info(f"Collection '{collection_name}' already exists.")
            return

        logger.info(f"Provisioning optimized collection: {collection_name} (Scalar Quantization enabled)")
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE, on_disk=True)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
            },
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    quantile=0.99,
                    always_ram=False
                )
            ),
            on_disk_payload=True
        )

        # Indexing for instant filtering
        for field in ["book_id", "parent_id", "chunk_id", "metadata.domain", "metadata.madhhab", "metadata.author"]:
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD if "id" in field or "meta" in field else models.PayloadSchemaType.INTEGER
                )
            except Exception:
                pass

    def rollback_book(self, collection_name: str, book_id: int):
        logger.warning(f"⚠️ Rolling back book {book_id} from {collection_name} to preserve atomicity...")
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="book_id", match=models.MatchValue(value=book_id))]
                    )
                ),
                wait=True
            )
            logger.info(f"✅ Rollback successful. Book {book_id} removed.")
        except Exception as e:
            logger.error(f"Failed rollback: {e}")

# ==============================================================================
# 5. ATOMIC INGESTION WORKER
# ==============================================================================
async def process_book(book_id: int, qdrant: StandaloneQdrantIngestor, model: BGEM3FlagModel):
    logger.info(f"============================================================")
    logger.info(f"🚀 [Start] Processing Book ID: {book_id}")
    logger.info(f"============================================================")

    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Fetch metadata & titletree
        meta_url = f"https://api.turath.io/book?id={book_id}&include=indexes&ver=3"
        resp = await client.get(meta_url)
        if resp.status_code != 200:
            logger.error(f"Failed to fetch metadata for book {book_id} (Status: {resp.status_code})")
            return

        meta_json = resp.json()
        meta = meta_json.get("meta", {})
        title = meta.get("name", f"Book_{book_id}")
        category = meta.get("cat_name", "")

        # Check for user-customized category override
        custom_info = CUSTOM_BOOK_METADATA.get(book_id) or CUSTOM_BOOK_METADATA.get(str(book_id)) or {}
        custom_cat = custom_info.get("category")
        if custom_cat and str(custom_cat).strip():
            category = str(custom_cat).strip()
            logger.info(f"🏷️ Applied verified category for book #{book_id}: '{category}' (API: '{meta.get('cat_name', '')}')")
        elif not category:
            category = custom_info.get("shamela_category") or meta.get("cat_name") or ""
        headings = meta_json.get("indexes", {}).get("headings", [])

        if not headings:
            logger.warning(f"No headings tree found for book {book_id}. Skipping.")
            return

        # 2. Resolve Collection
        collection_name = TARGET_COLLECTION if TARGET_COLLECTION else resolve_collection(category, title)
        qdrant.ensure_collection(collection_name)

        # 3. Download Full Book from CDN in 1 request
        cdn_url = f"https://files.turath.io/books-v3/{book_id}.json"
        raw_pages = []
        try:
            cdn_resp = await client.get(cdn_url)
            if cdn_resp.status_code == 200:
                raw_pages = [p.get("text", "") for p in cdn_resp.json().get("pages", [])]
                logger.info(f"✅ Downloaded {len(raw_pages)} pages from CDN.")
        except Exception as e:
            logger.warning(f"CDN download notice: {e}")

        # 4. Build Nodes & Chunks
        chunks_to_embed = []
        points_payloads = []

        current_hierarchy = []
        for i, h in enumerate(headings):
            level = h.get("level", 1)
            h_title = h.get("title", "").strip()

            if level <= len(current_hierarchy):
                current_hierarchy = current_hierarchy[:level - 1]
            while len(current_hierarchy) < level - 1:
                current_hierarchy.append("")
            current_hierarchy.append(h_title)

            start_page = h.get("page", 1)
            end_page = headings[i + 1].get("page", start_page) if i + 1 < len(headings) else start_page + 10

            # Precise Heading Slicing: trim start_page before heading and end_page after next heading
            next_h_title = headings[i + 1].get("title", "") if i + 1 < len(headings) else None
            node_text = slicer.slice_section(
                raw_pages=raw_pages,
                start_page=start_page,
                end_page=end_page,
                current_title=h_title,
                next_title=next_h_title
            )

            # Clean raw HTML artifacts and preserve paragraph formatting
            clean_node_text = clean_turath_text(node_text)

            # Context injection prefix
            trail = " > ".join([x for x in current_hierarchy if x])
            context_prefix = f"الكتاب: {title} | التصنيف: {category} | المسار: {trail}"

            # Child chunking: 400 words per chunk preserving paragraph layout
            child_slices = chunk_preserving_paragraphs(
                text=clean_node_text,
                max_words=400,
                overlap_words=50,
                fallback_title=h_title
            )

            parent_id = f"turath_p_{book_id}_{start_page}_{i}"

            for child_idx, child_text in enumerate(child_slices, 1):
                chunk_id = f"turath_c_{book_id}_{start_page}_{i}_{child_idx}"
                enriched_text = f"السياق: [{context_prefix}]\n\nالنص: {child_text}"

                chunks_to_embed.append(enriched_text)
                points_payloads.append({
                    "chunk_id": chunk_id,
                    "parent_id": parent_id,
                    "book_id": book_id,
                    "child_index": child_idx,
                    "total_children": len(child_slices),
                    "start_page": start_page,
                    "end_page": end_page,
                    "chapter_title": h_title,
                    "hierarchy": [x for x in current_hierarchy if x],
                    "content": child_text,
                    "metadata": {
                        "book_title": title,
                        "category": category
                    }
                })

        logger.info(f"💠 Extracted {len(chunks_to_embed)} child chunks (400 words, 50 overlap). Starting BGE-M3 GPU Vectorization...")

        # 5. Generate BGE-M3 Embeddings (Dense + Sparse) on GPU
        all_points = []
        batch_sz = 32

        try:
            for b_idx in range(0, len(chunks_to_embed), batch_sz):
                batch_texts = chunks_to_embed[b_idx: b_idx + batch_sz]
                batch_payloads = points_payloads[b_idx: b_idx + batch_sz]

                out = model.encode(
                    batch_texts,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False,
                    batch_size=len(batch_texts)
                )

                dense_vecs = out["dense_vecs"].tolist()
                sparse_weights = out["lexical_weights"]

                for dense, sparse, payload in zip(dense_vecs, sparse_weights, batch_payloads):
                    p_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, payload["chunk_id"]))
                    all_points.append(
                        models.PointStruct(
                            id=p_uuid,
                            payload=payload,
                            vector={
                                "dense": dense,
                                "sparse": models.SparseVector(
                                    indices=[int(k) for k in sparse.keys()],
                                    values=list(sparse.values())
                                )
                            }
                        )
                    )

            # 6. Upload to Qdrant Cloud
            logger.info(f"📤 Uploading {len(all_points)} vectors to Qdrant '{collection_name}'...")
            upload_batch = 64
            for u in range(0, len(all_points), upload_batch):
                batch_pts = all_points[u: u + upload_batch]
                qdrant.client.upsert(collection_name=collection_name, points=batch_pts, wait=True)

            logger.info(f"✅ [SUCCESS] Book {book_id} ('{title}') successfully ingested into '{collection_name}'! 🎉\n")

        except Exception as e:
            logger.error(f"❌ Ingestion failed for book {book_id}: {e}")
            # ATOMIC ROLLBACK
            qdrant.rollback_book(collection_name, book_id)

# ==============================================================================
# 6. MAIN RUNNER
# ==============================================================================
def main():
    if "YOUR_NEW" in QDRANT_URL:
        print("❌ Error: Please set your QDRANT_URL and QDRANT_API_KEY at the top of the script!")
        return

    logger.info("⚡ Loading BGE-M3 model on GPU...")
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    qdrant = StandaloneQdrantIngestor(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    loop = asyncio.get_event_loop()
    for book_id in BOOKS_TO_INGEST:
        loop.run_until_complete(process_book(book_id, qdrant, model))

    logger.info("🏁 All selected books have been processed.")

if __name__ == "__main__":
    main()
