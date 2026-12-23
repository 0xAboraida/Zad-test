"""
================================================================================
Kaggle / Colab Automated 1-Click Ingestion Script for Turath Multi-Collection RAG
================================================================================
Usage on Kaggle / Colab with GPU (T4):
1. Paste this script into a new Kaggle Notebook.
2. Set QDRANT_API_KEY as a Kaggle/Colab secret (do not paste it into this file).
3. List the Book IDs you selected from your Admin Hub in BOOKS_TO_INGEST.
4. Run All!
================================================================================
"""

import os
import sys
import html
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
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

# Target Books: List of Turath Book IDs (as chosen in Admin Dashboard)
BOOKS_TO_INGEST = [
    11315,  # مثال: الروض المربع بشرح زاد المستقنع
]
TARGET_COLLECTION = None  # None for auto-routing, or explicit collection name
CUSTOM_BOOK_METADATA = {}  # Injected metadata map: {book_id: {"category": "...", "title": "..."}}
TURATH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://app.turath.io/",
}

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
    # Only collections that actually exist in the production Qdrant cluster.
    # Disciplines without a dedicated collection route to the default fiqh corpus.
    "fiqh_hanbali": "c1_zad_fiqh",
    "fiqh_shafii": "c1_zad_fiqh",
    "fiqh_maliki": "c1_zad_fiqh",
    "fiqh_hanafi": "c1_zad_fiqh",
    "fiqh_aam": "c1_zad_fiqh",
    "aqeedah": "c1_zad_fiqh",
    "tafseer": "c1_zad_fiqh",
    "hadith": "zad_hadith_collection",
    "seerah": "c1_zad_fiqh",
    "tarikh": "zad_tarikh_collection",
    "lugha": "zad_nahwSarf_collection",
    "general": "c1_zad_fiqh"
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

def resolve_main_category(sub_category: str = "", title: str = "") -> str:
    text = f"{sub_category} {title}".strip().lower()
    if any(k in text for k in ["فقه", "حنبلي", "حنابلي", "شافعي", "مالكي", "حنفي", "فرائض", "قضاء", "أصول الفقه", "اصول الفقه", "قواعد فقهية", "فتاوى", "مسائل"]):
        return "الفقه"
    elif any(k in text for k in ["سنة", "حديث", "تخريج", "علل", "أطراف", "مصطلح الحديث"]):
        return "الحديث"
    elif any(k in text for k in ["عقيدة", "توحيد", "فرق", "ردود", "ملل", "نحل", "أصول الدين"]):
        return "العقيدة"
    elif any(k in text for k in ["تفسير"]):
        return "التفسير"
    elif any(k in text for k in ["قرآن", "تجويد", "قراءات", "علوم القرآن"]):
        return "علوم القرآن"
    elif any(k in text for k in ["سيرة", "شمائل", "مغازي"]):
        return "السيرة"
    elif any(k in text for k in ["تاريخ", "تراجم", "طبقات", "أنساب", "بلدان", "رحلات"]):
        return "التاريخ"
    elif any(k in text for k in ["نحو", "صرف", "معاجم", "لغة", "بلاغة", "أدب", "شعر", "عروض"]):
        return "علوم اللغة"
    elif any(k in text for k in ["رقائق", "زهد", "أذكار", "آداب", "أدعية"]):
        return "الرقائق والآداب"
    return sub_category.strip() or "الفقه"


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
        t = re.sub(r'<[^>]+>', ' ', text)
        t = cls.TASHKEEL_REGEX.sub("", t)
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

        lines = page_text.split("\n")
        heading_words = [w for w in clean_heading.split() if len(w) > 1]
        distinctive_words = [w for w in heading_words if w not in self.GENERIC_WORDS]

        # PASS 1: Prioritize Standalone Heading Lines
        best_exact_offset = None
        c_off = 0
        for line in lines:
            clean_l = ArabicTextNormalizer.clean(line)
            if clean_l == clean_heading or clean_l == clean_heading + ":":
                return c_off
            if clean_l.startswith(clean_heading) and len(clean_l.split()) <= len(heading_words) + 3:
                if best_exact_offset is None:
                    best_exact_offset = c_off
            c_off += len(line) + 1

        if best_exact_offset is not None:
            return best_exact_offset

        # PASS 2: Line containing full heading phrase
        c_off = 0
        for line in lines:
            clean_l = ArabicTextNormalizer.clean(line)
            if clean_heading in clean_l:
                return c_off
            c_off += len(line) + 1

        # PASS 3: Distinctive words matching
        c_off = 0
        for line in lines:
            clean_l = ArabicTextNormalizer.clean(line)
            if not clean_l:
                c_off += len(line) + 1
                continue
            if distinctive_words:
                match_distinctive = sum(1 for w in distinctive_words if w in clean_l)
                if match_distinctive == len(distinctive_words):
                    return c_off
            elif len(heading_words) >= self.min_match_words:
                match_count = sum(1 for w in heading_words if w in clean_l)
                if match_count == len(heading_words):
                    return c_off
            c_off += len(line) + 1

        return None

    @classmethod
    def format_page_slice(cls, text: str, page_num: int) -> str:
        if not text or not text.strip():
            return ""
        t = html.unescape(text)
        t = re.sub(r'(?:<hr[^>]*>|\n\s*[_–—\-]{3,}\s*\n)', r'\n\n【الهامش / الحاشية】:\n', t)
        t = re.sub(r'</?[a-zA-Z0-9]+[^>]*>', '', t)
        t = re.sub(r'[ \t]+', ' ', t)
        if not t:
            return ""
        return f"[ص: {page_num}]\n{t}"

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
            s_pos = anchor_start if anchor_start is not None else 0

            if next_title:
                anchor_end = self.find_anchor_index(page_text, next_title)
                if anchor_end is not None:
                    if anchor_end <= s_pos:
                        # Co-located headings (e.g. مقدمة and مقدمة الطبعة الثانية at offset 0) -> Empty container node
                        return ""
                    else:
                        sliced = page_text[s_pos:anchor_end].strip()
                        return self.format_page_slice(sliced, start_page)

            next_span_match = re.search(r'<span[^>]*data-type=["\']title["\'][^>]*>', page_text[s_pos + 15:])
            if next_span_match:
                e_pos = s_pos + 15 + next_span_match.start()
                sliced = page_text[s_pos:e_pos].strip()
                return self.format_page_slice(sliced, start_page)

            sliced = page_text[s_pos:].strip()
            return self.format_page_slice(sliced, start_page)

        collected_parts = []
        first_page_text = raw_pages[start_idx]
        anchor_start = self.find_anchor_index(first_page_text, current_title)
        s_pos = anchor_start if anchor_start is not None else 0
        p1_slice = self.format_page_slice(first_page_text[s_pos:].strip(), start_page)
        if p1_slice:
            collected_parts.append(p1_slice)

        for p_idx in range(start_idx + 1, end_idx - 1):
            if p_idx < num_pages:
                mid_slice = self.format_page_slice(raw_pages[p_idx].strip(), p_idx + 1)
                if mid_slice:
                    collected_parts.append(mid_slice)

        if end_idx - 1 > start_idx and end_idx - 1 < num_pages:
            last_page_text = raw_pages[end_idx - 1]
            anchor_end = self.find_anchor_index(last_page_text, next_title) if next_title else None
            if anchor_end is None:
                next_span_match = re.search(r'<span[^>]*data-type=["\']title["\'][^>]*>', last_page_text)
                if next_span_match:
                    anchor_end = next_span_match.start()

            if anchor_end is not None:
                trimmed = last_page_text[:anchor_end].strip()
            else:
                trimmed = last_page_text.strip()

            end_slice = self.format_page_slice(trimmed, end_page)
            if end_slice:
                collected_parts.append(end_slice)

        final_text = "\n\n".join(collected_parts).strip()
        return final_text

# Global standalone slicer
slicer = TurathHeadingAnchorSlicer()

def clean_turath_text(text: str) -> str:
    """Removes Turath HTML tags and normalizes spaces while preserving paragraphs and footnotes."""
    import re
    if not text:
        return ""
    t = html.unescape(text)
    # Transform footnote separators (underscores, dashes, hr tags)
    t = re.sub(r'(?:<hr[^>]*>|\n\s*[_–—\-]{3,}\s*\n)', r'\n\n【الهامش / الحاشية】:\n', t)
    t = re.sub(r'</?(?:p|div|br|h[1-6])[^>]*>', '\n', t, flags=re.IGNORECASE)
    t = re.sub(r'<[^>]+>', '', t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n\n', t)
    return t.strip()

def extract_page_numbers(text: str) -> list:
    import re
    if not text:
        return []
    regex = re.compile(r"\[ص:\s*([0-9٠-٩۰-۹]+)\s*\]")
    tr = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    pages = []
    for raw in regex.findall(text):
        try:
            page = int(raw.translate(tr))
        except Exception:
            continue
        if page > 0 and page not in pages:
            pages.append(page)
    return pages


def resolve_child_page_range(child_text: str, fallback_start: int, fallback_end: int):
    pages = extract_page_numbers(child_text)
    if not pages:
        return int(fallback_start or 1), int(fallback_end or fallback_start or 1)
    start, end = min(pages), max(pages)
    if fallback_end:
        end = min(end, int(fallback_end))
    return start, max(start, end)


def chunk_preserving_paragraphs(text: str, max_words: int = 300, overlap_words: int = 50, fallback_title: str = "") -> list:
    """
    Slices text into Child Chunks following the exact RAG ParentChildChunker methodology:
    - Target: 300 words per chunk with exactly 50 words sliding overlap.
    - Margin Exception: If total words <= max_words * 1.2, keeps as one chunk without fragmentation.
    - Paragraph Preservation: Slices character spans directly from the original text,
      preserving all newlines, indents, and paragraph structures.
    """
    if not text or not text.strip():
        return []

    matches = list(re.finditer(r'\S+', text))
    total_words = len(matches)
    if total_words == 0:
        return []

    margin = int(max_words * 1.2)  # Allow a small final chunk tail to be absorbed.

    # Keep near-target short sections as one chunk (up to 360 words at the 300-word target).
    if total_words <= margin:
        return [text.strip()]

    marker_re = re.compile(r'\[ص:\s*([0-9٠-٩۰-۹]+)\s*\]')
    markers = list(marker_re.finditer(text))

    def _page_before(pos: int):
        active = None
        for marker in markers:
            if marker.start() >= pos:
                break
            active = marker.group(1)
        return active

    chunks = []
    start_w = 0

    while start_w < total_words:
        remaining_words = total_words - start_w

        # If remaining tail is within the margin, absorb it into the final chunk
        if remaining_words <= margin:
            end_w = total_words
        else:
            end_w = start_w + max_words

        char_start = matches[start_w].start()
        char_end = matches[end_w - 1].end()
        chunk_str = text[char_start:char_end].strip()
        if chunk_str:
            if not any(marker.start() == char_start for marker in markers):
                active_page = _page_before(char_start)
                if active_page:
                    chunk_str = f"[ص: {active_page}]\n{chunk_str}"
            chunks.append(chunk_str)

        if end_w >= total_words:
            break

        start_w = end_w - overlap_words

    return chunks if chunks else [text.strip()]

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
        for field in ["book_id", "parent_id", "chunk_id", "metadata.category", "metadata.sub_category", "metadata.author", "metadata.book_title", "metadata.domain"]:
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
        resp = await client.get(meta_url, headers=TURATH_HEADERS)
        if resp.status_code != 200:
            logger.error(f"Failed to fetch metadata for book {book_id} (Status: {resp.status_code})")
            return

        meta_json = resp.json()
        meta = meta_json.get("meta", {})
        title = meta.get("name", f"Book_{book_id}")
        raw_cat = meta.get("cat_name", "")

        # Check for user-customized category / sub_category overrides
        custom_info = CUSTOM_BOOK_METADATA.get(book_id) or CUSTOM_BOOK_METADATA.get(str(book_id)) or {}
        sub_category = custom_info.get("sub_category") or custom_info.get("shamela_category") or raw_cat or ""
        category = custom_info.get("category") or resolve_main_category(sub_category, title)

        logger.info(f"🏷️ Book #{book_id}: Category='{category}' | Sub-Category='{sub_category}' (API: '{raw_cat}')")

        info_text = meta.get("info", "")
        author = custom_info.get("author") or "غير معروف"
        if author == "غير معروف":
            m_author = re.search(r"(?m)^\s*المؤلف:\s*(.+?)\s*$", info_text)
            if m_author:
                author = m_author.group(1).strip()

        death = custom_info.get("author_death")
        if not death:
            m_death = re.search(
                r"\(\s*[0-9٠-٩۰-۹]{2,4}\s*[-–—]\s*([0-9٠-٩۰-۹]{2,4})\s*هـ",
                info_text,
            )
            if not m_death:
                m_death = re.search(
                    r"\(\s*[0-9٠-٩۰-۹]{2,4}\s*[-–—]\s*[0-9٠-٩۰-۹]{2,4}\s*م\s*=\s*([0-9٠-٩۰-۹]{2,4})\s*هـ",
                    info_text,
                )
            if m_death:
                d_str = m_death.group(1).strip()
                t_map = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
                death = d_str.translate(t_map) + "هـ"
            if not death:
                m_death = re.search(r"\(\s*ت\s*([0-9٠-٩۰-۹]+)[^\)]*\)", info_text)
                if m_death:
                    t_map = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
                    death = m_death.group(1).translate(t_map) + "هـ"
        if not death and meta.get("author_id"):
            try:
                author_resp = await client.get(
                    f"https://api.turath.io/author?id={meta['author_id']}&ver=3",
                    headers=TURATH_HEADERS,
                )
                if author_resp.status_code == 200:
                    biography = str(author_resp.json().get("biography") or "")
                    m_death = re.search(
                        r"\(\s*[0-9٠-٩۰-۹]{2,4}\s*[-–—]\s*([0-9٠-٩۰-۹]{2,4})\s*هـ",
                        biography,
                    )
                    if m_death:
                        t_map = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
                        death = m_death.group(1).translate(t_map) + "هـ"
            except Exception as exc:
                logger.warning(f"Could not fetch author biography for book {book_id}: {exc}")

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
            cdn_resp = await client.get(cdn_url, headers=TURATH_HEADERS)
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
            total_pages = len(raw_pages)
            end_page = headings[i + 1].get("page", start_page) if i + 1 < len(headings) else max(start_page, total_pages)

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

            # Check if this node is an empty structural container (e.g. title-only or < 3 body words)
            clean_s = ArabicTextNormalizer.clean(clean_node_text)
            clean_t = ArabicTextNormalizer.clean(h_title)
            s_words = clean_s.split()
            t_words = set(clean_t.split())
            body_words = [w for w in s_words if w not in t_words]

            if len(body_words) < 3:
                # Structural container node (folder header) with no independent text (e.g. 'مقدمة' or 'تمهيد' banner)
                # It does NOT generate chunks, but its title is already part of current_hierarchy for its children!
                continue

            # Context injection prefix
            trail = " > ".join([x for x in current_hierarchy if x])
            context_prefix = f"الكتاب: {title} | التصنيف: {category} | المسار: {trail} | الصفحات: ص {start_page} إلى ص {end_page}"

            # Child chunking: 300 words per chunk preserving paragraph layout
            child_slices = chunk_preserving_paragraphs(
                text=clean_node_text,
                max_words=300,
                overlap_words=50,
                fallback_title=h_title
            )

            parent_id = f"turath_p_{book_id}_{start_page}_{i}"

            for child_idx, child_text in enumerate(child_slices, 1):
                chunk_id = f"turath_c_{book_id}_{start_page}_{i}_{child_idx}"
                previous_chunk_id = (
                    f"turath_c_{book_id}_{start_page}_{i}_{child_idx - 1}"
                    if child_idx > 1
                    else None
                )
                next_chunk_id = (
                    f"turath_c_{book_id}_{start_page}_{i}_{child_idx + 1}"
                    if child_idx < len(child_slices)
                    else None
                )
                child_start_page, child_end_page = resolve_child_page_range(
                    child_text, start_page, end_page
                )
                enriched_text = f"السياق: [{context_prefix}]\n\nالنص: {child_text}"

                chunks_to_embed.append(enriched_text)
                points_payloads.append({
                    "chunk_id": chunk_id,
                    "previous_chunk_id": previous_chunk_id,
                    "next_chunk_id": next_chunk_id,
                    "parent_id": parent_id,
                    "book_id": book_id,
                    "child_index": child_idx,
                    "total_children": len(child_slices),
                    "start_page": start_page,
                    "end_page": end_page,
                    "child_start_page": child_start_page,
                    "child_end_page": child_end_page,
                    "chapter_title": h_title,
                    "next_chapter_title": next_h_title or "",
                    "hierarchy": [x for x in current_hierarchy if x],
                    "content": child_text,
                    "metadata": {
                        "book_title": title,
                        "author": author,
                        **({"author_death": death} if death else {}),
                        "category": category,
                        "sub_category": sub_category,
                        "source_url": f"/library?book={book_id}&page={child_start_page}",
                    }
                })

        logger.info(f"💠 Extracted {len(chunks_to_embed)} child chunks (300 words, 50 overlap). Starting BGE-M3 GPU Vectorization...")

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
    if not QDRANT_API_KEY:
        raise RuntimeError(
            "QDRANT_API_KEY is missing. Add it as a Kaggle/Colab secret; do not hard-code it."
        )
    qdrant = StandaloneQdrantIngestor(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    loop = asyncio.get_event_loop()
    for book_id in BOOKS_TO_INGEST:
        loop.run_until_complete(process_book(book_id, qdrant, model))

    logger.info("🏁 All selected books have been processed.")

if __name__ == "__main__":
    main()
