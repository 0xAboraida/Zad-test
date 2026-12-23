"""
cdn_fetcher.py
--------------
High-speed asynchronous fetcher for Turath books and metadata.
Prefers Turath CDN (files.turath.io) for 1-request full book downloads,
with fallback to public REST API and automated connection retry.
"""

import re
import httpx
import asyncio
import logging
from typing import Dict, Any, Optional, Tuple, List

from ..config import turath_config
from ..models import TurathBookMeta

logger = logging.getLogger(__name__)

_TURATH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://app.turath.io/",
}

# Canonical main-domain labels stored in metadata.category for the new
# child-window collections. The raw Turath category belongs in
# metadata.sub_category (e.g. category="الفقه", sub_category="الفقه الحنبلي").
_MAIN_CATEGORY_RULES = (
    (("فقه", "حنبلي", "حنابلي", "شافعي", "مالكي", "حنفي", "فرائض", "قضاء",
      "أصول الفقه", "اصول الفقه", "قواعد فقهية", "فتاوى", "مسائل"), "الفقه"),
    (("سنة", "حديث", "تخريج", "علل", "أطراف", "مصطلح الحديث"), "الحديث"),
    (("عقيدة", "توحيد", "فرق", "ردود", "ملل", "نحل", "أصول الدين"), "العقيدة"),
    (("تفسير",), "التفسير"),
    (("قرآن", "تجويد", "قراءات", "علوم القرآن"), "علوم القرآن"),
    (("سيرة", "شمائل", "مغازي"), "السيرة"),
    (("تاريخ", "تراجم", "طبقات", "أنساب", "بلدان", "رحلات"), "التاريخ"),
    (("نحو", "صرف", "معاجم", "لغة", "بلاغة", "أدب", "شعر", "عروض"), "علوم اللغة"),
    (("رقائق", "زهد", "أذكار", "آداب", "أدعية"), "الرقائق والآداب"),
)


def resolve_main_category(sub_category: str = "", title: str = "") -> str:
    """Maps the raw Turath sub-category to the canonical main domain label."""
    text = f"{sub_category or ''} {title or ''}".strip().lower()
    if not text:
        return "الفقه"
    for keywords, main_label in _MAIN_CATEGORY_RULES:
        if any(keyword in text for keyword in keywords):
            return main_label
    return sub_category.strip() or "الفقه"


class TurathCDNFetcher:
    """
    Asynchronous client for downloading full book bundles and metadata from Turath.
    Equipped with 3-attempt exponential retry against network blips.
    """

    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout
        self.cdn_url = turath_config.cdn_base_url
        self.api_url = turath_config.api_base_url
        self.ver = turath_config.api_version

    async def fetch_book_meta_and_toc(self, book_id: int) -> Tuple[TurathBookMeta, List[Dict[str, Any]]]:
        """
        Fast lightweight fetcher: Only retrieves metadata and TOC headings.
        Does NOT download pages content, making Step 1 instant and resilient.
        Includes 3-attempt exponential retry against transient socket/DNS errors.
        """
        meta_url = f"{self.api_url}/book?id={book_id}&include=indexes&{self.ver}"
        limits = httpx.Limits(max_keepalive_connections=10, max_connections=20)
        last_err = None

        for attempt in range(1, 4):
            try:
                async with httpx.AsyncClient(timeout=self.timeout, limits=limits) as client:
                    resp = await client.get(meta_url, headers=_TURATH_HEADERS)
                    if resp.status_code != 200:
                        raise RuntimeError(f"Failed to fetch metadata for book {book_id} (Status {resp.status_code})")

                    meta_data = resp.json()
                    meta_obj = meta_data.get("meta", {})
                    indexes = meta_data.get("indexes", {})
                    titletree = indexes.get("headings", [])
                    info_text = meta_obj.get("info", "")

                    # Extract author
                    author = "غير معروف"
                    m_author = re.search(r"(?m)^\s*المؤلف:\s*(.+?)\s*$", info_text)
                    if m_author:
                        author = m_author.group(1).strip()

                    # Extract death year
                    death = None
                    m_death = re.search(
                        r"\(\s*[0-9٠-٩۰-۹]{2,4}\s*[-–—]\s*([0-9٠-٩۰-۹]{2,4})\s*هـ",
                        info_text,
                    )
                    if not m_death:
                        m_death = re.search(
                            r"\(\s*[0-9٠-٩۰-۹]{2,4}\s*[-–—]\s*[0-9٠-٩۰-۹]{2,4}\s*م\s*=\s*([0-9٠-٩۰-۹]{2,4})\s*هـ",
                            info_text,
                        )
                    if not m_death:
                        m_death = re.search(r"\(\s*ت\s*([0-9٠-٩۰-۹]+)[^\)]*\)", info_text)
                    if not m_death and meta_obj.get("author_id"):
                        try:
                            author_resp = await client.get(
                                f"{self.api_url}/author?id={meta_obj['author_id']}&{self.ver}",
                                headers=_TURATH_HEADERS,
                            )
                            if author_resp.status_code == 200:
                                biography = str(author_resp.json().get("biography") or "")
                                m_death = re.search(
                                    r"\(\s*[0-9٠-٩۰-۹]{2,4}\s*[-–—]\s*([0-9٠-٩۰-۹]{2,4})\s*هـ",
                                    biography,
                                )
                        except Exception as exc:
                            logger.debug("Could not fetch author biography for book %s: %s", book_id, exc)
                    if m_death:
                        d_str = m_death.group(1).strip()
                        t_map = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
                        death = d_str.translate(t_map) + "هـ"

                    raw_cat_name = str(meta_obj.get("cat_name", "") or "")
                    book_meta = TurathBookMeta(
                        book_id=book_id,
                        title=meta_obj.get("name", f"Book_{book_id}"),
                        author=author,
                        author_death=death,
                        category=resolve_main_category(raw_cat_name, meta_obj.get("name", "")),
                        sub_category=raw_cat_name,
                        madhhab="الفقه الحنبلي" if "حنب" in raw_cat_name else None,
                        total_pages=meta_obj.get("pages_count", 0)
                    )
                    return book_meta, titletree

            except Exception as e:
                last_err = e
                logger.warning(f"[TurathCDNFetcher] Attempt {attempt}/3 failed for book {book_id} meta: {e}")
                if attempt < 3:
                    await asyncio.sleep(1.0 * attempt)

        raise RuntimeError(f"تعذر الاتصال بخوادم تراث لجلب فهرس الكتاب: {str(last_err)}")

    async def fetch_book_bundle(self, book_id: int) -> Tuple[TurathBookMeta, List[Dict[str, Any]], List[str]]:
        """
        Fetches the complete book bundle:
        Returns:
            - TurathBookMeta: Book author, title, death year, etc.
            - titletree (List[dict]): Table of contents / headings.
            - raw_pages (List[str]): List of raw page texts indexed by page number.
        """
        # 1. Fetch metadata & titletree with retry
        book_meta, titletree = await self.fetch_book_meta_and_toc(book_id)

        # 2. Try bulk download from CDN
        cdn_url = f"{self.cdn_url}/books-v3/{book_id}.json"
        raw_pages: List[str] = []
        limits = httpx.Limits(max_keepalive_connections=10, max_connections=20)

        try:
            async with httpx.AsyncClient(timeout=self.timeout, limits=limits) as client:
                cdn_resp = await client.get(cdn_url, headers=_TURATH_HEADERS)
                if cdn_resp.status_code == 200:
                    cdn_json = cdn_resp.json()
                    pages_list = cdn_json.get("pages", [])
                    raw_pages = [p.get("text", "") for p in pages_list]
                    logger.info(f"[TurathCDNFetcher] ✅ Downloaded all {len(raw_pages)} pages from CDN for book {book_id}.")
                else:
                    logger.warning(f"[TurathCDNFetcher] CDN returned {cdn_resp.status_code}. Falling back to on-demand API.")
        except Exception as e:
            logger.warning(f"[TurathCDNFetcher] CDN fetch error: {e}. Falling back to on-demand API.")

        return book_meta, titletree, raw_pages
