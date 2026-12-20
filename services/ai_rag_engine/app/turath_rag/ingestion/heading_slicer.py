"""
heading_slicer.py
-----------------
Smart Heading Anchor Slicer for Turath Islamic heritage texts.
Extracts the exact text slice of a chapter/section within or across pages,
trimming leading leftover text from previous chapters on the start page,
and trailing text from subsequent chapters on the end page.
Includes robust Arabic text normalization (tashkeel, tatweel, alef/hamza, punctuation).
Guarantees a zero-loss fallback if anchors are ambiguous or missing.
"""

import re
import html
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


class ArabicTextNormalizer:
    """
    Utility class for standardizing Arabic text for robust fuzzy and exact matching.
    """

    # Arabic Diacritics (Tashkeel) regex
    TASHKEEL_REGEX = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
    # Tatweel (Kashida)
    TATWEEL_REGEX = re.compile(r"\u0640")
    # Punctuation and brackets: brackets, colon, dash, quotes, etc.
    PUNCT_REGEX = re.compile(r"[\.,،؛:\(\)\[\]\{\}«»\"\'\-–—\?؟!\*\/\\]")
    # Extra whitespace
    MULTI_SPACE_REGEX = re.compile(r"\s+")

    @classmethod
    def clean(cls, text: str) -> str:
        """Removes tashkeel, tatweel, punctuation, and normalizes alef/hamza."""
        if not text:
            return ""
        # 0. Remove HTML tags if present (e.g. <span data-type="title">)
        t = re.sub(r'<[^>]+>', ' ', text)

        # 1. Remove Tashkeel & Tatweel
        t = cls.TASHKEEL_REGEX.sub("", t)
        t = cls.TATWEEL_REGEX.sub("", t)

        # 2. Normalize Alef variants
        t = re.sub(r"[إأآٱ]", "ا", t)
        # Normalize Teh Marbuta to Heh
        t = re.sub(r"ة", "ه", t)
        # Normalize Alif Maqsura to Yeh
        t = re.sub(r"ى", "ي", t)

        # 3. Strip punctuation
        t = cls.PUNCT_REGEX.sub(" ", t)

        # 4. Collapse spaces
        return cls.MULTI_SPACE_REGEX.sub(" ", t).strip().lower()


class TurathHeadingAnchorSlicer:
    """
    Object-oriented slicer that locates heading anchor boundaries within raw book pages
    and isolates the true section text.
    """

    PAGE_MARKER_REGEX = re.compile(r"\[ص:\s*([0-9٠-٩۰-۹]+)\s*\]")
    _ARABIC_DIGITS_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

    def __init__(self, min_match_words: int = 2):
        self.min_match_words = min_match_words

    GENERIC_WORDS = {
        "فصل", "باب", "كتاب", "مساله", "مبحث", "مطلب", "فرع", "تنبيه",
        "خاتمه", "مقدمه", "فائده", "في", "من", "عن", "علي", "الي", "مع"
    }

    def find_anchor_index(self, page_text: str, heading_title: str) -> Optional[int]:
        """
        Locates the character start offset of a true heading anchor inside page_text.
        Prioritizes standalone heading lines over casual inline mentions in prose.
        """
        if not page_text or not heading_title:
            return None

        clean_heading = ArabicTextNormalizer.clean(heading_title)
        if not clean_heading:
            return None

        lines = page_text.split("\n")
        heading_words = [w for w in clean_heading.split() if len(w) > 1]
        distinctive_words = [w for w in heading_words if w not in self.GENERIC_WORDS]

        # PASS 1: Prioritize Standalone Heading Lines or lines dedicated to the heading
        # This prevents picking up inline citations (e.g. 'فانظر لباب الفدية حيث قال:')
        best_exact_offset = None
        c_off = 0
        for line in lines:
            clean_l = ArabicTextNormalizer.clean(line)
            if clean_l == clean_heading or clean_l == clean_heading + ":":
                return c_off
            # Starts with heading and line has short title-like length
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

        # PASS 3: Distinctive words matching on title-like line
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
    def extract_page_numbers(cls, text: str) -> List[int]:
        """Extracts page numbers from ``[ص: N]`` markers embedded by the slicer.

        Used to map a child chunk back to its real page(s) instead of the
        enclosing chapter's start page.
        """
        if not text:
            return []

        pages: List[int] = []
        for raw in cls.PAGE_MARKER_REGEX.findall(text):
            normalized = raw.translate(cls._ARABIC_DIGITS_TRANSLATION)
            try:
                page = int(normalized)
            except (TypeError, ValueError):
                continue
            if page > 0 and page not in pages:
                pages.append(page)
        return pages

    @classmethod
    def clean_turath_html(cls, text: str) -> str:
        """
        Cleans raw Turath HTML markup:
        - Unescapes HTML entities (&quot; -> ", &amp; -> &, etc.)
        - Transforms footnote separators into: 【الهامش / الحاشية】:
        - Strips HTML tags cleanly without inserting artificial brackets into words
        - Normalizes line spacing cleanly.
        """
        if not text:
            return ""
        # 1. Unescape HTML entities (&quot;, &amp;, &lt;, &gt;, etc.)
        t = html.unescape(text)
        # 2. Transform footnote separators (underscores, dashes, hr tags)
        t = re.sub(r'(?:<hr[^>]*>|\n\s*[_–—\-]{3,}\s*\n)', r'\n\n【الهامش / الحاشية】:\n', t)
        # 3. Strip all HTML tags cleanly
        t = re.sub(r'</?[a-zA-Z0-9]+[^>]*>', '', t)
        # 4. Clean extra spaces
        t = re.sub(r'[ \t]+', ' ', t)
        t = re.sub(r'\n{3,}', '\n\n', t)
        return t.strip()

    @classmethod
    def format_page_slice(cls, text: str, page_num: int) -> str:
        """
        Formats a sliced page snippet:
        1. Converts heading title spans cleanly into brackets: 【...】
        2. Converts footnote separators into clear header: 【الهامش / الحاشية】:
        3. Strips remaining HTML tags and formats line spacing cleanly.
        4. Prefixes explicit page marker: [ص: {page_num}]
        """
        cleaned = cls.clean_turath_html(text)
        if not cleaned:
            return ""
        return f"[ص: {page_num}]\n{cleaned}"

    def slice_section(
        self,
        raw_pages: List[str],
        start_page: int,
        end_page: int,
        current_title: str,
        next_title: Optional[str] = None
    ) -> str:
        """
        Slices the exact section content from raw_pages with zero boundary leakage.
        - Trims start_page before current_title
        - Trims end_page before next_title OR before any next title span tag
        - Tags each page with [ص: X]
        - Explicitly distinguishes footnotes with 【الهامش / الحاشية】:
        - Preserves intermediate text while preventing subsequent chapter leakage
        """
        if not raw_pages:
            return current_title

        num_pages = len(raw_pages)
        # Bounds check (1-indexed page numbers)
        start_idx = max(0, start_page - 1)
        end_idx = min(num_pages, end_page)

        if start_idx >= num_pages:
            return current_title

        # Scenario A: Section is contained within a SINGLE page
        if start_page == end_page:
            page_text = raw_pages[start_idx]
            anchor_start = self.find_anchor_index(page_text, current_title)
            s_pos = anchor_start if anchor_start is not None else 0

            # Find next title anchor if provided
            if next_title:
                anchor_end = self.find_anchor_index(page_text, next_title)
                if anchor_end is not None:
                    if anchor_end <= s_pos:
                        # Co-located headings (e.g. مقدمة and مقدمة الطبعة الثانية at the same offset)
                        # Zero body text exists between them -> Empty Container Node
                        return ""
                    else:
                        sliced = page_text[s_pos:anchor_end].strip()
                        return self.format_page_slice(sliced, start_page)

            # If next_title is NOT provided or not found, locate the NEXT title span on the same page
            next_span_match = re.search(r'<span[^>]*data-type=["\']title["\'][^>]*>', page_text[s_pos + 15:])
            if next_span_match:
                e_pos = s_pos + 15 + next_span_match.start()
                sliced = page_text[s_pos:e_pos].strip()
                return self.format_page_slice(sliced, start_page)

            sliced = page_text[s_pos:].strip()
            return self.format_page_slice(sliced, start_page)

        # Scenario B: Section spans MULTIPLE pages
        collected_parts: List[str] = []

        # 1. Start page: slice from current_title anchor onwards to the end of the start page
        first_page_text = raw_pages[start_idx]
        anchor_start = self.find_anchor_index(first_page_text, current_title)
        s_pos = anchor_start if anchor_start is not None else 0
        p1_slice = self.format_page_slice(first_page_text[s_pos:].strip(), start_page)
        if p1_slice:
            collected_parts.append(p1_slice)

        # 2. Intermediate pages: full page text with page numbers and footnote headers
        for p_idx in range(start_idx + 1, end_idx - 1):
            if p_idx < num_pages:
                mid_slice = self.format_page_slice(raw_pages[p_idx].strip(), p_idx + 1)
                if mid_slice:
                    collected_parts.append(mid_slice)

        # 3. End page: slice up to next_title anchor or next title span
        if end_idx - 1 > start_idx and end_idx - 1 < num_pages:
            last_page_text = raw_pages[end_idx - 1]
            anchor_end = None
            if next_title:
                anchor_end = self.find_anchor_index(last_page_text, next_title)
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
        return final_text if final_text else current_title
