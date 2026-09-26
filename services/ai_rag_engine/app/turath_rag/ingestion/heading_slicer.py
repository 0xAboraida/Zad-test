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
        # 1. Remove Tashkeel & Tatweel
        t = cls.TASHKEEL_REGEX.sub("", text)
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

    def __init__(self, min_match_words: int = 2):
        self.min_match_words = min_match_words

    GENERIC_WORDS = {
        "فصل", "باب", "كتاب", "مساله", "مبحث", "مطلب", "فرع", "تنبيه",
        "خاتمه", "مقدمه", "فائده", "في", "من", "عن", "علي", "الي", "مع"
    }

    def find_anchor_index(self, page_text: str, heading_title: str) -> Optional[int]:
        """
        Locates the character start offset of a heading title inside a page text.
        Returns the character index in the ORIGINAL page_text, or None if not confidently found.
        """
        if not page_text or not heading_title:
            return None

        clean_heading = ArabicTextNormalizer.clean(heading_title)
        if not clean_heading:
            return None

        # 1. Direct substring match on original text
        direct_idx = page_text.find(heading_title.strip())
        if direct_idx != -1:
            return direct_idx

        # 2. Normalized text search with line-by-line scanning
        lines = page_text.split("\n")
        curr_offset = 0
        heading_words = [w for w in clean_heading.split() if len(w) > 1]
        distinctive_words = [w for w in heading_words if w not in self.GENERIC_WORDS]

        for line in lines:
            clean_line = ArabicTextNormalizer.clean(line)
            if not clean_line:
                curr_offset += len(line) + 1
                continue

            # Check full phrase in line
            if clean_heading in clean_line:
                return curr_offset

            # Check distinctive words matching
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

    @classmethod
    def clean_turath_html(cls, text: str) -> str:
        """
        Cleans raw Turath HTML markup:
        - Transforms heading title spans cleanly into brackets: 【فصل ...】
        - Strips any remaining HTML tags and formats line spacing cleanly.
        """
        if not text:
            return ""
        # Transform heading spans cleanly into brackets: <span ...>[...]</span> -> 【...】
        t = re.sub(r'<span[^>]*data-type=["\']title["\'][^>]*>\s*\[?(.*?)\]?\s*</span>', r'【\1】\n', text)
        # Remove any other leftover HTML tags
        t = re.sub(r'</?[a-zA-Z0-9]+[^>]*>', '', t)
        # Clean extra spaces
        t = re.sub(r'[ \t]+', ' ', t)
        t = re.sub(r'\n{3,}', '\n\n', t)
        return t.strip()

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
        - Preserves intermediate text while preventing subsequent chapter leakage
        - Cleans HTML tags cleanly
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
            anchor_end = None
            if next_title:
                anchor_end = self.find_anchor_index(page_text, next_title)

            # If next_title is NOT provided or not found, locate the NEXT title span on the same page
            if anchor_end is None or anchor_end <= s_pos:
                next_span_match = re.search(r'<span[^>]*data-type=["\']title["\'][^>]*>', page_text[s_pos + 15:])
                if next_span_match:
                    anchor_end = s_pos + 15 + next_span_match.start()

            e_pos = anchor_end if (anchor_end is not None and anchor_end > s_pos) else len(page_text)
            sliced = page_text[s_pos:e_pos].strip()
            return self.clean_turath_html(sliced) if sliced else self.clean_turath_html(page_text)

        # Scenario B: Section spans MULTIPLE pages
        collected_parts: List[str] = []

        # 1. Start page: slice from current_title anchor onwards
        first_page_text = raw_pages[start_idx]
        anchor_start = self.find_anchor_index(first_page_text, current_title)
        s_pos = anchor_start if anchor_start is not None else 0

        # Check if the chapter actually finished early on the very first page
        early_end = None
        if next_title:
            early_end = self.find_anchor_index(first_page_text, next_title)
        if early_end is None or early_end <= s_pos:
            next_span_match = re.search(r'<span[^>]*data-type=["\']title["\'][^>]*>', first_page_text[s_pos + 15:])
            if next_span_match:
                early_end = s_pos + 15 + next_span_match.start()

        if early_end is not None and early_end > s_pos:
            # Chapter started and finished on the first page!
            return self.clean_turath_html(first_page_text[s_pos:early_end].strip())

        collected_parts.append(first_page_text[s_pos:].strip())

        # 2. Intermediate pages: check if next title span appeared
        section_ended = False
        for p_idx in range(start_idx + 1, end_idx - 1):
            if p_idx < num_pages:
                p_text = raw_pages[p_idx].strip()
                span_match = re.search(r'<span[^>]*data-type=["\']title["\'][^>]*>', p_text)
                if span_match:
                    collected_parts.append(p_text[:span_match.start()].strip())
                    section_ended = True
                    break
                collected_parts.append(p_text)

        # 3. End page: slice up to next_title anchor or next title span
        if not section_ended and end_idx - 1 > start_idx and end_idx - 1 < num_pages:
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
                if trimmed:
                    collected_parts.append(trimmed)
            else:
                collected_parts.append(last_page_text.strip())

        final_text = "\n\n".join(p for p in collected_parts if p).strip()
        cleaned = self.clean_turath_html(final_text)
        return cleaned if cleaned else current_title
