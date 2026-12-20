"""
turath_inspector.py
-------------------
Inspection and Human-in-the-Loop Preview Service for Turath Books.
Provides deep structural introspection, TOC tree parsing, precise heading-based
section slicing, and 300-word child chunk preview with side-by-side comparison
to the original chapter text and direct links to App.Turath.io reader.
"""

import logging
from typing import List, Dict, Any, Optional
from .cdn_fetcher import TurathCDNFetcher
from .toc_parser import TurathTOCParser
from .hierarchy_injector import TurathHierarchyInjector
from .heading_slicer import TurathHeadingAnchorSlicer, ArabicTextNormalizer
from ..models import TurathNodeBoundary

logger = logging.getLogger(__name__)


class TurathBookInspector:
    """
    Service responsible for pre-ingestion book inspection and chunk preview.
    Zero vector storage footprint; operates completely in RAM within milliseconds.
    """

    def __init__(self):
        self.fetcher = TurathCDNFetcher()
        self.slicer = TurathHeadingAnchorSlicer()

    async def inspect_book_structure(self, book_id: int) -> Dict[str, Any]:
        """
        Inspects the book's metadata and table of contents tree.
        Generates direct canonical links to each chapter on app.turath.io reader.
        Equipped with graceful fallback so transient network DNS errors don't crash.
        """
        try:
            book_meta, titletree = await self.fetcher.fetch_book_meta_and_toc(book_id)
            boundaries = TurathTOCParser.parse_boundaries(titletree, total_pages=book_meta.total_pages)
        except Exception as net_err:
            logger.warning(f"Could not fetch live TOC for book {book_id}: {net_err}. Providing fallback.")
            return {
                "book_id": book_id,
                "title": f"كتاب #{book_id}",
                "author": "غير متوفر حالياً",
                "author_death": None,
                "category": "عام",
                "madhhab": None,
                "domain": "general",
                "total_pages": 1,
                "headings_count": 0,
                "turath_book_url": f"https://app.turath.io/book/{book_id}",
                "headings": [],
                "network_warning": f"تعذر الاتصال بـ CDN تراث لجلب الفهرس التفصيلي، ولكن يمكنك المتابعة مباشرة وتوليد كود كاجل السحابي حيث ستتولى سحابة كاجل تنزيل الكتاب ومعالجته بالكامل دون استهلاك شبكتك."
            }

        total_pages = book_meta.total_pages or (boundaries[-1].end_page if boundaries else 1)

        headings = []
        for idx, node in enumerate(boundaries):
            # Canonical reader deep link in Turath SPA: https://app.turath.io/book/{book_id}?page={page}
            turath_url = f"https://app.turath.io/book/{book_id}?page={node.start_page}"
            headings.append({
                "index": idx,
                "node_id": node.node_id,
                "title": node.title,
                "hierarchy": node.hierarchy,
                "start_page": node.start_page,
                "end_page": node.end_page,
                "pages_count": max(1, node.end_page - node.start_page + 1),
                "turath_url": turath_url
            })

        return {
            "book_id": book_id,
            "title": book_meta.title,
            "author": book_meta.author,
            "author_death": book_meta.author_death,
            "category": book_meta.category,
            "madhhab": book_meta.madhhab,
            "domain": book_meta.domain,
            "total_pages": total_pages,
            "headings_count": len(headings),
            "turath_book_url": f"https://app.turath.io/book/{book_id}",
            "headings": headings
        }

    async def preview_chunks_with_originals(
        self,
        book_id: int,
        max_chunks: int = 120
    ) -> Dict[str, Any]:
        """
        Generates child chunks (300 words, 50 overlap) with precise section slicing,
        returning each chunk paired with the original sliced chapter text,
        its character offset in the original, and direct links to App.Turath.io reader.
        """
        book_meta, titletree, raw_pages = await self.fetcher.fetch_book_bundle(book_id)
        boundaries = TurathTOCParser.parse_boundaries(titletree, total_pages=len(raw_pages))

        if not boundaries:
            raise ValueError(f"Book {book_id} has no valid table of contents.")

        all_chunks: List[Dict[str, Any]] = []
        chapters_summary: List[Dict[str, Any]] = []

        CHILD_WORD_SIZE = 300
        OVERLAP_SIZE = 50

        for idx, node in enumerate(boundaries):
            parent_id = f"turath_p_{book_id}_{node.start_page}_{idx}"
            next_title = boundaries[idx + 1].title if idx + 1 < len(boundaries) else None

            # Precise section slicing (Anchor Slicer trims spillover before current title & after next title)
            raw_sliced_text = self.slicer.slice_section(
                raw_pages=raw_pages,
                start_page=node.start_page,
                end_page=node.end_page,
                current_title=node.title,
                next_title=next_title
            )

            # Clean raw HTML artifacts (like <span data-type="title">, </span>) and preserve clean paragraph structure
            original_chapter_text = self._clean_turath_text(raw_sliced_text)

            # Check if this node is an empty structural container (e.g. title-only or < 3 body words)
            clean_s = ArabicTextNormalizer.clean(original_chapter_text)
            clean_t = ArabicTextNormalizer.clean(node.title)
            s_words = clean_s.split()
            t_words = set(clean_t.split())
            body_words = [w for w in s_words if w not in t_words]

            if len(body_words) < 3:
                # Structural container node (folder header) with no independent text (e.g. 'مقدمة' or 'تمهيد' banner)
                # It does NOT generate chunks, but its title is already part of node.hierarchy for its children!
                continue

            turath_chapter_url = f"https://app.turath.io/book/{book_id}?page={node.start_page}"

            # Paragraph-preserving sliding window chunker
            child_slices = self._chunk_preserving_paragraphs(
                text=original_chapter_text,
                max_words=CHILD_WORD_SIZE,
                overlap_words=OVERLAP_SIZE,
                fallback_title=node.title
            )

            total_children = len(child_slices)
            chapter_words = len(original_chapter_text.split())
            chapters_summary.append({
                "chapter_index": idx,
                "parent_id": parent_id,
                "title": node.title,
                "start_page": node.start_page,
                "end_page": node.end_page,
                "words_count": chapter_words,
                "chunks_count": total_children,
                "turath_url": turath_chapter_url
            })

            for child_idx, child_text in enumerate(child_slices, 1):
                chunk_id = f"turath_c_{book_id}_{node.start_page}_{idx}_{child_idx}"

                # Calculate offset of child_text inside original_chapter_text for frontend highlighting
                clean_child = child_text.strip()
                match_start = original_chapter_text.find(clean_child[:60]) if len(clean_child) >= 60 else original_chapter_text.find(clean_child)
                match_length = len(clean_child)

                # Contextual header injected into vector representation
                context_header = f"[{book_meta.title} > {' > '.join(node.hierarchy)}]"

                enriched_preview = TurathHierarchyInjector.inject(
                    raw_text=child_text,
                    book_meta=book_meta,
                    node=node
                )

                chunk_item = {
                    "chunk_id": chunk_id,
                    "parent_id": parent_id,
                    "child_index": child_idx,
                    "total_children": total_children,
                    "chapter_title": node.title,
                    "hierarchy": node.hierarchy,
                    "start_page": node.start_page,
                    "end_page": node.end_page,
                    "words_count": len(child_text.split()),
                    "context_header": context_header,
                    "child_content": child_text,
                    "enriched_content": enriched_preview,
                    "original_chapter_text": original_chapter_text,
                    "highlight_start": match_start if match_start != -1 else 0,
                    "highlight_length": match_length,
                    "turath_url": turath_chapter_url
                }

                all_chunks.append(chunk_item)
                if len(all_chunks) >= max_chunks:
                    break

            if len(all_chunks) >= max_chunks:
                break

        return {
            "book_id": book_id,
            "book_title": book_meta.title,
            "author": book_meta.author,
            "total_chapters": len(boundaries),
            "total_chunks_previewed": len(all_chunks),
            "estimated_total_chunks": sum(c["chunks_count"] for c in chapters_summary),
            "chapters_summary": chapters_summary,
            "chunks": all_chunks
        }

    @staticmethod
    def _clean_turath_text(text: str) -> str:
        """Removes Turath HTML tags and normalizes spaces while strictly preserving paragraphs."""
        import re
        if not text:
            return ""
        # 1. Replace block tags with newline
        t = re.sub(r'</?(?:p|div|br|h[1-6])[^>]*>', '\n', text, flags=re.IGNORECASE)
        # 2. Strip inline tags like <span ...>, </span>
        t = re.sub(r'<[^>]+>', '', t)
        # 3. Clean spaces while preserving clean double newlines for paragraphs
        t = re.sub(r'[ \t]+', ' ', t)
        t = re.sub(r'\n\s*\n+', '\n\n', t)
        return t.strip()

    @classmethod
    def _chunk_preserving_paragraphs(
        cls,
        text: str,
        max_words: int = 300,
        overlap_words: int = 50,
        fallback_title: str = ""
    ) -> List[str]:
        """
        Slices text into Child Chunks following the exact RAG ParentChildChunker methodology:
        - Target: 300 words per chunk with exactly 50 words sliding overlap.
        - Margin Exception: If total words <= max_words * 1.2, keeps as one chunk without fragmentation.
        - Paragraph Preservation: Slices character spans directly from the original text,
          preserving all newlines, indents, and paragraph structures.
        """
        if not text or not text.strip():
            return []

        import re
        matches = list(re.finditer(r'\S+', text))
        total_words = len(matches)
        if total_words == 0:
            return []

        margin = int(max_words * 1.2)  # Allow a small final chunk tail to be absorbed.

        # Keep near-target short sections as one chunk (up to 360 words at the default target).
        if total_words <= margin:
            return [text.strip()]

        chunks: List[str] = []
        start_w = 0

        # A child chunk can start in the middle of a page (overlap or word-window
        # boundary), after that page's ``[ص: N]`` marker was emitted. Prefix the
        # active page marker so every chunk carries its real start page; pages
        # whose markers fall inside the slice are already kept as-is.
        marker_re = re.compile(r'\[ص:\s*([0-9٠-٩]+)\s*\]')
        markers = list(marker_re.finditer(text))

        def _active_page_before(pos: int):
            active = None
            for m in markers:
                if m.start() < pos:
                    active = m.group(1)
                else:
                    break
            return active

        def _starts_with_marker(pos: int) -> bool:
            return any(m.start() == pos for m in markers)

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
                if not _starts_with_marker(char_start):
                    active_page = _active_page_before(char_start)
                    if active_page:
                        chunk_str = f"[ص: {active_page}]\n{chunk_str}"
                chunks.append(chunk_str)

            if end_w >= total_words:
                break

            start_w = end_w - overlap_words

        return chunks if chunks else [text.strip()]

