"""chunk_metadata.py
------------------
Helpers to build page-aware, UI-ready metadata for Turath child chunks.

The heading slicer prefixes each page slice with a ``[ص: N]`` marker, so the
child text itself is the single source of truth for the exact page range of a
chunk. These helpers are pure functions (no I/O) to keep the ingestion pipeline
easy to test and reuse by backfill scripts.
"""

from typing import Tuple, Dict, Any

from .heading_slicer import TurathHeadingAnchorSlicer
from services.ai_rag_engine.app.turath_rag.reader_links import build_zad_reader_url


SNIPPET_MAX_CHARS = 400


def build_snippet(child_text: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    """Derives a display snippet at retrieval time; it is not persisted in Qdrant."""
    if not child_text:
        return ""
    text = TurathHeadingAnchorSlicer.PAGE_MARKER_REGEX.sub(" ", child_text)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars // 2:
        cut = cut[:last_space]
    return cut.rstrip() + "…"


def resolve_child_page_range(
    child_text: str,
    fallback_start: int,
    fallback_end: int,
) -> Tuple[int, int]:
    """Returns the real ``(start_page, end_page)`` of a child chunk."""
    pages = TurathHeadingAnchorSlicer.extract_page_numbers(child_text)
    if not pages:
        return int(fallback_start or 1), int(fallback_end or fallback_start or 1)

    start_page = min(pages)
    end_page = max(pages)
    # Keep the range inside the enclosing chapter bounds when available.
    if fallback_end and end_page > fallback_end:
        end_page = max(start_page, fallback_end)
    return start_page, end_page


def build_child_metadata(
    book_meta: Any,
    book_id: int,
    child_start_page: int,
    existing: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Returns the unified metadata dict for a child chunk.

    Stores descriptive book metadata only. Retrieval keys such as ``book_id``
    and page ranges stay at the payload root; snippets are derived at retrieval.
    """
    metadata = dict(existing or {})
    metadata.pop("book_id", None)
    metadata.pop("madhhab", None)
    metadata.pop("snippet", None)
    metadata.pop("chapter_url", None)
    metadata["book_title"] = getattr(book_meta, "title", "") or metadata.get("book_title", "")
    metadata["author"] = getattr(book_meta, "author", "") or metadata.get("author", "")
    author_death = getattr(book_meta, "author_death", None) or metadata.get("author_death")
    if author_death:
        metadata["author_death"] = author_death
    else:
        metadata.pop("author_death", None)
    metadata["category"] = getattr(book_meta, "category", "") or metadata.get("category", "")
    metadata["sub_category"] = (
        getattr(book_meta, "sub_category", "")
        or metadata.get("sub_category")
        or getattr(book_meta, "category", "")
        or ""
    )
    metadata["source_url"] = build_zad_reader_url(book_id, child_start_page)
    return metadata
