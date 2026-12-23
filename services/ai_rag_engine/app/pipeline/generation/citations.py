"""
citations.py
------------
Prepares the structured citation and context payloads for the Frontend UI.

Flow:
    1. Parsing: Loops through the list of `RetrievedParent` documents fetched from MongoDB.
    2. Extraction: Extracts precise book metadata (title, author, part, page, domain).
    3. Payload Creation: Builds a dictionary keyed by `cit_1`, `cit_2`, etc., containing this metadata.
    4. Original Content: Includes the `original_content` (text WITH Arabic diacritics/Tashkeel) in a separate context payload.

Why this file?
    The LLM doesn't need to see heavy JSON structures or fully diacritized text; it just needs raw information. 
    However, the User Interface needs beautifully formatted text and structured book metadata to render 
    rich citation cards. This file decouples the UI preparation logic from the LLM prompt building logic.
"""

from typing import List, Dict, Any, Tuple
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent

_SNIPPET_MAX_CHARS = 400


def _first_value(metadata: Dict[str, Any], *keys: str) -> Any:
    """Returns the first non-empty value for the given metadata keys.

    This keeps citation mapping compatible with both engines:
    - Mongo parents expose ``page_id`` / ``part``.
    - Turath parents expose ``start_page`` / ``end_page`` / ``book_id``.
    """
    for key in keys:
        value = metadata.get(key)
        if value is None or value == "" or value == 0 or value == "0":
            continue
        return value
    return None


def _build_snippet(parent: RetrievedParent, metadata: Dict[str, Any]) -> str:
    """Builds the quoted text shown per citation (original text with diacritics)."""
    snippet = str(metadata.get("snippet") or "").strip()
    if not snippet:
        snippet = (parent.original_content or parent.content or "").strip()

    if len(snippet) <= _SNIPPET_MAX_CHARS:
        return snippet

    cut = snippet[:_SNIPPET_MAX_CHARS]
    last_space = cut.rfind(" ")
    if last_space > _SNIPPET_MAX_CHARS // 2:
        cut = cut[:last_space]
    return cut.rstrip() + "…"


def _build_full_text(parent: RetrievedParent, metadata: Dict[str, Any]) -> str:
    """Builds the full citation text shown when the user expands a citation."""
    text = (parent.original_content or parent.content or "").strip()
    if text:
        return text
    return str(metadata.get("snippet") or "").strip()


def prepare_citations_payloads(parents: List[RetrievedParent]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Extracts citation metadata and context payload from the retrieved parent chunks.

    This function strictly handles preparing the JSON-serializable dictionaries for the UI.
    It uses `parent.original_content` (with diacritics) for beautiful UI display.
    
    Returns:
        Tuple containing:
        - citations_data (Dict): Metadata dictionary keyed by cit_1, cit_2 etc.
        - context_payload (List[Dict]): Raw context texts for the UI context panel.
    """
    citations_data = {}
    context_payload = []

    for i, parent in enumerate(parents, start=1):
        m = parent.metadata
        
        # Build hierarchy string
        hierarchy_val = m.get("hierarchy")
        hierarchy_str = ""
        if isinstance(hierarchy_val, list):
            hierarchy_str = " > ".join(str(s) for s in hierarchy_val if s)
        elif isinstance(hierarchy_val, dict):
            kitab = hierarchy_val.get("kitab") or ""
            sections = hierarchy_val.get("sections") or []
            hierarchy_str = str(kitab) if kitab else ""
            if sections:
                if hierarchy_str:
                    hierarchy_str += " > "
                hierarchy_str += " > ".join(str(s) for s in sections if s)
        elif isinstance(hierarchy_val, str):
            hierarchy_str = hierarchy_val

        # 1. Build full citations data for the UI based on citation_format.json
        page_id = _first_value(m, "page_id", "start_page")
        start_page = _first_value(m, "start_page", "page_id")
        end_page = _first_value(m, "end_page", "start_page", "page_id")
        triggered_by = getattr(parent, "triggered_by", None) or []

        citation = {
            "book_title": m.get("book_title"),
            "madhhab": m.get("madhhab"),
            "author": m.get("author"),
            "author_death": m.get("author_death"),
            "total_parts": m.get("total_parts"),
            "part": str(m.get("part")) if m.get("part") is not None else None,
            "page_id": page_id,
            "hierarchy": hierarchy_str,
            "chapter_title": m.get("chapter_title") or None,
            "source_url": m.get("source_url", m.get("link", m.get("url", ""))),
        }

        # Additive (v2) citation fields — only when available, to keep payloads clean.
        extra_fields = {
            "book_id": m.get("book_id"),
            "start_page": start_page,
            "end_page": end_page,
            "snippet": _build_snippet(parent, m) or None,
            "full_text": _build_full_text(parent, m) or None,
            "chunk_id": m.get("chunk_id") or (triggered_by[0] if triggered_by else None),
            "parent_id": getattr(parent, "parent_id", None),
            "engine": m.get("engine"),
            "source_type": m.get("source_type") or "book",
            "source": m.get("source") or None,
            "date": m.get("date") or None,
            "tags": [str(tag) for tag in (m.get("tags") or [])] or None,
            "citation_pages": m.get("citation_pages") or None,
        }
        citation.update({k: v for k, v in extra_fields.items() if v is not None})

        citations_data[f"cit_{i}"] = citation

        # 3. Build pure context payload for the UI context panel
        context_payload.append({
            "id": i,
            "content": parent.original_content or parent.content,
            "domain": m.get("domain"),
            "book_title": m.get("book_title"),
            "page_id": page_id,
            "start_page": start_page,
            "end_page": end_page,
            "snippet": citation.get("snippet"),
            "source_url": citation["source_url"]
        })

    return citations_data, context_payload
