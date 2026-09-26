"""
hierarchy_injector.py
---------------------
Context and hierarchy enrichment processor for Turath child chunks.
Injects domain, madhhab, author, and book structural breadcrumbs before embedding.
"""

from typing import List, Dict, Any
from ..models import TurathBookMeta, TurathNodeBoundary


class TurathHierarchyInjector:
    """
    Enriches raw Arabic chunk content with rich structural context metadata
    to optimize BGE-M3 dense and sparse vector relevance.
    """

    @classmethod
    def inject(
        cls,
        raw_text: str,
        book_meta: TurathBookMeta,
        node: TurathNodeBoundary
    ) -> str:
        """
        Builds the prefixed context string and attaches the raw text.
        """
        parts = []

        if book_meta.title:
            parts.append(f"الكتاب: {book_meta.title}")

        if book_meta.author:
            author_desc = book_meta.author
            if book_meta.author_death:
                author_desc += f" (ت {book_meta.author_death})"
            parts.append(f"المؤلف: {author_desc}")

        if book_meta.madhhab:
            parts.append(f"المذهب: {book_meta.madhhab}")

        if node.hierarchy:
            trail = " > ".join(node.hierarchy)
            parts.append(f"المسار: {trail}")

        prefix = " | ".join(parts)
        return f"السياق: [{prefix}]\n\nالنص: {raw_text.strip()}"
