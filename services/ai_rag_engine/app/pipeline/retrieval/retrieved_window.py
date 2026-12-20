"""retrieved_window.py
--------------------
Duck-typed local context window used by the child-window retrieval path.

It intentionally exposes the same public attributes as ``RetrievedParent``
(``parent_id``, ``content``, ``original_content``, ``metadata``,
``best_child_score``, ``triggered_by``) so prompt building, citation mapping
and streaming code can consume both types without any branching.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RetrievedWindow:
    """A focused child chunk plus its immediate local neighbours."""

    parent_id: str
    content: str                        # Window text (centre child + neighbours) for the LLM
    original_content: str               # Same text with diacritics preserved for the UI
    metadata: Dict[str, Any]           # Citation/context metadata
    best_child_score: float            # RRF/vector score of the centre child
    triggered_by: List[str] = field(default_factory=list)
    chunk_id: str = ""                 # Centre child chunk id (citation granularity)
    page_start: int = 1
    page_end: int = 1
    snippet: str = ""
    neighbor_chunk_ids: List[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"RetrievedWindow(chunk_id={self.chunk_id!r}, "
            f"score={self.best_child_score:.4f}, "
            f"pages={self.page_start}-{self.page_end}, "
            f"book={self.metadata.get('book_title', 'N/A')!r})"
        )
