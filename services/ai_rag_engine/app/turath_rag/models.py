"""
models.py
---------
Strongly-typed Dataclasses and Pydantic models for Turath Stateless RAG.
Follows SOLID principles and strict OOP data encapsulation.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
from .reader_links import build_zad_reader_url


class IslamicScience(str, Enum):
    FIQH_HANBALI = "fiqh_hanbali"
    FIQH_SHAFII = "fiqh_shafii"
    FIQH_MALIKI = "fiqh_maliki"
    FIQH_HANAFI = "fiqh_hanafi"
    FIQH_AAM = "fiqh_aam"
    AQEEDAH = "aqeedah"
    TAFSEER = "tafseer"
    HADITH = "hadith"
    SEERAH = "seerah"
    TARIKH = "tarikh"
    LUGHA = "lugha"
    GENERAL = "general"


@dataclass
class TurathBookMeta:
    """Encapsulates metadata for a Turath book."""
    book_id: int
    title: str
    author: str
    author_death: Optional[str] = None
    hijri_century: Optional[int] = None
    category: str = ""
    sub_category: str = ""
    domain: str = ""
    madhhab: Optional[str] = None
    total_pages: int = 0
    source_url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "book_id": self.book_id,
            "book_title": self.title,
            "author": self.author,
            "author_death": self.author_death,
            "hijri_century": self.hijri_century,
            "category": self.category,
            "sub_category": self.sub_category,
            "domain": self.domain,
            "madhhab": self.madhhab,
            "total_pages": self.total_pages,
            "source_url": self.source_url or build_zad_reader_url(self.book_id)
        }


@dataclass
class TurathNodeBoundary:
    """Represents a logical chapter/heading boundary in Turath's titletree."""
    node_id: str
    title: str
    hierarchy: List[str]
    start_page: int
    end_page: int
    level: int = 1


@dataclass
class TurathChildChunk:
    """Represents a fine-grained child chunk ready for embedding and Qdrant storage."""
    chunk_id: str
    parent_id: str
    book_id: int
    content: str
    raw_content: str
    hierarchy_prefix: str
    start_page: int
    end_page: int
    metadata: Dict[str, Any]
    dense_vector: Optional[List[float]] = None
    sparse_vector: Optional[Dict[str, float]] = None


@dataclass
class RetrievedParentLive:
    """Represents a parent section retrieved dynamically from Turath CDN/API in real-time."""
    parent_id: str
    book_id: int
    book_title: str
    author: str
    chapter_title: str
    hierarchy: List[str]
    start_page: int
    end_page: int
    content: str
    best_child_score: float
    triggered_by_chunk_ids: List[str] = field(default_factory=list)
    source_url: str = ""
    domain: str = ""
    madhhab: str = ""
    matched_page: int = 1
    snippet: str = ""
    # Phase 7: unified external source metadata (articles/fatwas).
    source_type: str = "book"
    source: str = ""
    date: str = ""
    tags: List[str] = field(default_factory=list)
    collection: str = ""
    url: str = ""


@dataclass
class ClusterQuotaStatus:
    """Diagnostics and memory metrics for a Qdrant cluster."""
    is_healthy: bool
    used_memory_bytes: int = 0
    total_memory_bytes: int = 0
    collections_count: int = 0
    points_count: int = 0
    message: str = ""
