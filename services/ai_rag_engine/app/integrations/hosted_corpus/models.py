"""Neutral data models for the hosted corpus provider."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _as_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


@dataclass(frozen=True)
class HostedPage:
    """A printed volume/page reference."""

    volume: Optional[str] = None
    page: Optional[int] = None

    @classmethod
    def from_api(cls, payload: Any) -> Optional["HostedPage"]:
        if not isinstance(payload, dict):
            return None
        volume_raw = payload.get("vol")
        volume = str(volume_raw).strip() if volume_raw not in (None, "") else None
        page = _as_int(payload.get("page"))
        if volume is None and page is None:
            return None
        return cls(volume=volume, page=page)


@dataclass(frozen=True)
class HostedPassage:
    """Normalized passage returned by a hosted corpus provider."""

    id: str
    text: str
    pages: Tuple[HostedPage, ...] = ()
    book_id: str = ""
    book_title: str = ""
    book_title_ar: str = ""
    author_id: Optional[int] = None
    author_name: str = ""
    author_name_ar: str = ""
    version_id: int = 0
    sequence_number: int = 0
    url: str = ""
    turath_url: str = ""
    footnotes: str = ""

    @property
    def printed_pages(self) -> List[int]:
        pages = [page.page for page in self.pages if page.page]
        return sorted(set(int(page) for page in pages))

    @property
    def first_page(self) -> Optional[int]:
        pages = self.printed_pages
        return pages[0] if pages else None

    @property
    def last_page(self) -> Optional[int]:
        pages = self.printed_pages
        return pages[-1] if pages else None

    @property
    def volume_label(self) -> Optional[str]:
        for page in self.pages:
            if page.volume:
                return page.volume
        return None

    @classmethod
    def from_api(cls, payload: Dict[str, Any]) -> "HostedPassage":
        if not isinstance(payload, dict):
            raise ValueError("Passage payload must be an object")
        pages: List[HostedPage] = []
        for raw_page in payload.get("pages") or []:
            page = HostedPage.from_api(raw_page)
            if page is not None:
                pages.append(page)

        book = payload.get("book") or {}
        author = payload.get("author") or {}
        if not isinstance(book, dict):
            book = {}
        if not isinstance(author, dict):
            author = {}

        pages_tuple = tuple(pages)
        return cls(
            id=str(payload.get("id") or ""),
            text=str(payload.get("text") or ""),
            pages=pages_tuple,
            book_id=str(book.get("id") or ""),
            book_title=str(book.get("title") or ""),
            book_title_ar=str(book.get("titleArabic") or ""),
            author_id=_as_int(author.get("id")),
            author_name=str(author.get("name") or ""),
            author_name_ar=str(author.get("nameArabic") or ""),
            version_id=_as_int(payload.get("versionId")) or 0,
            sequence_number=_as_int(payload.get("sequenceNumber")) or 0,
            url=str(payload.get("url") or ""),
            turath_url=str(payload.get("turathUrl") or ""),
            footnotes=str(payload.get("footnotes") or ""),
        )


@dataclass(frozen=True)
class HostedPassageDetail:
    """A passage plus its neighbouring passages in reading order."""

    center: HostedPassage
    before: Tuple[HostedPassage, ...] = ()
    after: Tuple[HostedPassage, ...] = ()

    @property
    def ordered(self) -> Sequence[HostedPassage]:
        return (*self.before, self.center, *self.after)

    @classmethod
    def from_api(cls, payload: Dict[str, Any]) -> "HostedPassageDetail":
        center = HostedPassage.from_api(payload)
        before = tuple(
            HostedPassage.from_api(item)
            for item in (payload.get("before") or [])
            if isinstance(item, dict)
        )
        after = tuple(
            HostedPassage.from_api(item)
            for item in (payload.get("after") or [])
            if isinstance(item, dict)
        )
        return cls(center=center, before=before, after=after)
