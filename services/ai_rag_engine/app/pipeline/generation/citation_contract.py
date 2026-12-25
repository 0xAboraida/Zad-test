"""Validated, paragraph-scoped citation contract.

The model uses private markers such as ``[[cite:1@245,246;2@17]]``. They are
removed before returning the answer; public references are JSON objects and
paragraphs point to those objects by ID.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_PRIVATE_CITATION_MARKER = re.compile(r"\[\[cite:([^\]\r\n]+)\]\]", re.IGNORECASE)
_PARAGRAPH_BOUNDARY = re.compile(r"\n[ \t]*\n")
_PRIVATE_MARKER_PREFIX = "[[cite:"


class PrivateCitationStreamFilter:
    """Hide internal citation markers from live token events, including split chunks."""

    def __init__(self) -> None:
        self._pending = ""

    def push(self, chunk: str) -> str:
        self._pending += chunk
        visible: list[str] = []

        while self._pending:
            marker_start = self._pending.lower().find(_PRIVATE_MARKER_PREFIX)
            if marker_start >= 0:
                if marker_start:
                    visible.append(self._pending[:marker_start])
                marker_end = self._pending.find("]]", marker_start + len(_PRIVATE_MARKER_PREFIX))
                if marker_end < 0:
                    self._pending = self._pending[marker_start:]
                    break
                self._pending = self._pending[marker_end + 2 :]
                continue

            keep = 0
            max_suffix = min(len(self._pending), len(_PRIVATE_MARKER_PREFIX) - 1)
            for size in range(max_suffix, 0, -1):
                if self._pending[-size:].lower() == _PRIVATE_MARKER_PREFIX[:size]:
                    keep = size
                    break
            if keep:
                visible.append(self._pending[:-keep])
                self._pending = self._pending[-keep:]
            else:
                visible.append(self._pending)
                self._pending = ""
            break

        return "".join(visible)

    def finish(self) -> str:
        if self._pending.lower().startswith(_PRIVATE_MARKER_PREFIX):
            self._pending = ""
            return ""
        visible = self._pending
        self._pending = ""
        return visible


class CitationParagraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)


class StructuredCitationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_schema_version: str = "1.0"
    answer: str
    paragraphs: list[CitationParagraph] = Field(default_factory=list)
    citations: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _normalize_answer(text: str) -> str:
    text = _PRIVATE_CITATION_MARKER.sub("", text)
    text = re.sub(r"\[\[cite:[^\]\r\n]*\]\]?", "", text, flags=re.IGNORECASE)
    # Split headings glued to the previous word (e.g. "سب### شروط") and
    # ensure a space after heading hashes so Markdown renders them as headings.
    text = re.sub(r"(?<=[^\s#])(#{1,4})(?=[ \t]*[0-9\u0600-\u06FF])", r"\n\n\1", text)
    text = re.sub(r"^(#{1,4})(?=[0-9\u0600-\u06FF])", r"\1 ", text, flags=re.MULTILINE)
    # Remove orphan punctuation lines left behind after stripping [[cite:...]] after quote blocks.
    text = re.sub(r"([@%&$^])\s*\n+[ \t]*[.،؛]+\s*$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    return re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", text)


def _paragraph_index(text_before_marker: str) -> int:
    """Resolve the paragraph from original text, before global whitespace cleanup."""
    prefix = _normalize_answer(text_before_marker)
    if not prefix:
        return 0
    matches = list(re.finditer(r"\S.*?(?=(?:\n[ \t]*\n)|\Z)", prefix, re.DOTALL))
    return max(0, len(matches) - 1)


def _parse_marker(payload: str) -> list[tuple[int, list[int] | None]]:
    """Parse ``source@page,page;source@page`` without accepting guessed text."""
    references: list[tuple[int, list[int] | None]] = []
    for item in payload.split(";"):
        item = item.strip()
        if not item:
            continue
        source_text, separator, pages_text = item.partition("@")
        if not source_text.strip().isdigit():
            continue
        source_id = int(source_text.strip())
        pages: list[int] | None = None
        if separator:
            parsed_pages = [
                int(value.strip())
                for value in pages_text.split(",")
                if value.strip().isdigit() and int(value.strip()) > 0
            ]
            pages = list(dict.fromkeys(parsed_pages))
            if not pages:
                continue
        references.append((source_id, pages))
    return references


def _citation_for_page(citation: dict[str, Any], page: int) -> dict[str, Any]:
    result = citation.copy()
    result.update({"page_id": page, "start_page": page, "end_page": page})
    source_url = result.get("source_url")
    if source_url:
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        parsed = urlsplit(str(source_url))
        query = [(key, value) for key, value in parse_qsl(parsed.query) if key != "page"]
        query.append(("page", str(page)))
        result["source_url"] = urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
        )
    return result


def build_structured_citation_response(
    generated_text: str,
    available_citations: dict[str, dict[str, Any]],
    logger: Any = None,
) -> StructuredCitationResponse:
    """Remove private markers and resolve only verified sources/pages.

    A missing/invalid marker never falls back to attaching every retrieved source.
    Citation records are page-scoped and paragraph-scoped so the UI can render
    source cards next to the paragraph and deduplicate them for chapter summaries.
    """
    markers = list(_PRIVATE_CITATION_MARKER.finditer(generated_text or ""))
    marker_refs: list[tuple[int, list[tuple[int, list[int] | None]]]] = []
    for match in markers:
        marker_refs.append(
            (
                _paragraph_index((generated_text or "")[:match.start()]),
                _parse_marker(match.group(1)),
            )
        )

    answer = _normalize_answer(generated_text or "")
    if not answer:
        return StructuredCitationResponse(answer="", paragraphs=[], citations={})

    paragraph_matches = list(re.finditer(r"\S.*?(?=(?:\n[ \t]*\n)|\Z)", answer, re.DOTALL))
    paragraph_citations: dict[int, list[dict[str, Any]]] = {}
    citations: dict[str, dict[str, Any]] = {}
    citation_key_by_ref: dict[tuple[int, int, int | None], str] = {}

    for paragraph_index, references in marker_refs:
        if paragraph_index >= len(paragraph_matches):
            continue
        for source_id, requested_pages in references:
            source_key = f"cit_{source_id}"
            source = available_citations.get(source_key)
            if source is None:
                if logger:
                    logger.warning("Rejected citation to unknown source_id=%s", source_id)
                continue

            pages_to_emit = requested_pages
            if requested_pages is not None:
                allowed_pages = {
                    int(page)
                    for page in (source.get("citation_pages") or [])
                    if str(page).isdigit()
                }
                if not allowed_pages:
                    start = source.get("start_page") or source.get("page_id")
                    end = source.get("end_page") or start
                    if isinstance(start, int) and isinstance(end, int):
                        allowed_pages = set(range(start, end + 1))
                valid_pages = [page for page in requested_pages if page in allowed_pages]
                for page in set(requested_pages) - set(valid_pages):
                    if logger:
                        logger.warning(
                            "Rejected citation to unavailable page=%s source_id=%s",
                            page,
                            source_id,
                        )
                pages_to_emit = valid_pages
                if not pages_to_emit:
                    continue

            page_values: list[int | None] = pages_to_emit or [None]
            for page in page_values:
                ref = (paragraph_index, source_id, page)
                if ref in citation_key_by_ref:
                    continue
                citation_key = f"cit_{len(citations) + 1}"
                resolved = _citation_for_page(source, page) if page is not None else source.copy()
                resolved["citation_id"] = citation_key
                resolved["paragraph_index"] = paragraph_index
                resolved["source_index"] = source_id
                citations[citation_key] = resolved
                citation_key_by_ref[ref] = citation_key
                paragraph_citations.setdefault(paragraph_index, []).append(
                    {"citation_id": citation_key, "source_id": source_id, "page_id": page}
                )

    paragraphs: list[CitationParagraph] = []
    for index, match in enumerate(paragraph_matches):
        text = match.group(0).strip()
        if not text:
            continue
        paragraphs.append(
            CitationParagraph(
                index=index,
                text=text,
                citation_ids=[
                    item["citation_id"]
                    for item in paragraph_citations.get(index, [])
                ],
            )
        )

    return StructuredCitationResponse(
        answer=answer,
        paragraphs=paragraphs,
        citations=citations,
    )
