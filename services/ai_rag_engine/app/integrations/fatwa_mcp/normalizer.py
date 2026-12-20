"""normalizer.py
--------------
Normalizes heterogeneous fatwa search results (JSON APIs or HTML scrapes) into a
single shape shared with the RAG citation pipeline:

    {
      "title": str,
      "url": str,
      "scholar": str,
      "date": str,
      "snippet": str,
      "source": str,
      "source_label": str,
      "source_type": "fatwa",
    }

All fields are plain strings (possibly empty) so downstream code never has to
handle ``None`` or site-specific keys.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional
from urllib.parse import urljoin

_SNIPPET_MAX_CHARS = 400
_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

TITLE_KEYS = ("title", "question", "question_title", "name", "heading")
URL_KEYS = ("url", "link", "href", "permalink", "source_url", "share_url")
DATE_KEYS = ("date", "published_at", "created_at", "createdAt", "publish_date", "created")
SNIPPET_KEYS = (
    "snippet",
    "excerpt",
    "description",
    "summary",
    "answer",
    "content",
    "text",
    "body",
)
SCHOLAR_KEYS = ("scholar", "author", "sheikh", "shaykh", "mufti", "teacher", "source_name")


def strip_html(value: Any) -> str:
    """Removes HTML tags and collapses whitespace."""
    if value is None:
        return ""
    text = str(value)
    if "<" in text and ">" in text:
        text = _TAG_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def truncate_snippet(text: str, max_chars: int = _SNIPPET_MAX_CHARS) -> str:
    """Truncates a snippet at a word boundary and appends an ellipsis."""
    text = (text or "").strip()
    if not text or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars // 2:
        cut = cut[:last_space]
    return cut.rstrip() + "…"


def _first_non_empty(raw: Dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = " ".join(str(v) for v in value if v)
        text = strip_html(value)
        if text:
            return text
    return ""


def normalize_fatwa_item(
    raw: Dict[str, Any],
    *,
    source: str,
    source_label: str = "",
    scholar: str = "",
    base_url: str = "",
    max_snippet_chars: int = _SNIPPET_MAX_CHARS,
) -> Optional[Dict[str, str]]:
    """Normalizes one raw result; returns ``None`` if it lacks enough identity."""
    if not isinstance(raw, dict):
        return None

    title = _first_non_empty(raw, TITLE_KEYS)
    url = _first_non_empty(raw, URL_KEYS)
    snippet = truncate_snippet(_first_non_empty(raw, SNIPPET_KEYS), max_snippet_chars)
    if not title and not snippet:
        return None

    if url and base_url:
        url = urljoin(base_url if base_url.endswith("/") else base_url + "/", url)
    if not url and base_url:
        url = base_url.rstrip("/")

    item_scholar = _first_non_empty(raw, SCHOLAR_KEYS) or scholar or source_label or source
    date = _first_non_empty(raw, DATE_KEYS)

    return {
        "title": title or snippet[:80],
        "url": url,
        "scholar": item_scholar,
        "date": date,
        "snippet": snippet,
        "source": source,
        "source_label": source_label or scholar or source,
        "source_type": "fatwa",
    }


def dedupe_fatwa_items(items: list[Dict[str, str]]) -> list[Dict[str, str]]:
    """Removes exact URL/title duplicates while preserving order."""
    seen: set[str] = set()
    deduped: list[Dict[str, str]] = []
    for item in items:
        key = (item.get("url") or "").strip() or f"{(item.get('title') or '').strip()}|{(item.get('source') or '').strip()}"
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped
