"""Hosted corpus retrieval integrated with the Zad pipeline.

Produces ``RetrievedWindow`` objects that expose the same attributes as
``RetrievedParent`` so generation, prompts, citations, and streaming consume
them without any branching. All public metadata stays provider-neutral.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.observability import flow
from services.ai_rag_engine.app.pipeline.retrieval.retrieved_window import (
    RetrievedWindow,
)
from services.ai_rag_engine.app.turath_rag.reader_links import build_zad_reader_url

from .genres import normalize_genres
from .models import HostedPage, HostedPassage, HostedPassageDetail
from .provider import (
    HostedCorpusAuthError,
    HostedCorpusError,
    HostedCorpusProvider,
    HostedCorpusRateLimitError,
    QafHostedCorpusProvider,
)

logger = logging.getLogger(__name__)

ENGINE_NAME = "hosted_corpus"
RETRIEVAL_MODE_NAME = "hosted_passages"
_SNIPPET_MAX_CHARS = 400


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _hosted_api_key() -> str:
    return str(getattr(settings, "HOSTED_CORPUS_API_KEY", "") or "").strip()


def is_hosted_corpus_available() -> bool:
    """True only when the feature flag is on and a server-side key exists."""
    return bool(
        _as_bool(getattr(settings, "HOSTED_CORPUS_ENABLED", False))
        and _hosted_api_key()
    )


def get_hosted_corpus_status() -> Dict[str, Any]:
    """Provider-neutral status block safe to expose from admin endpoints."""
    enabled = _as_bool(getattr(settings, "HOSTED_CORPUS_ENABLED", False))
    configured = bool(_hosted_api_key())
    return {
        "enabled": enabled,
        "configured": configured,
        "available": bool(enabled and configured),
        "retrieval_mode": RETRIEVAL_MODE_NAME,
        "engine": ENGINE_NAME,
    }


class _TtlCache:
    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(1, int(max_entries))
        self._items: Dict[str, Tuple[float, Any]] = {}

    def get(self, key: str) -> Any:
        item = self._items.get(key)
        if item is None:
            return None
        expires_at, value = item
        if expires_at <= time.monotonic():
            self._items.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        if ttl_seconds <= 0:
            return
        if len(self._items) >= self._max_entries:
            now = time.monotonic()
            expired = [k for k, (exp, _) in self._items.items() if exp <= now]
            for k in expired:
                self._items.pop(k, None)
            if len(self._items) >= self._max_entries:
                oldest_key = min(self._items, key=lambda k: self._items[k][0])
                self._items.pop(oldest_key, None)
        self._items[key] = (time.monotonic() + float(ttl_seconds), value)


def _build_snippet(text: str) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= _SNIPPET_MAX_CHARS:
        return cleaned
    cut = cleaned[:_SNIPPET_MAX_CHARS]
    last_space = cut.rfind(" ")
    if last_space > _SNIPPET_MAX_CHARS // 2:
        cut = cut[:last_space]
    return cut.rstrip() + "…"


def _passage_text(passage: HostedPassage) -> str:
    text = str(passage.text or "").strip()
    footnotes = str(passage.footnotes or "").strip()
    if footnotes:
        return f"{text}\nالحواشي: {footnotes}" if text else f"الحواشي: {footnotes}"
    return text


def build_hosted_window(
    center: HostedPassage,
    *,
    ordered_passages: Optional[List[HostedPassage]] = None,
    score: float = 0.0,
    domain: str = "",
    madhhab: str = "",
    expansion_direction: str = "-",
    expansion_steps: int = 0,
    expansion_reason: str = "",
) -> RetrievedWindow:
    """Converts a hosted passage (optionally with neighbours) to a window."""
    passages = [p for p in (ordered_passages or [center]) if p is not None]
    if center not in passages:
        passages = [center, *passages]

    # Keep neighbours from the same printed edition only.
    if center.version_id:
        filtered = [p for p in passages if p is center or not p.version_id or p.version_id == center.version_id]
        if filtered:
            passages = filtered

    multiple = len(passages) > 1
    parts: List[str] = []
    citation_pages: List[int] = []
    volumes: List[str] = []
    for index, passage in enumerate(passages):
        text = _passage_text(passage)
        if not text:
            continue
        first_page = passage.first_page
        if multiple:
            if first_page:
                marker = f"[ص: {first_page}]"
            elif index == 0:
                marker = ""
            else:
                marker = ""
            if marker:
                parts.append(f"{marker}\n{text}")
            else:
                parts.append(text)
        else:
            parts.append(text)
        citation_pages.extend(passage.printed_pages)
        volume = passage.volume_label
        if volume and volume not in volumes:
            volumes.append(volume)

    content = "\n\n".join(parts).strip() or str(center.text or "").strip()
    unique_pages = sorted(set(int(page) for page in citation_pages if page))
    page_start = unique_pages[0] if unique_pages else None
    page_end = unique_pages[-1] if unique_pages else None
    center_pages = center.printed_pages
    center_meta_page = (center_pages[0] if center_pages else None)

    book_title = (center.book_title_ar or center.book_title or "").strip()
    author = (center.author_name_ar or center.author_name or "").strip()
    snippet = _build_snippet(center.text) or _build_snippet(content)

    book_id = int(center.version_id) if center.version_id else None
    source_url = (
        build_zad_reader_url(book_id, center_meta_page)
        if book_id and center_meta_page
        else (build_zad_reader_url(book_id) if book_id else "")
    )

    metadata: Dict[str, Any] = {
        "book_title": book_title,
        "author": author,
        "author_death": None,
        "madhhab": madhhab or "",
        "domain": domain or "",
        "hierarchy": [],
        "chapter_title": "",
        "snippet": snippet,
        "source_url": source_url,
        "book_id": book_id,
        "start_page": page_start,
        "end_page": page_end,
        "page_id": center_meta_page or page_start,
        "part": volumes[0] if len(volumes) == 1 else (center.volume_label or None),
        "citation_pages": unique_pages,
        "engine": ENGINE_NAME,
        "retrieval_mode": RETRIEVAL_MODE_NAME,
        "source_type": "book",
        "expansion_direction": expansion_direction or "-",
        "expansion_steps": int(expansion_steps or 0),
        "expansion_reason": expansion_reason or "",
    }

    neighbor_ids = [p.id for p in passages if p.id and p.id != center.id]
    return RetrievedWindow(
        parent_id=center.id,
        content=content,
        original_content=content,
        metadata=metadata,
        best_child_score=float(score or 0.0),
        triggered_by=[center.id] if center.id else [],
        chunk_id=center.id,
        page_start=page_start or 1,
        page_end=page_end or (page_start or 1),
        snippet=snippet,
        neighbor_chunk_ids=neighbor_ids,
    )


def _slice_ordered_passages(
    center: HostedPassage,
    ordered: List[HostedPassage],
    direction: str,
    steps: int,
) -> List[HostedPassage]:
    if not ordered:
        return [center]
    center_idx = next((i for i, p in enumerate(ordered) if p.id == center.id), None)
    if center_idx is None:
        return ordered
    max_steps = max(1, int(steps or 1))
    if direction == "prev":
        start = max(0, center_idx - max_steps)
        return ordered[start : center_idx + 1]
    if direction == "next":
        end = min(len(ordered), center_idx + max_steps + 1)
        return ordered[center_idx:end]
    start = max(0, center_idx - max_steps)
    end = min(len(ordered), center_idx + max_steps + 1)
    return ordered[start:end]


_MADHHAB_TO_GENRE: Dict[str, str] = {
    "حنفي": "hanafi-fiqh",
    "الحنفي": "hanafi-fiqh",
    "المذهب الحنفي": "hanafi-fiqh",
    "مالكي": "maliki-fiqh",
    "المالكي": "maliki-fiqh",
    "المذهب المالكي": "maliki-fiqh",
    "شافعي": "shafii-fiqh",
    "الشافعي": "shafii-fiqh",
    "المذهب الشافعي": "shafii-fiqh",
    "حنبلي": "hanbali-fiqh",
    "الحنبلي": "hanbali-fiqh",
    "المذهب الحنبلي": "hanbali-fiqh",
}


class HostedCorpusRetriever:
    """Search/read-through retriever over a hosted corpus provider."""

    def __init__(
        self,
        provider: HostedCorpusProvider,
        *,
        search_cache: Optional[_TtlCache] = None,
        lookup_cache: Optional[_TtlCache] = None,
    ) -> None:
        self.provider = provider
        self._search_cache = search_cache or _TtlCache()
        self._lookup_cache = lookup_cache or _TtlCache()

    def _locale(self) -> str:
        raw = str(getattr(settings, "HOSTED_CORPUS_LOCALE", "ar") or "ar").strip().lower()
        return "en" if raw == "en" else "ar"

    def _search_limit(self, top_k: int) -> int:
        configured = _as_int(getattr(settings, "HOSTED_CORPUS_SEARCH_LIMIT", 20), 20)
        return max(1, min(25, max(top_k, configured)))

    async def _lookup_top(self, kind: str, name: str) -> Optional[Dict[str, Any]]:
        query = " ".join(str(name or "").split())[:200]
        if not query:
            return None
        locale = self._locale()
        cache_key = f"{kind}:{locale}:{query.lower()}"
        cached = self._lookup_cache.get(cache_key)
        if cached is not None:
            return cached if cached != "__none__" else None
        candidates = await self.provider.lookup(kind, query, locale=locale)
        top = candidates[0] if candidates else None
        ttl = _as_float(getattr(settings, "HOSTED_CORPUS_LOOKUP_TTL_SECONDS", 86400), 86400)
        self._lookup_cache.set(cache_key, top if top is not None else "__none__", ttl)
        return top

    async def _resolve_filters(
        self,
        q_filters: Dict[str, Any],
        author: Any,
        source_book: Any,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
        author_name = (
            q_filters.get("metadata.author")
            or q_filters.get("author")
            or author
        )
        book_title = (
            q_filters.get("metadata.book_title")
            or q_filters.get("book_title")
            or q_filters.get("source_book")
            or source_book
        )
        forced_book_id: Optional[int] = None
        raw_book_id = q_filters.get("book_id")
        if raw_book_id not in (None, ""):
            try:
                forced_book_id = int(raw_book_id)
            except (TypeError, ValueError):
                forced_book_id = None

        filters: Dict[str, Any] = {}
        raw_genres = q_filters.get("genres")
        if raw_genres is None:
            raw_genres = q_filters.get("genre")
        genres = normalize_genres(raw_genres)
        if genres:
            filters["genres"] = genres
        if author_name:
            try:
                candidate = await self._lookup_top("author", str(author_name))
                author_id = candidate.get("id") if candidate else None
                if author_id is not None:
                    filters["authorIds"] = [int(author_id)]
            except HostedCorpusRateLimitError:
                raise
            except HostedCorpusError as exc:
                logger.warning("[HostedCorpus] Author lookup skipped: %s", exc)
        if book_title:
            try:
                candidate = await self._lookup_top("book", str(book_title))
                book_uuid = candidate.get("id") if candidate else None
                if book_uuid:
                    filters["bookIds"] = [str(book_uuid)]
            except HostedCorpusRateLimitError:
                raise
            except HostedCorpusError as exc:
                logger.warning("[HostedCorpus] Book lookup skipped: %s", exc)

        return (filters or None), forced_book_id

    async def _search_cached(
        self,
        query: str,
        *,
        limit: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[HostedPassage]:
        locale = self._locale()
        cache_key = json.dumps(
            {
                "q": query,
                "limit": limit,
                "filters": filters or {},
                "locale": locale,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        results = await self.provider.search(
            query,
            limit=limit,
            filters=filters,
            locale=locale,
        )
        ttl = _as_float(getattr(settings, "HOSTED_CORPUS_CACHE_TTL_SECONDS", 600), 600)
        self._search_cache.set(cache_key, list(results), ttl)
        return list(results)

    async def retrieve(
        self,
        queries: List[str],
        domain: str = "",
        madhhab: Optional[str] = None,
        author: Optional[Any] = None,
        source_book: Optional[Any] = None,
        multi_filters: Optional[List[Dict[str, Any]]] = None,
        custom_filters: Optional[Dict[str, Any]] = None,
        genres: Optional[Any] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievedWindow]:
        if not self.provider.is_configured:
            return []
        t0 = time.time()
        configured_top_k = _as_int(getattr(settings, "HOSTED_CORPUS_TOP_K", 15), 15)
        final_top_k = max(1, min(20, _as_int(top_k, configured_top_k) if top_k is not None else configured_top_k))
        limit = self._search_limit(final_top_k)

        candidates: Dict[str, Tuple[float, HostedPassage]] = {}
        total_results = 0
        for index, raw_query in enumerate(queries or []):
            query = " ".join(str(raw_query or "").split())
            if not query:
                continue
            q_filters = dict(
                (multi_filters[index] if multi_filters and index < len(multi_filters) else {}) or {}
            )
            if custom_filters:
                q_filters.update(custom_filters)
            selected_genres = normalize_genres(genres)
            if selected_genres:
                existing_genres = normalize_genres(
                    q_filters.get("genres")
                    if q_filters.get("genres") is not None
                    else q_filters.get("genre")
                )
                q_filters["genres"] = normalize_genres(
                    [*existing_genres, *selected_genres]
                )
            elif not q_filters.get("genres") and not q_filters.get("genre"):
                q_madhhab = str(q_filters.get("madhhab") or madhhab or "").strip()
                mapped_genre = _MADHHAB_TO_GENRE.get(q_madhhab)
                if mapped_genre:
                    q_filters["genres"] = [mapped_genre]
            filters, forced_book_id = await self._resolve_filters(q_filters, author, source_book)

            passages = await self._search_cached(query, limit=limit, filters=filters)
            if forced_book_id is not None:
                passages = [p for p in passages if p.version_id == forced_book_id]
            total_results += len(passages)
            flow.line(
                f"hosted query #{index + 1}: results={len(passages)} | filters="
                f"{sorted(filters.keys()) if filters else 'none'}"
            )
            for rank, passage in enumerate(passages):
                if not passage.id:
                    continue
                score = max(0.0, 1.0 - (0.05 * rank))
                existing = candidates.get(passage.id)
                if existing is None or score > existing[0]:
                    candidates[passage.id] = (score, passage)

        if not candidates:
            flow.line(
                f"hosted result  : 0 windows | results=0 | latency={round((time.time() - t0) * 1000, 1)}ms"
            )
            return []

        ranked = sorted(
            candidates.values(),
            key=lambda item: item[0],
            reverse=True,
        )[:final_top_k]

        expand_top_n = max(0, _as_int(getattr(settings, "HOSTED_CORPUS_EXPAND_TOP_N", 8), 8))
        expand_radius = max(0, min(5, _as_int(getattr(settings, "HOSTED_CORPUS_EXPAND_RADIUS", 1), 1)))
        details_enabled = expand_top_n > 0

        decision_map: Dict[str, Dict[str, Any]] = {}
        agent_degraded = False
        if details_enabled and ranked:
            try:
                from services.ai_rag_engine.app.turath_rag.retrieval.expansion_agent import (
                    ChildWindowExpansionAgent,
                )

                agent = getattr(self, "_expansion_agent", None)
                if agent is None:
                    agent = ChildWindowExpansionAgent()
                    self._expansion_agent = agent
                eval_chunks = [
                    {
                        "chunk_id": str(p.id),
                        "metadata": {"book_title": (p.book_title_ar or p.book_title or "").strip()},
                        "chapter_title": "",
                        "start_page": p.page_number,
                        "content": _passage_text(p),
                    }
                    for _, p in ranked
                ]
                agent_query = " | ".join(
                    " ".join(str(q or "").split()) for q in (queries or []) if str(q or "").strip()
                )[:500]
                decision_map = await agent.decide_round(
                    query=agent_query,
                    chunks=eval_chunks,
                    round_num=1,
                )
                decision_counts: Dict[str, int] = {}
                fallback_flags: set[str] = set()
                for dec in decision_map.values():
                    dkey = str(dec.get("direction", "keep"))
                    decision_counts[dkey] = decision_counts.get(dkey, 0) + 1
                    rkey = str(dec.get("reason") or "")
                    if rkey.startswith(("agent_unavailable", "missing_decision")):
                        fallback_flags.add(rkey)
                agent_degraded = len(fallback_flags) == len(ranked)
                flow.line(
                    f"exp-agent r1   : evaluated={len(eval_chunks)} | decisions={decision_counts}"
                    + (f" | degraded={sorted(fallback_flags)}" if fallback_flags else "")
                )
            except Exception as exc:
                agent_degraded = True
                logger.warning("[HostedCorpus] Expansion agent failed, falling back to radius=%d: %s", expand_radius, exc)
                flow.note(f"expansion agent failed ({type(exc).__name__}) -> fallback radius={expand_radius}")

        dropped_ids: set[str] = set()
        if decision_map and not agent_degraded:
            for cid, dec in decision_map.items():
                if dec.get("direction") == "drop":
                    dropped_ids.add(cid)
            # Guardrail: keep at least top 2 chunks if agent drops too aggressively
            if len(ranked) - len(dropped_ids) < min(2, len(ranked)):
                for _, p in ranked[: min(2, len(ranked))]:
                    dropped_ids.discard(str(p.id))

        windows: List[RetrievedWindow] = []
        for index, (score, passage) in enumerate(ranked):
            dec = decision_map.get(str(passage.id), {})
            dec_dir = str(dec.get("direction") or "-")
            dec_steps = int(dec.get("steps") or 0)
            dec_reason = str(dec.get("reason") or "")

            if str(passage.id) in dropped_ids:
                book_lbl = (passage.book_title_ar or passage.book_title or "غير محدد").strip()
                flow.line(
                    f"exp-agent drop : [{book_lbl}] page={passage.page_number or '-'} | سبب التوسيع: {dec_reason[:140]}"
                )
                continue

            center = passage
            ordered: Optional[List[HostedPassage]] = None
            fetch_radius = 0
            if details_enabled:
                if not agent_degraded and dec_dir in ("prev", "next", "both") and dec_steps > 0:
                    fetch_radius = max(1, min(5, dec_steps))
                elif (agent_degraded or dec_dir == "-") and index < expand_top_n:
                    fetch_radius = expand_radius
                    if dec_dir == "-" or dec_reason.startswith(("agent_unavailable", "missing_decision")):
                        dec_dir = "both"
                        dec_steps = expand_radius

            if details_enabled and fetch_radius > 0:
                try:
                    detail: HostedPassageDetail = await self.provider.get_passage(
                        passage.id,
                        radius=fetch_radius,
                        locale=self._locale(),
                    )
                    center = detail.center if detail.center.id else passage
                    raw_ordered = list(detail.ordered)
                    if not agent_degraded and dec_dir in ("prev", "next", "both"):
                        ordered = _slice_ordered_passages(center, raw_ordered, dec_dir, fetch_radius)
                    else:
                        ordered = raw_ordered
                except (HostedCorpusRateLimitError, HostedCorpusAuthError) as exc:
                    logger.warning(
                        "[HostedCorpus] Context expansion stopped, using search passages only: %s",
                        exc,
                    )
                    details_enabled = False
                except HostedCorpusError as exc:
                    logger.warning("[HostedCorpus] Context expansion skipped: %s", exc)
            windows.append(
                build_hosted_window(
                    center,
                    ordered_passages=ordered,
                    score=score,
                    domain=domain or "",
                    madhhab=madhhab or "",
                    expansion_direction=dec_dir,
                    expansion_steps=dec_steps,
                    expansion_reason=dec_reason,
                )
            )

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        flow.line(
            f"hosted result  : windows={len(windows)} | results={total_results} | latency={elapsed_ms}ms"
        )
        return windows


_hosted_retriever: Optional[HostedCorpusRetriever] = None


def create_hosted_corpus_provider() -> HostedCorpusProvider:
    return QafHostedCorpusProvider(
        api_key=_hosted_api_key(),
        base_url=str(
            getattr(settings, "HOSTED_CORPUS_BASE_URL", "https://api.qaf.ai/v1")
            or "https://api.qaf.ai/v1"
        ),
        timeout_seconds=_as_float(
            getattr(settings, "HOSTED_CORPUS_TIMEOUT_SECONDS", 12.0),
            12.0,
        ),
        max_retries=_as_int(getattr(settings, "HOSTED_CORPUS_MAX_RETRIES", 2), 2),
    )


def get_hosted_corpus_retriever() -> HostedCorpusRetriever:
    global _hosted_retriever
    if _hosted_retriever is None:
        _hosted_retriever = HostedCorpusRetriever(create_hosted_corpus_provider())
    return _hosted_retriever


async def close_hosted_corpus_client() -> None:
    global _hosted_retriever
    if _hosted_retriever is not None:
        try:
            await _hosted_retriever.provider.aclose()
        except Exception:  # noqa: BLE001 - best-effort shutdown
            pass
    _hosted_retriever = None


def reset_hosted_corpus_retriever(
    retriever: Optional[HostedCorpusRetriever] = None,
) -> None:
    """Test/runtime helper to replace the process singleton."""
    global _hosted_retriever
    _hosted_retriever = retriever
