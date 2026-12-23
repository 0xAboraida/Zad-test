"""child_window_retriever.py
--------------------------
Turath coordinator for the child-window retrieval path (Phase 2).

Pipeline (single LLM generation afterwards, no second LLM pass):
1. Hybrid dense+sparse search across target collections (shared searcher).
2. RRF fusion across collections.
3. Select top-N child chunks with relative score threshold + dedupe.
4. Expand each selected child deterministically (Qdrant siblings, CDN fallback).
5. Build ``RetrievedWindow`` objects with exact page + snippet metadata.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.observability import flow
from services.ai_rag_engine.app.pipeline.retrieval.child_windows import (
    select_best_windows,
)
from services.ai_rag_engine.app.pipeline.retrieval.retrieved_window import (
    RetrievedWindow,
)
from ..config import turath_config
from ..reader_links import build_zad_reader_url
from ..ingestion.chunk_metadata import build_snippet, resolve_child_page_range
from ..ingestion.heading_slicer import TurathHeadingAnchorSlicer
from .collection_search import TurathCollectionSearcher
from .expansion_agent import ChildWindowExpansionAgent
from .neighbor_expander import TurathNeighborExpander
from .result_fusion import ResultFusion
from .stateless_parent_fetcher import TurathStatelessParentFetcher

logger = logging.getLogger(__name__)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_turath_window(
    center: Dict[str, Any],
    expansion: Dict[str, Any],
    fallback_domain: str = "",
    fallback_madhhab: str = "",
) -> RetrievedWindow:
    """Builds a ``RetrievedWindow`` from a centre child candidate + expansion."""
    meta_raw = center.get("metadata") or {}
    raw_content = center.get("fallback_content", "") or ""
    source_type = str(meta_raw.get("source_type") or center.get("source_type") or "book").strip().lower()
    is_external = source_type in ("article", "fatwa")

    fallback_start = _as_int(
        center.get("child_start_page") or center.get("start_page"),
        default=1,
    ) or 1
    fallback_end = _as_int(center.get("child_end_page"), default=fallback_start) or fallback_start
    markers = TurathHeadingAnchorSlicer.extract_page_numbers(raw_content)
    if markers:
        page_start, page_end = min(markers), max(markers)
    else:
        page_start, page_end = resolve_child_page_range(
            raw_content,
            fallback_start=fallback_start,
            fallback_end=max(fallback_start, fallback_end),
        )

    snippet = (center.get("snippet") or "").strip() or build_snippet(raw_content)
    book_id_raw = center.get("book_id") or meta_raw.get("book_id")
    book_id = _as_int(book_id_raw) if book_id_raw else None

    category = meta_raw.get("category") or meta_raw.get("domain") or ""
    madhhab = meta_raw.get("sub_category") or meta_raw.get("madhhab") or fallback_madhhab or ""
    external_url = (
        meta_raw.get("url")
        or meta_raw.get("source_url")
        or center.get("url")
        or ""
    )
    if is_external:
        source_url = external_url
        chapter_url = external_url
    else:
        source_url = build_zad_reader_url(book_id, page_start) if book_id else meta_raw.get("source_url", "")
        chapter_url = (
            build_zad_reader_url(book_id, fallback_start) if book_id else ""
        )
    window_text = expansion.get("text") or raw_content
    if is_external:
        # Articles/fatwas are not page-indexed; strip synthetic Turath page markers.
        window_text = TurathHeadingAnchorSlicer.PAGE_MARKER_REGEX.sub(" ", window_text)
        window_text = "\n".join(line.strip() for line in window_text.splitlines() if line.strip())
        citation_pages = []
    else:
        # The LLM reads the full window (centre child + expanded neighbours), so
        # every page marker present in that text is a valid citation target.
        # Restricting citations to the centre child alone rejected accurate
        # neighbour-page citations and stripped them from the answer.
        window_markers = TurathHeadingAnchorSlicer.extract_page_numbers(window_text)
        citation_pages = sorted(set(window_markers)) or sorted(set(markers))
    chunk_id = center.get("chunk_id", "") or ""
    expansion_ids = [str(cid) for cid in (expansion.get("chunk_ids") or []) if cid]

    metadata: Dict[str, Any] = {
        "book_title": meta_raw.get("book_title", ""),
        "author": meta_raw.get("author", ""),
        "author_death": meta_raw.get("author_death"),
        "category": category,
        "sub_category": meta_raw.get("sub_category") or madhhab,
        "madhhab": madhhab,
        "hierarchy": center.get("hierarchy") or [],
        "chapter_title": center.get("chapter_title", ""),
        "snippet": snippet,
        "source_url": source_url,
        "chapter_url": chapter_url,
        "domain": category or meta_raw.get("domain") or fallback_domain,
        "engine": "turath_child_windows",
        "retrieval_mode": "child_windows",
        "collection": center.get("collection", ""),
        "window_source": expansion.get("source", "center"),
        "window_chunk_ids": expansion_ids,
        "citation_pages": citation_pages,
        "dense_score": center.get("dense_score"),
        "sparse_score": center.get("sparse_score"),
        "collection_rrf_score": center.get("collection_rrf_score"),
        "rrf_score": center.get("rrf_score"),
        "expansion_direction": expansion.get("direction"),
        "expansion_steps": expansion.get("steps"),
        "expansion_reason": expansion.get("reason", ""),
    }
    if is_external:
        normalized_source_type = source_type if source_type in ("article", "fatwa") else "article"
        metadata.update({
            "source_type": normalized_source_type,
            "source": meta_raw.get("source") or center.get("source") or "",
            "url": source_url,
            "date": meta_raw.get("date") or center.get("date") or "",
            "tags": meta_raw.get("tags") or center.get("tags") or [],
        })
    else:
        metadata.update({
            "book_id": book_id,
            "start_page": page_start,
            "end_page": page_end,
            "page_id": page_start,
            "matched_page": page_start,
            "source_type": "book",
        })

    score = center.get("rrf_score")
    if score is None:
        score = center.get("score", 0.0)

    return RetrievedWindow(
        parent_id=str(center.get("parent_id", "") or ""),
        content=window_text,
        original_content=window_text,
        metadata=metadata,
        best_child_score=_as_float(score),
        triggered_by=[chunk_id] if chunk_id else [],
        chunk_id=chunk_id,
        page_start=page_start,
        page_end=page_end,
        snippet=snippet,
        neighbor_chunk_ids=[cid for cid in expansion_ids if cid != chunk_id],
    )


class TurathChildWindowRetriever:
    """Retrieves focused Turath child windows instead of full parent chapters."""

    def __init__(
        self,
        cluster_managers: Dict[str, Any],
        parent_fetcher: Optional[TurathStatelessParentFetcher] = None,
        searcher: Optional[TurathCollectionSearcher] = None,
        expander: Optional[TurathNeighborExpander] = None,
        expansion_agent: Optional[ChildWindowExpansionAgent] = None,
    ):
        self.cluster_managers = cluster_managers
        self.parent_fetcher = parent_fetcher or TurathStatelessParentFetcher()
        self.searcher = searcher or TurathCollectionSearcher(cluster_managers)
        self.expander = expander or TurathNeighborExpander(cluster_managers, self.parent_fetcher)
        self.expansion_agent = expansion_agent or ChildWindowExpansionAgent()

    async def retrieve(
        self,
        query: str,
        dense_query: List[float],
        sparse_query: Optional[Dict[str, float]] = None,
        target_cluster: Optional[str] = None,
        target_collection: Optional[str] = None,
        book_id: Optional[int] = None,
        book_title: Optional[Any] = None,
        author: Optional[Any] = None,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
        source_scope: Optional[str] = None,
    ) -> List[RetrievedWindow]:
        """Returns selected child windows (possibly empty, never raises on empty)."""
        t0 = time.time()

        top_n = max(1, _as_int(settings.CHILD_WINDOW_TOP_N, 6))
        candidates_limit = max(top_n, _as_int(settings.CHILD_WINDOW_CANDIDATES, 24))
        score_ratio = _as_float(settings.CHILD_WINDOW_SCORE_RATIO, 0.7)

        collections = self.searcher.resolve_target_collections(
            domain=domain,
            madhhab=madhhab,
            target_cluster=target_cluster,
            target_collection=target_collection,
            source_scope=source_scope,
        )
        if not collections:
            flow.note("no target Qdrant collections resolved for this domain/scope")
            return []
        flow.line(
            "child search   : collections="
            + ", ".join(str(c).split("/")[-1][:28] for c in collections[:6])
            + (f" (+{len(collections) - 6})" if len(collections) > 6 else "")
        )

        candidate_lists = await self.searcher.search_collections(
            collections=collections,
            dense_query=dense_query,
            sparse_query=sparse_query,
            top_k=candidates_limit,
            book_id=book_id,
            author=author,
            book_title=book_title,
            domain=domain,
            madhhab=madhhab,
        )
        fused = ResultFusion.rrf_merge(
            candidate_lists,
            k=turath_config.rrf_k,
            top_n=candidates_limit,
        )
        selected = select_best_windows(
            fused,
            top_n=top_n,
            score_ratio=score_ratio,
        )
        flow.line(
            f"child search   : per-collection={[len(lst) for lst in candidate_lists]} | "
            f"fused={len(fused)} | selected={len(selected)} (top_n={top_n}, score_ratio={score_ratio})"
        )
        if not selected:
            logger.info("[TurathChildWindowRetriever] No candidates for query=%r", query[:80])
            flow.note("no child candidates passed score threshold -> 0 windows for this query")
            return []

        # The semantic expansion agent is always the decision-maker for
        # keep/drop/prev/next/both. There is no automatic expansion path.
        max_rounds = max(1, _as_int(getattr(settings, "MAX_EXPANSION_STEPS", 4), 4))
        total_timeout = _as_float(
            getattr(settings, "EXPANSION_AGENT_TOTAL_TIMEOUT_SECONDS", 8.0), 8.0
        )
        agent_deadline = time.monotonic() + total_timeout if total_timeout > 0 else None
        expansions_by_id: Dict[str, Dict[str, Any]] = {}
        kept_centers: List[Dict[str, Any]] = list(selected)

        # Global set of chunk IDs already present in the retrieved/expanded pool
        # so expanding one chunk never duplicates a neighbor that is already retrieved.
        known_chunk_ids: set = {
            str(c.get("chunk_id")) for c in selected if c.get("chunk_id")
        }
        # Each centre maps to the ordered list of unique chunk dicts it owns.
        owned_chunks: Dict[str, List[Dict[str, Any]]] = {
            str(c.get("chunk_id")): [c] for c in selected if c.get("chunk_id")
        }
        reasons_by_id: Dict[str, str] = {}
        directions_by_id: Dict[str, str] = {}
        steps_taken_by_id: Dict[str, int] = {}

        # Track frontier items (chunk dict to evaluate, owning centre id) per round.
        frontier: List[tuple[Dict[str, Any], str]] = [
            (c, str(c.get("chunk_id"))) for c in selected if c.get("chunk_id")
        ]
        dropped_ids: set = set()

        for round_num in range(1, max_rounds + 1):
            if not frontier:
                break

            remaining_time: Optional[float] = None
            if agent_deadline is not None:
                remaining_time = agent_deadline - time.monotonic()
                if remaining_time <= 0:
                    logger.warning(
                        "[TurathChildWindowRetriever] Agent budget %.1fs exhausted before round=%d; keeping current centers",
                        total_timeout,
                        round_num,
                    )
                    break

            eval_chunks = [item[0] for item in frontier]
            remaining_budget = max_rounds - round_num + 1

            decision_map = await self.expansion_agent.decide_round(
                query=query,
                chunks=eval_chunks,
                round_num=round_num,
                max_steps_override=remaining_budget,
                timeout_override=remaining_time,
            )

            decision_counts: Dict[str, int] = {}
            for dec in decision_map.values():
                direction_key = str(dec.get("direction", "keep"))
                decision_counts[direction_key] = decision_counts.get(direction_key, 0) + 1
            fallback_flags = {
                str(dec.get("reason"))
                for dec in decision_map.values()
                if str(dec.get("reason", "")).startswith(("agent_unavailable", "missing_decision"))
            }
            flow.line(
                f"exp-agent r{round_num}   : evaluated={len(eval_chunks)} (frontier) | "
                f"decisions={decision_counts}"
                + (f" | degraded={sorted(fallback_flags)}" if fallback_flags else "")
            )
            if fallback_flags:
                flow.note(
                    f"expansion agent unavailable in round {round_num} -> keeping centre chunks without expansion"
                )

            if round_num == 1:
                for cid_key, dec in decision_map.items():
                    if dec.get("direction") == "drop":
                        dropped_ids.add(cid_key)
                # Safety guardrail: never drop every single chunk.
                if len(dropped_ids) >= len(selected) and selected:
                    dropped_ids.discard(str(selected[0].get("chunk_id")))

            expand_targets: List[tuple[Dict[str, Any], str, str, int]] = []
            for chunk_item, owner_id in frontier:
                cid_key = str(chunk_item.get("chunk_id") or "")
                if owner_id in dropped_ids or cid_key in dropped_ids:
                    continue
                dec = decision_map.get(cid_key) or {
                    "direction": "keep",
                    "steps": 0,
                    "reason": "",
                }
                direction = str(dec.get("direction", "keep"))
                steps = int(dec.get("steps", 0))
                if dec.get("reason"):
                    reasons_by_id[owner_id] = dec["reason"]
                if direction in ("prev", "next", "both") and steps > 0:
                    directions_by_id[owner_id] = direction
                    expand_targets.append((chunk_item, owner_id, direction, steps))
                elif owner_id not in directions_by_id:
                    directions_by_id[owner_id] = "keep"

            if not expand_targets:
                break

            round_results = await asyncio.gather(
                *(
                    self.expander.expand(chunk_item, neighbors=steps, direction=direction)
                    for chunk_item, _, direction, steps in expand_targets
                ),
                return_exceptions=True,
            )

            next_frontier: List[tuple[Dict[str, Any], str]] = []
            round_fetched = 0
            round_new = 0
            round_already_known = 0
            round_no_chunks: List[str] = []
            for (chunk_item, owner_id, direction, _), res in zip(expand_targets, round_results):
                target_id = str(chunk_item.get("chunk_id") or "")
                if isinstance(res, Exception) or not isinstance(res, dict):
                    logger.warning(
                        "[TurathChildWindowRetriever] Expansion failed for %s: %s",
                        chunk_item.get("chunk_id"),
                        res,
                    )
                    round_no_chunks.append(f"{target_id}:error")
                    continue
                fetched_chunks = res.get("chunks") or []
                round_fetched += len(fetched_chunks)
                if not fetched_chunks:
                    # CDN fallback (no individual chunk dicts): keep text only on round 1.
                    if round_num == 1 and res.get("source") == "cdn":
                        expansions_by_id[owner_id] = res
                    round_no_chunks.append(
                        f"{target_id}:{direction}{'-cdn' if res.get('source') == 'cdn' else '-no-siblings'}"
                    )
                    continue

                new_edges: List[Dict[str, Any]] = []
                for fc in fetched_chunks:
                    fc_id = str(fc.get("chunk_id") or "")
                    if not fc_id or fc_id in known_chunk_ids:
                        round_already_known += 1
                        continue
                    known_chunk_ids.add(fc_id)
                    owned_chunks.setdefault(owner_id, []).append(fc)
                    new_edges.append(fc)
                    steps_taken_by_id[owner_id] = steps_taken_by_id.get(owner_id, 0) + 1
                round_new += len(new_edges)
                if not new_edges:
                    round_no_chunks.append(f"{target_id}:{direction}-all-known")

                # Boundary-only next round: only inspect the newly fetched outer edges.
                if new_edges and round_num < max_rounds:
                    new_edges.sort(key=lambda x: _as_int(x.get("child_index"), 0))
                    if direction == "prev":
                        next_frontier.append((new_edges[0], owner_id))
                    elif direction == "next":
                        next_frontier.append((new_edges[-1], owner_id))
                    else:
                        next_frontier.append((new_edges[0], owner_id))
                        if len(new_edges) > 1:
                            next_frontier.append((new_edges[-1], owner_id))

            flow.line(
                f"exp-agent r{round_num}   : targets={len(expand_targets)} | fetched={round_fetched} "
                f"| new={round_new} | already-known={round_already_known} "
                f"| new edge chunks={len(next_frontier)} "
                f"| owned chunks={sum(len(v) for v in owned_chunks.values())}"
            )
            if round_num < max_rounds and not next_frontier:
                detail = ", ".join(round_no_chunks[:6]) or "-"
                flow.note(
                    f"round {round_num} produced 0 new edge chunks -> stop expanding "
                    f"(no unvisited boundary; fetched={round_fetched}, new={round_new}; {detail})"
                )
                logger.info(
                    "[TurathChildWindowRetriever] round=%d stopped: no new edges "
                    "fetched=%d new=%d already_known=%d targets=%s",
                    round_num,
                    round_fetched,
                    round_new,
                    round_already_known,
                    round_no_chunks,
                )
            frontier = next_frontier

        kept_centers = [c for c in selected if str(c.get("chunk_id")) not in dropped_ids]
        for center_item in kept_centers:
            owner_id = str(center_item.get("chunk_id") or "")
            if owner_id in expansions_by_id:
                exp = expansions_by_id[owner_id]
            else:
                merged_list = owned_chunks.get(owner_id) or [center_item]
                merged_list.sort(key=lambda x: _as_int(x.get("child_index"), 0))
                parts: List[str] = []
                chunk_ids: List[str] = []
                pages: List[int] = []
                for mc in merged_list:
                    mp, _ = TurathNeighborExpander._center_pages(mc)
                    txt = TurathNeighborExpander._ensure_page_marker(
                        mc.get("fallback_content", "") or "",
                        mp,
                    )
                    if txt.strip():
                        parts.append(txt)
                    if mc.get("chunk_id"):
                        chunk_ids.append(str(mc["chunk_id"]))
                    if mp not in pages:
                        pages.append(mp)
                exp = {
                    "source": "qdrant" if len(merged_list) > 1 else "center",
                    "text": "\n\n".join(parts),
                    "chunk_ids": chunk_ids,
                    "pages": sorted(pages),
                }
            exp["direction"] = directions_by_id.get(owner_id, "keep")
            exp["steps"] = steps_taken_by_id.get(owner_id, 0)
            exp["reason"] = reasons_by_id.get(owner_id, "")
            expansions_by_id[owner_id] = exp

        expansions = [expansions_by_id[str(c.get("chunk_id") or "")] for c in kept_centers]

        windows: List[RetrievedWindow] = []
        seen_chunk_ids: set = set()
        for center, expansion in zip(kept_centers, expansions):
            if isinstance(expansion, Exception):
                logger.warning(
                    "[TurathChildWindowRetriever] Expansion failed for %s: %s",
                    center.get("chunk_id"),
                    expansion,
                )
                expansion = TurathNeighborExpander._center_fallback(center)
            window = build_turath_window(
                center=center,
                expansion=expansion,
                fallback_domain=domain or "",
                fallback_madhhab=madhhab or "",
            )
            if window.chunk_id and window.chunk_id in seen_chunk_ids:
                continue
            if window.chunk_id:
                seen_chunk_ids.add(window.chunk_id)
            windows.append(window)

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        flow.line(
            f"child result   : kept_centers={len(kept_centers)} (dropped={len(selected) - len(kept_centers)}) "
            f"| windows={len(windows)} | latency={elapsed_ms:.1f}ms"
        )
        logger.info(
            "[TurathChildWindowRetriever] query=%r | collections=%d fused=%d selected=%d windows=%d latency=%.1fms",
            query[:60],
            len(collections),
            len(fused),
            len(selected),
            len(windows),
            elapsed_ms,
        )
        return windows
