"""child_windows.py
------------------
Generic child-window selection helpers (no Qdrant / network dependencies).

Keeps the ranking and score-ratio policy testable in isolation from the
Turath retrieval implementation.
"""

from typing import Any, Dict, List, Optional


def _candidate_score(candidate: Dict[str, Any]) -> Optional[float]:
    raw = candidate.get("rrf_score")
    if raw is None:
        raw = candidate.get("score")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _candidate_key(candidate: Dict[str, Any]) -> str:
    chunk_id = candidate.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return "|".join(
        str(candidate.get(k, ""))
        for k in ("parent_id", "child_index", "child_start_page", "start_page")
    )


def select_best_windows(
    candidates: List[Dict[str, Any]],
    top_n: int = 6,
    score_ratio: float = 0.7,
) -> List[Dict[str, Any]]:
    """Selects the best child chunks using top-N + relative score threshold.

    - Deduplicates by ``chunk_id`` keeping the highest score.
    - Sorts descending by ``rrf_score`` (or raw ``score`` when RRF is absent).
    - Keeps at most ``top_n`` candidates whose score is at least
      ``top_score * score_ratio`` (always keeps the best candidate).
    """
    if not candidates:
        return []

    limit = max(1, int(top_n))
    ratio = max(0.0, float(score_ratio))

    best_by_key: Dict[str, tuple[float, Dict[str, Any]]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        score = _candidate_score(candidate)
        if score is None:
            continue
        key = _candidate_key(candidate)
        if not key:
            continue
        current = best_by_key.get(key)
        if current is None or score > current[0]:
            best_by_key[key] = (score, candidate)

    if not best_by_key:
        return []

    ranked = sorted(best_by_key.values(), key=lambda pair: pair[0], reverse=True)
    top_score = ranked[0][0]
    threshold = top_score * ratio if top_score > 0 else top_score

    selected: List[Dict[str, Any]] = []
    for score, candidate in ranked[:limit]:
        if score >= threshold or (not selected and score == top_score):
            selected.append(candidate)
    if not selected:
        selected.append(ranked[0][1])
    return selected
