"""eval_retrieval.py
-------------------
Phase 3 evaluation harness: compares Turath retrieval modes without calling the LLM.

Metrics (computed from the retrieval stage only):
- Page Hit@1 / Page Hit@3 (reference book + reference page matched by retrieved source)
- MRR@10 (first matching source rank)
- Citation page precision@3 (share of top-3 citations from the reference book
  that point to a reference page)
- Latency p50 / p95 (ms)
- Average estimated context tokens (chars / 4)

Usage (from the zad-rag repository root):
    python -m services.ai_rag_engine.app.scripts.eval_retrieval --validate-only
    python -m services.ai_rag_engine.app.scripts.eval_retrieval --modes parent,child_windows
    python -m services.ai_rag_engine.app.scripts.eval_retrieval --modes parent,child_windows --limit 10

The dataset lives at ``docs/eval/rag_eval_questions.json``. Questions only count
toward accuracy metrics when annotated with reference book/page; latency and
context-size metrics are still computed for every executed question.
"""

import argparse
import asyncio
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATASET = REPO_ROOT / "docs" / "eval" / "rag_eval_questions.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "eval" / "latest_report.json"

_TASHKEEL_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED\u0640]")
_NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_arabic(text: Any) -> str:
    """Lightweight Arabic normalization for reference book title comparison."""
    if text is None:
        return ""
    value = str(text)
    value = _TASHKEEL_RE.sub("", value)
    value = re.sub(r"[إأآٱ]", "ا", value)
    value = value.replace("ى", "ي").replace("ة", "ه")
    value = _NON_WORD_RE.sub(" ", value)
    return _MULTI_SPACE_RE.sub(" ", value).strip().lower()


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def has_reference(item: Dict[str, Any]) -> bool:
    pages = item.get("reference_pages") or []
    has_book = item.get("reference_book_id") not in (None, "", 0) or bool(
        str(item.get("reference_book_title") or "").strip()
    )
    return bool(pages) and has_book


def is_annotated(item: Dict[str, Any]) -> bool:
    if not item.get("annotated"):
        return False
    return has_reference(item)


def validate_dataset(dataset: Dict[str, Any]) -> List[str]:
    """Returns a list of validation error strings (empty means valid)."""
    errors: List[str] = []
    if not isinstance(dataset, dict):
        return ["Dataset root must be a JSON object."]
    questions = dataset.get("questions")
    if not isinstance(questions, list) or not questions:
        return ["Dataset must contain a non-empty 'questions' list."]

    seen_ids = set()
    for idx, item in enumerate(questions):
        prefix = f"questions[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix}: must be an object.")
            continue
        qid = item.get("id")
        if not qid or not isinstance(qid, str):
            errors.append(f"{prefix}: missing string 'id'.")
        elif qid in seen_ids:
            errors.append(f"{prefix}: duplicate id '{qid}'.")
        else:
            seen_ids.add(qid)
        if not str(item.get("query") or "").strip():
            errors.append(f"{prefix}: missing 'query'.")
        pages = item.get("reference_pages", [])
        if pages is not None and not isinstance(pages, list):
            errors.append(f"{prefix}: 'reference_pages' must be a list.")
        elif pages:
            for page in pages:
                if _as_int(page) is None or _as_int(page) <= 0:
                    errors.append(f"{prefix}: invalid page value {page!r}.")
        if item.get("annotated") and not has_reference(item):
            errors.append(
                f"{prefix}: marked annotated but missing reference_book_id/title or reference_pages."
            )
    return errors


def retrieved_to_units(parents: Iterable[Any]) -> List[Dict[str, Any]]:
    """Converts RetrievedParent / RetrievedWindow-like objects into eval units."""
    units: List[Dict[str, Any]] = []
    for parent in parents or []:
        meta = getattr(parent, "metadata", None) or {}
        content = getattr(parent, "content", "") or ""
        page_id = _as_int(meta.get("page_id") or meta.get("matched_page") or meta.get("start_page"))
        start_page = _as_int(meta.get("start_page") or page_id)
        end_page = _as_int(meta.get("end_page") or start_page)
        engine = str(meta.get("engine") or "")
        units.append(
            {
                "parent_id": getattr(parent, "parent_id", ""),
                "chunk_id": getattr(parent, "chunk_id", "") or meta.get("chunk_id") or "",
                "book_id": _as_int(meta.get("book_id")),
                "book_title": meta.get("book_title", ""),
                "page_id": page_id,
                "start_page": start_page,
                "end_page": end_page,
                "engine": engine,
                "retrieval_mode": meta.get("retrieval_mode", ""),
                "source_type": meta.get("source_type", ""),
                "snippet": meta.get("snippet") or getattr(parent, "snippet", ""),
                "content_chars": len(content),
                "content_tokens_est": estimate_tokens(content),
            }
        )
    return units


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _book_matches(unit: Dict[str, Any], item: Dict[str, Any]) -> bool:
    ref_id = _as_int(item.get("reference_book_id"))
    if ref_id is not None:
        return _as_int(unit.get("book_id")) == ref_id
    ref_title = normalize_arabic(item.get("reference_book_title") or "")
    if not ref_title:
        return False
    unit_title = normalize_arabic(unit.get("book_title") or "")
    if not unit_title:
        return False
    return unit_title == ref_title or ref_title in unit_title or unit_title in ref_title


def _unit_pages(unit: Dict[str, Any]) -> set:
    pages = set()
    page_id = _as_int(unit.get("page_id"))
    if page_id:
        pages.add(page_id)
    engine = str(unit.get("engine") or "")
    mode = str(unit.get("retrieval_mode") or "")
    if "child_window" in engine or mode == "child_windows":
        start = _as_int(unit.get("start_page"))
        end = _as_int(unit.get("end_page"))
        if start and end and end >= start:
            pages.update(range(start, end + 1))
    return pages


def unit_matches_reference(
    unit: Dict[str, Any],
    item: Dict[str, Any],
    page_tolerance: int = 0,
) -> bool:
    if not _book_matches(unit, item):
        return False
    ref_pages = [_as_int(p) for p in (item.get("reference_pages") or [])]
    ref_pages = [p for p in ref_pages if p is not None]
    if not ref_pages:
        return False
    unit_pages = _unit_pages(unit)
    if not unit_pages:
        return False
    tol = max(0, int(page_tolerance or 0))
    for ref_page in ref_pages:
        if any(abs(page - ref_page) <= tol for page in unit_pages):
            return True
    return False


def percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (len(ordered) - 1) * (max(0.0, min(100.0, p)) / 100.0)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        value = ordered[lower]
    else:
        fraction = rank - lower
        value = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    return round(float(value), 2)


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def evaluate_records(
    records: List[Dict[str, Any]],
    dataset: Dict[str, Any],
    top_k: int = 3,
    page_tolerance: Optional[int] = None,
) -> Dict[str, Any]:
    """Computes aggregate + per-question metrics for one retrieval mode."""
    questions = {item.get("id"): item for item in dataset.get("questions", [])}
    tol = (
        int(page_tolerance)
        if page_tolerance is not None
        else int(dataset.get("page_tolerance", 0) or 0)
    )

    latencies: List[float] = []
    context_tokens: List[float] = []
    candidate_counts: List[float] = []
    hit1: List[float] = []
    hitk: List[float] = []
    mrr: List[float] = []
    precision: List[float] = []
    per_question: List[Dict[str, Any]] = []
    top_k = max(1, int(top_k))

    for record in records:
        qid = record.get("id")
        item = questions.get(qid, {})
        units = record.get("units") or []
        latency = _as_float(record.get("latency_ms"), 0.0)
        tokens = _as_float(record.get("context_tokens_est"), 0.0)
        latencies.append(latency)
        context_tokens.append(tokens)
        candidate_counts.append(float(len(units)))

        annotated = is_annotated(item)
        matches = [unit_matches_reference(unit, item, tol) for unit in units] if annotated else []
        first_match_rank = next((i + 1 for i, ok in enumerate(matches) if ok), None)
        p1 = 1.0 if annotated and matches and matches[0] else 0.0
        pk = 1.0 if annotated and any(matches[:top_k]) else 0.0

        top_units = units[:top_k]
        if annotated:
            hit1.append(p1)
            hitk.append(pk)
            mrr.append(1.0 / first_match_rank if first_match_rank else 0.0)
            book_units = [u for u in top_units if _book_matches(u, item)]
            if book_units:
                correct = sum(1 for u in book_units if unit_matches_reference(u, item, tol))
                precision.append(correct / len(book_units))
            else:
                precision.append(0.0)

        per_question.append(
            {
                "id": qid,
                "query": item.get("query", record.get("query", "")),
                "annotated": annotated,
                "engine_used": record.get("engine_used"),
                "mode_used": record.get("mode_used"),
                "latency_ms": round(latency, 2),
                "context_tokens_est": int(tokens),
                "candidates_count": len(units),
                "page_hit@1": int(p1) if annotated else None,
                f"page_hit@{top_k}": int(pk) if annotated else None,
                "first_match_rank": first_match_rank,
                "top_book_ids": [u.get("book_id") for u in top_units],
                "top_pages": [u.get("page_id") for u in top_units],
            }
        )

    return {
        "questions_run": len(records),
        "annotated_questions": len(hit1),
        "top_k": top_k,
        "page_tolerance": tol,
        "page_hit@1": _mean(hit1),
        f"page_hit@{top_k}": _mean(hitk),
        "mrr@10": _mean(mrr),
        f"citation_page_precision@{top_k}": _mean(precision),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "mean_latency_ms": _mean(latencies),
        "avg_context_tokens_est": _mean(context_tokens),
        "avg_candidates": _mean(candidate_counts),
        "per_question": per_question,
    }


def compare_modes(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Compares baseline (parent) vs candidate (child_windows) summaries."""
    base_p1 = baseline.get("page_hit@1")
    cand_p1 = candidate.get("page_hit@1")
    base_p95 = baseline.get("latency_p95_ms")
    cand_p95 = candidate.get("latency_p95_ms")

    page_hit_ok = (
        base_p1 is not None and cand_p1 is not None and cand_p1 >= base_p1
    )
    latency_ok = (
        base_p95 is not None
        and cand_p95 is not None
        and cand_p95 <= base_p95 * 1.30 + 1e-9
    )
    latency_delta_pct = None
    if base_p95 and cand_p95 is not None:
        latency_delta_pct = round(((cand_p95 - base_p95) / base_p95) * 100.0, 2)

    return {
        "page_hit@1_delta": (
            round(cand_p1 - base_p1, 4) if base_p1 is not None and cand_p1 is not None else None
        ),
        "latency_p95_delta_pct": latency_delta_pct,
        "page_hit_acceptance": bool(page_hit_ok),
        "latency_acceptance": bool(latency_ok),
        "go_candidate": bool(page_hit_ok and latency_ok),
    }


async def run_mode(
    dataset: Dict[str, Any],
    mode: str,
    engine: str = "turath",
    limit: Optional[int] = None,
    ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Runs retrieval-only evaluation for one mode against the local RAG app."""
    from services.ai_rag_engine.app.pipeline.orchestrator import orchestrator

    questions = list(dataset.get("questions", []))
    if ids:
        wanted = set(ids)
        questions = [q for q in questions if q.get("id") in wanted]
    if limit:
        questions = questions[: max(0, int(limit))]

    records: List[Dict[str, Any]] = []
    for item in questions:
        query = str(item.get("query") or "").strip()
        if not query:
            continue
        t0 = time.perf_counter()
        try:
            parents, engine_used, mode_used = await orchestrator._run_retrieval_by_mode(
                search_queries=[query],
                domain=str(item.get("domain") or ""),
                global_madhhab=item.get("madhhab") or None,
                multi_filters=[{}],
                preferred_engine=engine,
                retrieval_mode=mode,
            )
            error = None
            units = retrieved_to_units(parents)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            engine_used = None
            mode_used = None
            units = []
        latency_ms = (time.perf_counter() - t0) * 1000.0
        context_tokens = sum(u.get("content_tokens_est", 0) for u in units)
        records.append(
            {
                "id": item.get("id"),
                "query": query,
                "units": units,
                "latency_ms": latency_ms,
                "context_tokens_est": context_tokens,
                "engine_used": engine_used,
                "mode_used": mode_used,
                "error": error,
            }
        )

    metrics = evaluate_records(records, dataset)
    return {
        "requested_mode": mode,
        "requested_engine": engine,
        "metrics": metrics,
        "errors": [
            {"id": r["id"], "error": r["error"]} for r in records if r.get("error")
        ],
        "records": [
            {
                "id": r["id"],
                "engine_used": r.get("engine_used"),
                "mode_used": r.get("mode_used"),
                "latency_ms": round(r["latency_ms"], 2),
                "context_tokens_est": r["context_tokens_est"],
                "error": r.get("error"),
                "units": r["units"],
            }
            for r in records
        ],
    }


def print_summary(report: Dict[str, Any]) -> None:
    print("\n=== RAG Retrieval Evaluation Summary ===")
    for mode, result in report.get("modes", {}).items():
        m = result.get("metrics", {})
        print(
            f"\n[{mode}] engine={result.get('requested_engine')} "
            f"questions={m.get('questions_run')} annotated={m.get('annotated_questions')} "
            f"errors={len(result.get('errors', []))}"
        )
        top_k = m.get("top_k", 3)
        print(
            f"  page_hit@1={m.get('page_hit@1')} "
            f"page_hit@{top_k}={m.get(f'page_hit@{top_k}')} "
            f"mrr@10={m.get('mrr@10')} "
            f"citation_page_precision@{top_k}={m.get(f'citation_page_precision@{top_k}')}"
        )
        print(
            f"  latency p50={m.get('latency_p50_ms')}ms "
            f"p95={m.get('latency_p95_ms')}ms "
            f"avg_context_tokens_est={m.get('avg_context_tokens_est')}"
        )
    comparison = report.get("comparison")
    if comparison:
        print("\n=== Baseline (parent) vs child_windows ===")
        print(json.dumps(comparison, ensure_ascii=False, indent=2))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Turath RAG retrieval modes.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--modes", default="parent,child_windows")
    parser.add_argument("--engine", default="turath")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", default="", help="Comma-separated question ids.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-unannotated", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.dataset.exists():
        print(f"Dataset not found: {args.dataset}")
        return 2
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    errors = validate_dataset(dataset)
    if errors:
        print("Dataset validation failed:")
        for error in errors[:30]:
            print(f" - {error}")
        return 2

    questions = dataset.get("questions", [])
    annotated = sum(1 for q in questions if is_annotated(q))
    print(f"Dataset OK: {len(questions)} questions, {annotated} annotated.")
    if args.validate_only:
        return 0
    if annotated == 0 and not args.allow_unannotated:
        print(
            "No annotated reference questions found. Fill reference_book_id/reference_book_title "
            "and reference_pages, set annotated=true, or pass --allow-unannotated for latency-only runs."
        )
        return 2

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    ids = [i.strip() for i in args.ids.split(",") if i.strip()] or None
    report: Dict[str, Any] = {
        "dataset": str(args.dataset),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine": args.engine,
        "modes": {},
    }
    for mode in modes:
        result = asyncio.run(
            run_mode(
                dataset=dataset,
                mode=mode,
                engine=args.engine,
                limit=args.limit,
                ids=ids,
            )
        )
        report["modes"][mode] = result

    if "parent" in report["modes"] and "child_windows" in report["modes"]:
        report["comparison"] = compare_modes(
            report["modes"]["parent"]["metrics"],
            report["modes"]["child_windows"]["metrics"],
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_summary(report)
    print(f"\nReport saved to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
