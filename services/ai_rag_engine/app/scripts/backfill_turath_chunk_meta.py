"""backfill_turath_chunk_meta.py
------------------------------
Additive backfill for Turath child chunks ingested before Phase 1.

For every point that has ``content`` but lacks ``child_start_page``, this script recomputes:
    - child_start_page / child_end_page from the embedded [ص: N] markers
    - metadata.source_url (when missing)

It never touches existing legacy fields (start_page, end_page, content, embeddings).
Old code ignores the new fields, so the script is safe to run incrementally.

Usage (from the zad-rag repository root):
    python -m services.ai_rag_engine.app.scripts.backfill_turath_chunk_meta --dry-run
    python -m services.ai_rag_engine.app.scripts.backfill_turath_chunk_meta --collection c1_zad_fiqh_hanbali_1
    python -m services.ai_rag_engine.app.scripts.backfill_turath_chunk_meta --book-id 1234 --force
"""

import argparse
import logging
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client.http import models

from services.ai_rag_engine.app.turath_rag.ingestion.chunk_metadata import (
    resolve_child_page_range,
)
from services.ai_rag_engine.app.turath_rag.storage.cluster_registry import (
    TurathClusterRegistry,
)
from services.ai_rag_engine.app.turath_rag.reader_links import build_zad_reader_url

logger = logging.getLogger(__name__)

SCROLL_BATCH_SIZE = 256
UPDATE_BATCH_SIZE = 64


def build_updated_payload(
    payload: Dict[str, Any],
    force: bool = False,
    refresh_source_url: bool = False,
) -> Optional[Dict[str, Any]]:
    """Returns only fields that must be updated, or None if the point is complete."""
    metadata = payload.get("metadata") or {}
    if (
        not force
        and not refresh_source_url
        and payload.get("child_start_page")
        and metadata.get("source_url")
        and "app.turath.io/book/" not in str(metadata.get("source_url"))
    ):
        return None

    content = payload.get("content") or payload.get("clean_content") or ""
    if not str(content).strip():
        return None

    start_page = int(payload.get("start_page") or 1)
    end_page = int(payload.get("end_page") or start_page)
    child_start_page, child_end_page = resolve_child_page_range(
        content, fallback_start=start_page, fallback_end=end_page
    )
    payload_updates: Dict[str, Any] = {}
    if force or not payload.get("child_start_page"):
        payload_updates.update({
            "child_start_page": child_start_page,
            "child_end_page": child_end_page,
        })

    book_id = payload.get("book_id") or (payload.get("metadata") or {}).get("book_id")
    metadata = dict(payload.get("metadata") or {})
    for legacy_key in ("book_id", "madhhab", "chapter_url", "snippet"):
        metadata.pop(legacy_key, None)
    metadata_updates = {}
    if book_id and (
        force
        or refresh_source_url
        or not metadata.get("source_url")
        or "app.turath.io/book/" in str(metadata.get("source_url"))
    ):
        metadata_updates["source_url"] = build_zad_reader_url(
            book_id,
            payload_updates.get("child_start_page", payload.get("child_start_page") or start_page),
        )
    if metadata_updates:
        metadata.update(metadata_updates)
        payload_updates["metadata"] = metadata

    return payload_updates or None


def _target_collections(
    registry: TurathClusterRegistry,
    collection_filter: Optional[str],
) -> List[Tuple[str, str, Any]]:
    """Returns ``(cluster_id, collection_name, manager)`` tuples to backfill."""
    targets: List[Tuple[str, str, Any]] = []
    for cluster_id, manager in registry.get_all_managers().items():
        if not manager or not manager.client:
            continue
        try:
            collections = manager.client.get_collections().collections
        except Exception as exc:
            logger.warning("Could not list collections on %s: %s", cluster_id, exc)
            continue
        for col in collections:
            if collection_filter and col.name != collection_filter:
                continue
            targets.append((cluster_id, col.name, manager))
    return targets


def backfill_collection(
    cluster_id: str,
    collection_name: str,
    manager: Any,
    book_id: Optional[int] = None,
    force: bool = False,
    refresh_source_url: bool = False,
    dry_run: bool = False,
    cleanup_legacy_fields: bool = False,
) -> Dict[str, int]:
    client = manager.client
    stats = {"scanned": 0, "updated": 0, "skipped": 0, "failed": 0}
    offset = None

    scroll_filter = None
    if book_id is not None:
        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="book_id", match=models.MatchValue(value=book_id)
                )
            ]
        )

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=SCROLL_BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break

        batch_updates: List[Any] = []
        for point in points:
            stats["scanned"] += 1
            point_payload = point.payload or {}
            # The cleanup flag is intentionally payload-only: do not recompute or
            # otherwise alter page metadata while removing legacy duplicate keys.
            updates = (
                None
                if cleanup_legacy_fields
                else build_updated_payload(
                    point_payload,
                    force=force,
                    refresh_source_url=refresh_source_url,
                )
            )
            metadata = point_payload.get("metadata") or {}
            has_legacy_fields = any((
                "snippet" in point_payload or "snippet" in metadata,
                "book_id" in metadata,
                "madhhab" in metadata,
                "chapter_url" in metadata,
                ("author_death" in metadata and metadata.get("author_death") is None),
            ))
            should_cleanup = cleanup_legacy_fields and has_legacy_fields
            cleanup_keys = [
                "snippet",
                "metadata.snippet",
                "metadata.book_id",
                "metadata.madhhab",
                "metadata.chapter_url",
            ]
            if metadata.get("author_death", ...) is None:
                cleanup_keys.append("metadata.author_death")
            if not updates and not should_cleanup:
                stats["skipped"] += 1
                continue
            if dry_run:
                stats["updated"] += 1
                continue
            if should_cleanup:
                batch_updates.append(
                    models.DeletePayloadOperation(
                        delete_payload=models.DeletePayload(
                            keys=cleanup_keys,
                            points=[point.id],
                        )
                    )
                )
            if updates:
                batch_updates.append(
                    models.SetPayloadOperation(
                        set_payload=models.SetPayload(
                            payload=updates,
                            points=[point.id],
                        )
                    )
                )

        if batch_updates:
            try:
                for i in range(0, len(batch_updates), UPDATE_BATCH_SIZE):
                    chunk = batch_updates[i: i + UPDATE_BATCH_SIZE]
                    client.batch_update_points(
                        collection_name=collection_name,
                        update_operations=chunk,
                        wait=False,
                    )
                    stats["updated"] += len(chunk)
            except Exception as exc:
                stats["failed"] += len(batch_updates)
                logger.error(
                    "Failed updating batch in %s/%s: %s",
                    cluster_id,
                    collection_name,
                    exc,
                )

        if next_offset is None:
            break
        offset = next_offset

    logger.info(
        "[Backfill] %s/%s | scanned=%s updated=%s skipped=%s failed=%s",
        cluster_id,
        collection_name,
        stats["scanned"],
        stats["updated"],
        stats["skipped"],
        stats["failed"],
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Turath chunk page metadata.")
    parser.add_argument("--collection", default=None, help="Limit to one collection name.")
    parser.add_argument("--book-id", type=int, default=None, help="Limit to one book id.")
    parser.add_argument("--force", action="store_true", help="Recompute existing fields too.")
    parser.add_argument(
        "--refresh-source-url",
        action="store_true",
        help="Update book chunk links to the Zad in-app reader without recomputing page ranges.",
    )
    parser.add_argument(
        "--cleanup-legacy-fields",
        action="store_true",
        help="Remove stored snippet and duplicate metadata aliases from matching Turath points.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Count changes without writing.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    registry = TurathClusterRegistry()
    targets = _target_collections(registry, args.collection)
    if not targets:
        logger.warning("No matching collections found across registered clusters.")
        return

    totals = {"scanned": 0, "updated": 0, "skipped": 0, "failed": 0}
    for cluster_id, collection_name, manager in targets:
        # Skip non-Turath collections without chunk payloads.
        try:
            sample, _ = manager.client.scroll(
                collection_name=collection_name,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            if sample and "content" not in (sample[0].payload or {}):
                continue
        except Exception:
            continue

        stats = backfill_collection(
            cluster_id=cluster_id,
            collection_name=collection_name,
            manager=manager,
            book_id=args.book_id,
            force=args.force,
            refresh_source_url=args.refresh_source_url,
            dry_run=args.dry_run,
            cleanup_legacy_fields=args.cleanup_legacy_fields,
        )
        for key in totals:
            totals[key] += stats[key]

    logger.info("[Backfill] TOTAL %s", totals)


if __name__ == "__main__":
    main()
