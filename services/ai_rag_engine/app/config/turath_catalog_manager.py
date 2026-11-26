"""
turath_catalog_manager.py
--------------------------
Centralized Catalog Manager for Turath Books and Authors stored in Qdrant clusters.
Ensures ONLY books and authors actually ingested into Qdrant are used for LLM filter choices.
Supports:
1. Persistent JSON catalog (turath_catalog.json).
2. Live sync from Qdrant cluster points payload.
3. Manual addition and removal via Admin Dashboard.
4. Domain-scoped book and author lookups.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

CATALOG_FILE = Path(__file__).resolve().parent / "turath_catalog.json"


class TurathCatalogManager:
    """Manages the catalog of books currently present in Qdrant for Turath RAG."""

    def __init__(self):
        self._catalog: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if CATALOG_FILE.exists():
            try:
                with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                    self._catalog = json.load(f)
                return
            except Exception as e:
                logger.error(f"[TurathCatalogManager] Failed to read {CATALOG_FILE}: {e}")
        self._catalog = []

    def _save(self):
        try:
            with open(CATALOG_FILE, "w", encoding="utf-8") as f:
                json.dump(self._catalog, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"[TurathCatalogManager] Failed to save {CATALOG_FILE}: {e}")

    def get_all_books(self) -> List[Dict[str, Any]]:
        self._load()
        return self._catalog

    def get_books_by_domain(self, domain: str) -> List[str]:
        self._load()
        cleaned_domain = domain.strip()
        matched = []
        for b in self._catalog:
            b_domain = b.get("domain", "فقه")
            if not b_domain or b_domain == cleaned_domain or cleaned_domain in b_domain:
                if b.get("title") and b["title"] not in matched:
                    matched.append(b["title"])
        return matched

    def get_authors_by_domain(self, domain: str) -> List[str]:
        self._load()
        cleaned_domain = domain.strip()
        matched = []
        for b in self._catalog:
            b_domain = b.get("domain", "فقه")
            if not b_domain or b_domain == cleaned_domain or cleaned_domain in b_domain:
                if b.get("author") and b["author"] not in matched:
                    matched.append(b["author"])
        return matched

    def add_book(
        self,
        title: str,
        author: Optional[str] = None,
        domain: str = "فقه",
        madhhab: Optional[str] = None,
        collection: Optional[str] = None,
        aliases: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        self._load()
        title_clean = title.strip()
        # Check if already exists
        for b in self._catalog:
            if b.get("title", "").strip().lower() == title_clean.lower():
                # Update existing
                if author:
                    b["author"] = author.strip()
                if domain:
                    b["domain"] = domain.strip()
                if madhhab:
                    b["madhhab"] = madhhab.strip()
                if collection:
                    b["collection"] = collection.strip()
                if aliases:
                    existing_aliases = set(b.get("aliases", []))
                    existing_aliases.update([a.strip() for a in aliases if a.strip()])
                    b["aliases"] = list(existing_aliases)
                self._save()
                return b

        new_entry = {
            "title": title_clean,
            "author": (author or "مؤلف معتمد").strip(),
            "domain": (domain or "فقه").strip(),
            "madhhab": (madhhab or "عام").strip(),
            "collection": (collection or "c1_zad_fiqh_hanbali_1").strip(),
            "aliases": [a.strip() for a in (aliases or []) if a.strip()],
        }
        self._catalog.append(new_entry)
        self._save()
        logger.info(f"[TurathCatalogManager] Added/Updated book '{title_clean}' in Turath catalog.")
        return new_entry

    def delete_book(self, title: str) -> bool:
        self._load()
        initial_len = len(self._catalog)
        self._catalog = [
            b for b in self._catalog if b.get("title", "").strip().lower() != title.strip().lower()
        ]
        if len(self._catalog) < initial_len:
            self._save()
            logger.info(f"[TurathCatalogManager] Deleted book '{title}' from Turath catalog.")
            return True
        return False

    async def sync_from_qdrant(self) -> Dict[str, Any]:
        """
        Scans all registered active Qdrant collections, extracts distinct books and authors,
        and synchronizes turath_catalog.json.
        """
        try:
            from services.ai_rag_engine.app.turath_rag.storage.cluster_registry import TurathClusterRegistry
            from services.ai_rag_engine.app.turath_rag.storage.collection_registry import TurathCollectionRegistry

            cluster_reg = TurathClusterRegistry()
            managers = cluster_reg.get_all_managers()
            all_meta = TurathCollectionRegistry.get_all_collections_meta()

            found_books: Dict[str, Dict[str, Any]] = {}
            # Existing catalog entries retained as baseline
            for b in self._catalog:
                found_books[b["title"].strip()] = b

            total_points_scanned = 0
            for col_name, meta in all_meta.items():
                cluster_id = meta.get("cluster_id", "cluster_1")
                qm = managers.get(cluster_id)
                if not qm or not qm.async_client:
                    continue

                try:
                    exists = await qm.async_client.collection_exists(col_name)
                    if not exists:
                        continue

                    # Scroll through distinct points to find unique books
                    scroll_res = await qm.async_client.scroll(
                        collection_name=col_name,
                        limit=300,
                        with_payload=True,
                        with_vectors=False,
                    )
                    points = scroll_res[0] if scroll_res else []
                    total_points_scanned += len(points)

                    for p in points:
                        payload = p.payload or {}
                        p_meta = payload.get("metadata", {})
                        b_title = p_meta.get("book_title") or payload.get("book_title")
                        b_author = p_meta.get("author") or payload.get("author")
                        b_domain = p_meta.get("domain") or "فقه"
                        b_madhhab = p_meta.get("madhhab") or "حنبلي"

                        if b_title and b_title.strip():
                            b_clean = b_title.strip()
                            if b_clean not in found_books:
                                found_books[b_clean] = {
                                    "title": b_clean,
                                    "author": b_author or "مؤلف معتمد",
                                    "domain": b_domain,
                                    "madhhab": b_madhhab,
                                    "collection": col_name,
                                    "aliases": [],
                                }
                            else:
                                if b_author and found_books[b_clean].get("author") in ["مؤلف معتمد", None, ""]:
                                    found_books[b_clean]["author"] = b_author

                except Exception as col_err:
                    logger.warning(f"[TurathCatalogManager] Error inspecting collection {col_name}: {col_err}")

            self._catalog = list(found_books.values())
            self._save()

            return {
                "status": "success",
                "total_books": len(self._catalog),
                "points_scanned": total_points_scanned,
                "books": self._catalog,
            }

        except Exception as e:
            logger.error(f"[TurathCatalogManager] Sync from Qdrant failed: {e}", exc_info=True)
            return {"status": "error", "error": str(e), "total_books": len(self._catalog)}


turath_catalog_manager = TurathCatalogManager()
