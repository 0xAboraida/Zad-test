"""
collection_registry.py
----------------------
Manages the taxonomy, resolution, dynamic metadata (Arabic names, icons),
and routing of collections inside Qdrant Clusters according to Islamic disciplines.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Any
from ..models import IslamicScience

logger = logging.getLogger(__name__)

META_FILE = Path(__file__).resolve().parent / "turath_collections_meta.json"


class TurathCollectionRegistry:
    """
    OOP Registry that encapsulates the mapping rules between
    Turath catalog categories/madhahib, custom user collections, and Qdrant clusters.
    """

    # Default collection used when no domain-specific collection is registered.
    DEFAULT_COLLECTION = "c1_zad_fiqh"

    # Primary collection names partitioned inside the Qdrant cluster.
    # Only names that actually exist in the production Qdrant cluster are used;
    # domains without a dedicated collection fall back to the default fiqh corpus.
    COLLECTIONS: Dict[IslamicScience, str] = {
        IslamicScience.FIQH_HANBALI: "c1_zad_fiqh",
        IslamicScience.FIQH_SHAFII:  "c1_zad_fiqh",
        IslamicScience.FIQH_MALIKI:  "c1_zad_fiqh",
        IslamicScience.FIQH_HANAFI:  "c1_zad_fiqh",
        IslamicScience.FIQH_AAM:     "c1_zad_fiqh",
        IslamicScience.AQEEDAH:      "c1_zad_fiqh",
        IslamicScience.TAFSEER:      "c1_zad_fiqh",
        IslamicScience.HADITH:       "zad_hadith_collection",
        IslamicScience.SEERAH:       "c1_zad_fiqh",
        IslamicScience.TARIKH:       "zad_tarikh_collection",
        IslamicScience.LUGHA:        "zad_nahwSarf_collection",
        IslamicScience.GENERAL:      "c1_zad_fiqh"
    }

    # Maps the Arabic domain labels emitted by the retrieval planner to the
    # actual Qdrant collection dedicated to that domain (legacy parent mode).
    # These include the old-system collections, which are only queried when the
    # explicit legacy "parent" retrieval mode is active.
    DOMAIN_COLLECTION_MAP: Dict[str, str] = {
        "فقه": "c1_zad_fiqh",
        "الفقه": "c1_zad_fiqh",
        "الفقه الحنبلي": "c1_zad_fiqh",
        "أصول الفقه": "c1_zad_fiqh",
        "اصول الفقه": "c1_zad_fiqh",
        "fiqh": "c1_zad_fiqh",
        "الحديث": "zad_hadith_collection",
        "حديث": "zad_hadith_collection",
        "علوم الحديث": "zad_hadith_collection",
        "hadith": "zad_hadith_collection",
        "علوم اللغة": "zad_nahwSarf_collection",
        "النحو والصرف": "zad_nahwSarf_collection",
        "النحو": "zad_nahwSarf_collection",
        "الصرف": "zad_nahwSarf_collection",
        "اللغة": "zad_nahwSarf_collection",
        "اللغة العربية": "zad_nahwSarf_collection",
        "lugha": "zad_nahwSarf_collection",
        "التاريخ": "zad_tarikh_collection",
        "تاريخ": "zad_tarikh_collection",
        "tarikh": "zad_tarikh_collection",
    }

    # New child-window system taxonomy. Only collections actually ingested with
    # the new payload schema (metadata.category = main domain, metadata.sub_category
    # = internal classification) belong here. Old-system collections are never
    # queried from the new retrieval path.
    NEW_SYSTEM_COLLECTIONS: tuple = ("c1_zad_fiqh",)

    NEW_SYSTEM_DOMAIN_COLLECTIONS: Dict[str, str] = {
        "فقه": "c1_zad_fiqh",
        "الفقه": "c1_zad_fiqh",
        "الفقه الحنبلي": "c1_zad_fiqh",
        "أصول الفقه": "c1_zad_fiqh",
        "اصول الفقه": "c1_zad_fiqh",
        "fiqh": "c1_zad_fiqh",
        "fiqh_hanbali": "c1_zad_fiqh",
    }

    @classmethod
    def is_new_system_collection(cls, name: Optional[str]) -> bool:
        return str(name or "") in cls.NEW_SYSTEM_COLLECTIONS

    @classmethod
    def resolve_domain_collection(cls, domain: Optional[str]) -> Optional[str]:
        """Returns the dedicated collection for a planner domain label, if known."""
        key = str(domain or "").strip()
        if not key:
            return None
        return cls.DOMAIN_COLLECTION_MAP.get(key) or cls.DOMAIN_COLLECTION_MAP.get(key.lower())

    @classmethod
    def get_new_system_collections(
        cls,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
        active_collections: Optional[List[str]] = None,
        source_scope: Optional[str] = None,
    ) -> List[str]:
        """Resolves collections for the new child-window retrieval path.

        Only new-schema collections are returned. Old-system collections
        (hadith/nahw/tarikh/...) are never included: they remain exclusive to
        the legacy ``parent`` retrieval mode. Domains for which no new-schema
        collection exists yet return an empty list instead of querying old data.
        """
        cls._load_meta()

        scope = (source_scope or "").strip().lower()
        if scope in cls.SALAFI_DAWAH_SCOPE_ALIASES:
            if cls.is_salafi_dawah_enabled():
                return [cls.get_salafi_dawah_collection()]
            logger.warning(
                "[Registry] source_scope='salafi_dawah' ignored because ENABLE_SALAFI_DAWAH is disabled."
            )

        if active_collections:
            only_new = [c for c in active_collections if cls.is_new_system_collection(c)]
            return only_new

        key = str(domain or "").strip()
        if not key:
            return [cls.DEFAULT_COLLECTION]
        mapped = (
            cls.NEW_SYSTEM_DOMAIN_COLLECTIONS.get(key)
            or cls.NEW_SYSTEM_DOMAIN_COLLECTIONS.get(key.lower())
        )
        if mapped:
            return [mapped]
        logger.info(
            "[Registry] Domain '%s' has no new-system collection yet; old-system collections are not used in child_windows mode.",
            domain,
        )
        return []

    # Keyword patterns for category auto-classification
    _CATEGORY_PATTERNS = [
        (r"حنبلي|حنابلي|الحنابلة|أحمد بن حنبل", IslamicScience.FIQH_HANBALI),
        (r"شافعي|الشافعية|الشافعي", IslamicScience.FIQH_SHAFII),
        (r"مالكي|المالكية|مالك", IslamicScience.FIQH_MALIKI),
        (r"حنفي|الحنفية|أبي حنيفة|أبو حنيفة", IslamicScience.FIQH_HANAFI),
        (r"أصول الفقه|قواعد فقهية|فقه عام|الفقه المقارن", IslamicScience.FIQH_AAM),
        (r"عقيدة|التوحيد|الرد على|الفرق|أصول الدين", IslamicScience.AQEEDAH),
        (r"تفسير|علوم القرآن|القراءات|إعراب القرآن", IslamicScience.TAFSEER),
        (r"شروح الحديث|صحيح|السنن|المسانيد|الحديث|العلل|رجال الحديث", IslamicScience.HADITH),
        (r"السيرة|الشمائل|المغازي", IslamicScience.SEERAH),
        (r"تاريخ|التراجم|الطبقات|الأنساب", IslamicScience.TARIKH),
        (r"النحو|الصرف|البلاغة|معاجم|اللغة|الأدب", IslamicScience.LUGHA)
    ]

    _cluster_assignments: Dict[str, str] = {
        "c1_zad_fiqh":               "cluster_1",
        "zad_hadith_collection":     "cluster_1",
        "zad_nahwSarf_collection":   "cluster_1",
        "zad_tarikh_collection":     "cluster_1",
        "zad_turath_general":        "cluster_1",
    }

    _meta_store: Dict[str, Dict[str, Any]] = {}

    # Phase 7: aliases accepted for the Salafi Da'wah retrieval scope.
    SALAFI_DAWAH_SCOPE_ALIASES = ("salafi_dawah", "salafi", "دعوي", "الدعوة السلفية")

    @classmethod
    def get_salafi_dawah_collection(cls) -> str:
        """Returns the configured Salafi Da'wah collection name (flag-gated at query time)."""
        try:
            from services.ai_rag_engine.app.config.settings import settings

            configured = str(getattr(settings, "SALAFI_DAWAH_COLLECTION", "") or "").strip()
        except Exception:
            configured = ""
        return configured or os.getenv("SALAFI_DAWAH_COLLECTION", "").strip() or "zad_salafi_dawah"

    @classmethod
    def is_salafi_dawah_enabled(cls) -> bool:
        try:
            from services.ai_rag_engine.app.config.settings import settings

            return bool(getattr(settings, "ENABLE_SALAFI_DAWAH", False))
        except Exception:
            return str(os.getenv("ENABLE_SALAFI_DAWAH", "")).strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }

    @classmethod
    def register_salafi_dawah_collection(cls, cluster_id: str = "cluster_1") -> str:
        """Registers the Salafi Da'wah collection metadata (no-op if already present)."""
        name = cls.get_salafi_dawah_collection()
        cls._load_meta()
        if name not in cls._meta_store:
            cls.save_collection_meta(
                name=name,
                arabic_name="الدعوة السلفية",
                cluster_id=cluster_id,
                icon="🕌",
                description="مقالات وكتب الدعوة السلفية الموثقة",
            )
        cls._cluster_assignments[name] = cluster_id
        return name

    @classmethod
    def _load_meta(cls):
        if cls._meta_store:
            return
        if META_FILE.exists():
            try:
                with open(META_FILE, "r", encoding="utf-8") as f:
                    cls._meta_store = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load {META_FILE}: {e}")
                cls._meta_store = {}
        else:
            cls._meta_store = {
                "c1_zad_fiqh": {
                    "name": "c1_zad_fiqh",
                    "arabic_name": "الفقه الحنبلي",
                    "cluster_id": "cluster_1",
                    "icon": "⚖️",
                    "description": "كتب الفقه الحنبلي المسترجعة من التراث",
                }
            }
            cls._save_meta()

    @classmethod
    def _save_meta(cls):
        try:
            with open(META_FILE, "w", encoding="utf-8") as f:
                json.dump(cls._meta_store, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save {META_FILE}: {e}")

    @classmethod
    def save_collection_meta(
        cls,
        name: str,
        arabic_name: str,
        cluster_id: str,
        icon: str = "📁",
        description: str = ""
    ):
        cls._load_meta()
        cls._meta_store[name] = {
            "name": name,
            "arabic_name": arabic_name,
            "cluster_id": cluster_id,
            "icon": icon or "📁",
            "description": description or ""
        }
        cls._cluster_assignments[name] = cluster_id
        cls._save_meta()

    @classmethod
    def delete_collection_meta(cls, name: str):
        cls._load_meta()
        if name in cls._meta_store:
            del cls._meta_store[name]
            cls._save_meta()
        if name in cls._cluster_assignments:
            del cls._cluster_assignments[name]

    @classmethod
    def get_all_collections_meta(cls) -> Dict[str, Dict[str, Any]]:
        cls._load_meta()
        return cls._meta_store.copy()

    @classmethod
    def resolve_collection_for_book(
        cls,
        category: str,
        madhhab: Optional[str] = None,
        title: Optional[str] = None
    ) -> str:
        """Determines target Qdrant collection name for a Turath book."""
        cls._load_meta()
        haystack = " ".join(str(part or "") for part in (category, madhhab, title))
        for pattern, science in cls._CATEGORY_PATTERNS:
            if haystack and re.search(pattern, haystack):
                return cls.COLLECTIONS.get(science, cls.DEFAULT_COLLECTION)

        if madhhab:
            m_clean = madhhab.strip().lower()
            if any(k in m_clean for k in ("حنبلي", "حنابلي", "الحنابلة", "hanbali")):
                return "c1_zad_fiqh"

        return cls.DEFAULT_COLLECTION

    @classmethod
    def get_collections_for_query(
        cls,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
        active_collections: Optional[List[str]] = None,
        source_scope: Optional[str] = None,
    ) -> List[str]:
        """
        Resolves target collections for the legacy parent-mode query execution.

        Kept for the old system path (explicit ``parent`` retrieval mode) which
        can query the old collections (hadith/nahw/tarikh). The new
        child-window path must use ``get_new_system_collections`` instead.
        """
        cls._load_meta()

        # Phase 7: explicit Salafi Da'wah scope, only while the flag is enabled.
        scope = (source_scope or "").strip().lower()
        if scope in cls.SALAFI_DAWAH_SCOPE_ALIASES:
            if cls.is_salafi_dawah_enabled():
                return [cls.get_salafi_dawah_collection()]
            logger.warning(
                "[Registry] source_scope='salafi_dawah' ignored because ENABLE_SALAFI_DAWAH is disabled."
            )

        # If user explicitly specified active collections that exist in clusters
        if active_collections:
            return active_collections

        dedicated = cls.resolve_domain_collection(domain)
        if dedicated:
            return [dedicated]

        # Backward-compatible madhhab routing for fiqh queries without a domain label.
        if madhhab:
            m_clean = str(madhhab).strip().lower()
            if any(k in m_clean for k in ("حنبلي", "حنابلي", "الحنابلة", "hanbali")):
                return ["c1_zad_fiqh"]

        # No dedicated collection: use the default corpus so retrieval still works.
        if domain:
            logger.debug(
                "[Registry] No dedicated collection for domain '%s'; falling back to '%s'.",
                domain,
                cls.DEFAULT_COLLECTION,
            )
        return [cls.DEFAULT_COLLECTION]

    @classmethod
    def list_all_collections(cls) -> List[str]:
        cls._load_meta()
        return list(cls._meta_store.keys()) or list(cls.COLLECTIONS.values())

    @classmethod
    def get_cluster_for_collection(cls, collection_name: str) -> str:
        cls._load_meta()
        if collection_name in cls._meta_store:
            return cls._meta_store[collection_name].get("cluster_id", "cluster_1")
        return cls._cluster_assignments.get(collection_name, "cluster_1")

    @classmethod
    def set_cluster_for_collection(cls, collection_name: str, cluster_id: str) -> None:
        cls._cluster_assignments[collection_name] = cluster_id

    @classmethod
    def get_all_assignments(cls) -> Dict[str, str]:
        cls._load_meta()
        for k, v in cls._meta_store.items():
            cls._cluster_assignments[k] = v.get("cluster_id", "cluster_1")
        return cls._cluster_assignments.copy()
