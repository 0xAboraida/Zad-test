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

    # Primary collection names partitioned inside the cluster
    COLLECTIONS: Dict[IslamicScience, str] = {
        IslamicScience.FIQH_HANBALI: "c1_zad_fiqh_hanbali_1",
        IslamicScience.FIQH_SHAFII:  "zad_turath_fiqh_shafii",
        IslamicScience.FIQH_MALIKI:  "zad_turath_fiqh_maliki",
        IslamicScience.FIQH_HANAFI:  "zad_turath_fiqh_hanafi",
        IslamicScience.FIQH_AAM:     "zad_turath_fiqh_aam",
        IslamicScience.AQEEDAH:      "zad_turath_aqeedah",
        IslamicScience.TAFSEER:      "zad_turath_tafseer",
        IslamicScience.HADITH:       "zad_turath_hadith",
        IslamicScience.SEERAH:       "zad_turath_seerah",
        IslamicScience.TARIKH:       "zad_turath_tarikh",
        IslamicScience.LUGHA:        "zad_turath_lugha",
        IslamicScience.GENERAL:      "c1_zad_fiqh_hanbali_1"
    }

    # Keyword patterns for category auto-classification
    _CATEGORY_PATTERNS = [
        (r"حنبلي|الحنابلة|أحمد بن حنبل", IslamicScience.FIQH_HANBALI),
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
        "c1_zad_fiqh_hanbali_1": "cluster_1",
        "zad_turath_fiqh_hanbali": "cluster_1",
        "zad_turath_fiqh_hanafi":  "cluster_1",
        "zad_turath_fiqh_aam":     "cluster_1",
        "zad_turath_aqeedah":      "cluster_1",
        "zad_turath_general":      "cluster_1",

        "zad_turath_fiqh_shafii":  "cluster_2",
        "zad_turath_fiqh_maliki":  "cluster_2",
        "zad_turath_tafseer":      "cluster_2",
        "zad_turath_hadith":       "cluster_2",
        "zad_turath_seerah":       "cluster_2",
        "zad_turath_tarikh":       "cluster_2",
        "zad_turath_lugha":        "cluster_2"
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
                "c1_zad_fiqh_hanbali_1": {
                    "name": "c1_zad_fiqh_hanbali_1",
                    "arabic_name": "الفقه الحنبلي",
                    "cluster_id": "cluster_1",
                    "icon": "⚖️",
                    "description": "موسوعات وكتب الفقه الحنبلي المعتمدة (المغني لابن قدامة، الروض المربع، وغيرها)"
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
        # Default active collection
        if "c1_zad_fiqh_hanbali_1" in cls._meta_store:
            return "c1_zad_fiqh_hanbali_1"

        if madhhab:
            m_clean = madhhab.strip().lower()
            if "حنبلي" in m_clean or "hanbali" in m_clean:
                return "c1_zad_fiqh_hanbali_1"

        return cls.COLLECTIONS[IslamicScience.GENERAL]

    @classmethod
    def get_collections_for_query(
        cls,
        domain: Optional[str] = None,
        madhhab: Optional[str] = None,
        active_collections: Optional[List[str]] = None,
        source_scope: Optional[str] = None,
    ) -> List[str]:
        """
        Resolves target collections for query execution.
        Prioritizes existing active collections with indexed vectors.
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

        # Check registered meta store collections (exclude the opt-in Salafi collection
        # so it is only queried when explicitly selected via source_scope).
        salafi_collection = cls.get_salafi_dawah_collection()
        available = [c for c in cls._meta_store.keys() if c != salafi_collection]
        if available:
            if madhhab:
                m = madhhab.strip().lower()
                matched = [c for c in available if "hanbali" in c.lower() or "حنبلي" in m]
                if matched:
                    return matched
            return available

        return ["c1_zad_fiqh_hanbali_1"]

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
