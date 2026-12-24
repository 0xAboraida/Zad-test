"""
engine_runtime.py
-----------------
Manages the runtime RAG engine selection for Zad-AI:
1. "turath" : Turath Stateless Multi-Cluster RAG (0% Mongo footprint, live CDN parents).
2. "mongo"  : Classic Multi-Cluster MongoDB + Qdrant RAG.
3. "auto"   : Smart Hybrid Auto-Router (Turath primary, Mongo automatic fallback on error/empty).
4. "hosted_corpus" : Provider-neutral hosted corpus retrieval (temporary read-through path).

Persists the selected engine mode across server restarts via runtime_config.json.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

CONFIG_FILE = Path(__file__).resolve().parent / "engine_runtime_config.json"

DEFAULT_MODE = "auto"
VALID_MODES = ["auto", "turath", "mongo", "hosted_corpus"]

VALID_RETRIEVAL_MODES = ["parent", "child_windows", "hosted_passages"]


def _default_engine_mode() -> str:
    raw = os.getenv("RAG_ENGINE_MODE", "").strip().lower()
    return raw if raw in VALID_MODES else DEFAULT_MODE


def _default_retrieval_mode() -> str:
    # Explicit container env is the rollback-safe startup source of truth.
    env_mode = os.getenv("RAG_RETRIEVAL_MODE")
    if env_mode:
        raw = env_mode
    else:
        raw = ""
    try:
        from .settings import settings
        raw = raw or str(settings.RAG_RETRIEVAL_MODE or "")
    except Exception:
        raw = raw or ""
    raw = raw.strip().lower()
    return raw if raw in VALID_RETRIEVAL_MODES else "child_windows"


class EngineRuntimeManager:
    def __init__(self):
        self._mode, self._use_reranker, self._retrieval_mode = self._load_config()

    def _load_config(self) -> tuple[str, bool, str]:
        mode = _default_engine_mode()
        use_reranker = False
        retrieval_mode = _default_retrieval_mode()
        env_engine_mode = os.getenv("RAG_ENGINE_MODE", "").strip().lower()
        try:
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if env_engine_mode not in VALID_MODES:
                        m = data.get("engine_mode", DEFAULT_MODE)
                        if m in VALID_MODES:
                            mode = m
                    use_reranker = bool(data.get("use_reranker", False))
                    # Keep admin runtime changes when no explicit container
                    # override exists. HF Space env can always select a safe
                    # startup mode on the next container restart.
                    if not os.getenv("RAG_RETRIEVAL_MODE"):
                        rm = str(data.get("retrieval_mode", retrieval_mode)).strip().lower()
                        if rm in VALID_RETRIEVAL_MODES:
                            retrieval_mode = rm
        except Exception as e:
            logger.warning(f"[EngineRuntime] Error loading config: {e}. Falling back to defaults.")
        return mode, use_reranker, retrieval_mode

    def _save_config(self):
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "engine_mode": self._mode,
                    "use_reranker": self._use_reranker,
                    "retrieval_mode": self._retrieval_mode,
                }, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"[EngineRuntime] Failed to persist runtime config: {e}")

    def get_mode(self) -> str:
        return self._mode

    def get_use_reranker(self) -> bool:
        return self._use_reranker

    def get_retrieval_mode(self) -> str:
        return self._retrieval_mode

    def set_retrieval_mode(self, mode: str) -> Dict[str, Any]:
        mode = str(mode or "").strip().lower()
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Invalid retrieval mode '{mode}'. Must be one of: {VALID_RETRIEVAL_MODES}"
            )
        self._retrieval_mode = mode
        self._save_config()
        logger.info(f"🔄 [EngineRuntime] Switched retrieval mode to: '{self._retrieval_mode}'")
        return {
            "status": "success",
            "active_retrieval_mode": self._retrieval_mode,
            "valid_retrieval_modes": VALID_RETRIEVAL_MODES,
            "description": self._get_retrieval_mode_description(self._retrieval_mode),
        }

    def _get_retrieval_mode_description(self, mode: str) -> str:
        if mode == "child_windows":
            return "النظام الجديد: استرجاع النوافذ الفرعية من مجموعات new-schema مع توسيع الـ agent"
        if mode == "parent":
            return "النظام القديم: جلب الأبواب الكاملة (Mongo + parent) مع المجموعات القديمة في المسار القديم"
        if mode == "hosted_passages":
            return "مسار الاسترجاع من المستودع المستضاف: جلب المقاطع العربية مع سياقها وصفحاتها المطبوعة"
        return ""

    def set_mode(self, mode: str) -> Dict[str, Any]:
        mode = mode.lower().strip()
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of: {VALID_MODES}")

        self._mode = mode
        self._save_config()
        logger.info(f"🔄 [EngineRuntime] Switched active RAG engine to: '{self._mode.upper()}'")

        return {
            "status": "success",
            "active_mode": self._mode,
            "use_reranker": self._use_reranker,
            "retrieval_mode": self._retrieval_mode,
            "description": self._get_mode_description(self._mode)
        }

    def set_use_reranker(self, enabled: bool) -> Dict[str, Any]:
        self._use_reranker = bool(enabled)
        self._save_config()
        logger.info(f"🔄 [EngineRuntime] Cross-Encoder Reranker set to: {self._use_reranker}")

        # Update reranker_service enabled flag as well
        try:
            from services.ai_rag_engine.app.models.embedding_models.reranker import reranker_service
            reranker_service.enabled = self._use_reranker
        except Exception:
            pass

        return {
            "status": "success",
            "use_reranker": self._use_reranker,
            "message": f"تم {'تفعيل' if self._use_reranker else 'إيقاف'} نموذج إعادة الترتيب (Reranker) بنجاح."
        }

    def _get_mode_description(self, mode: str) -> str:
        if mode == "turath":
            return "مسار تراث السحابي اللحظي (Turath Stateless RAG) - 0% استهلاك لمونجو مع سحب مباشر من CDN"
        elif mode == "mongo":
            return "مسار مونجو الكلاسيكي (Mongo Enterprise RAG) - استعلام الكلاسترات الـ 12"
        elif mode == "hosted_corpus":
            return "مسار المستودع المستضاف (Hosted Corpus) - استرجاع مقاطع نصية مع سياقها من مصدر خارجي مُدار"
        elif mode == "auto":
            return "الوضع الهجين الذكي (Smart Auto-Router) - تراث هو الأساسي ومونجو بديل تلقائي عند الطوارئ"
        return ""

    def get_status(self) -> Dict[str, Any]:
        return {
            "active_mode": self._mode,
            "valid_modes": VALID_MODES,
            "retrieval_mode": self._retrieval_mode,
            "valid_retrieval_modes": VALID_RETRIEVAL_MODES,
            "retrieval_mode_description": self._get_retrieval_mode_description(self._retrieval_mode),
            "description": self._get_mode_description(self._mode),
            "is_mongo_active": self._mode in ["mongo", "auto"],
            "is_turath_active": self._mode in ["turath", "auto"],
            "is_hosted_corpus_active": self._mode in ["hosted_corpus", "auto"],
            "use_reranker": self._use_reranker
        }


engine_manager = EngineRuntimeManager()
