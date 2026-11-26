"""
engine_runtime.py
-----------------
Manages the runtime RAG engine selection for Zad-AI:
1. "turath" : Turath Stateless Multi-Cluster RAG (0% Mongo footprint, live CDN parents).
2. "mongo"  : Classic Multi-Cluster MongoDB + Qdrant RAG.
3. "auto"   : Smart Hybrid Auto-Router (Turath primary, Mongo automatic fallback on error/empty).

Persists the selected engine mode across server restarts via runtime_config.json.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

CONFIG_FILE = Path(__file__).resolve().parent / "engine_runtime_config.json"

DEFAULT_MODE = "auto"
VALID_MODES = ["auto", "turath", "mongo"]


class EngineRuntimeManager:
    def __init__(self):
        self._mode, self._use_reranker = self._load_config()

    def _load_config(self) -> tuple[str, bool]:
        mode = DEFAULT_MODE
        use_reranker = False
        try:
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    m = data.get("engine_mode", DEFAULT_MODE)
                    if m in VALID_MODES:
                        mode = m
                    use_reranker = bool(data.get("use_reranker", False))
        except Exception as e:
            logger.warning(f"[EngineRuntime] Error loading config: {e}. Falling back to defaults.")
        return mode, use_reranker

    def _save_config(self):
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "engine_mode": self._mode,
                    "use_reranker": self._use_reranker
                }, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"[EngineRuntime] Failed to persist runtime config: {e}")

    def get_mode(self) -> str:
        return self._mode

    def get_use_reranker(self) -> bool:
        return self._use_reranker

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
        elif mode == "auto":
            return "الوضع الهجين الذكي (Smart Auto-Router) - تراث هو الأساسي ومونجو بديل تلقائي عند الطوارئ"
        return ""

    def get_status(self) -> Dict[str, Any]:
        return {
            "active_mode": self._mode,
            "valid_modes": VALID_MODES,
            "description": self._get_mode_description(self._mode),
            "is_mongo_active": self._mode in ["mongo", "auto"],
            "is_turath_active": self._mode in ["turath", "auto"],
            "use_reranker": self._use_reranker
        }


engine_manager = EngineRuntimeManager()
