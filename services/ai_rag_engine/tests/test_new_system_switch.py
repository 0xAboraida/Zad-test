"""Tests for the new/legacy system switch, collection isolation, and full citation text."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]


def _stub_module(name: str, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _stub_heavy_imports():
    """Stub embedding-backed modules so orchestrator routing tests stay lightweight."""
    retrieval_pkg_name = "services.ai_rag_engine.app.pipeline.retrieval"
    if retrieval_pkg_name not in sys.modules:
        pkg = types.ModuleType(retrieval_pkg_name)
        pkg.__path__ = [
            str(REPO_ROOT / "services" / "ai_rag_engine" / "app" / "pipeline" / "retrieval")
        ]
        sys.modules[retrieval_pkg_name] = pkg
    class _StubRetrievedParent:
        pass

    _stub_module(
        f"{retrieval_pkg_name}.parent_child",
        RetrievedParent=_StubRetrievedParent,
        mongo_pool=SimpleNamespace(_pool={}),
    )
    _stub_module(
        f"{retrieval_pkg_name}.retrieval_service",
        retrieval_service=SimpleNamespace(
            retrieve_multi=AsyncMock(return_value=[]),
            warm_up_all=AsyncMock(),
        ),
    )
    _stub_module(
        "services.ai_rag_engine.app.pipeline.generation.llm_service",
        llm_service=SimpleNamespace(),
    )
    _stub_module(
        "services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.query_preprocessor",
        QueryPreprocessor=object,
    )
    _stub_module(
        "services.ai_rag_engine.app.pipeline.preprocessing.domain_classifier",
        DomainClassifier=object,
        ZadClassifier=object,
    )
    _stub_module(
        "services.ai_rag_engine.app.pipeline.memory_service",
        memory_service=SimpleNamespace(),
    )


_stub_heavy_imports()

from services.ai_rag_engine.app.config.engine_runtime import (  # noqa: E402
    EngineRuntimeManager,
    engine_manager,
)
from services.ai_rag_engine.app.config.settings import settings  # noqa: E402
from services.ai_rag_engine.app.pipeline.generation.citations import (  # noqa: E402
    prepare_citations_payloads,
)
from services.ai_rag_engine.app.pipeline.retrieval.retrieved_window import (  # noqa: E402
    RetrievedWindow,
)
from services.ai_rag_engine.app.turath_rag.retrieval.collection_search import (  # noqa: E402
    TurathCollectionSearcher,
)
from services.ai_rag_engine.app.turath_rag.storage.collection_registry import (  # noqa: E402
    TurathCollectionRegistry,
)


class NewSystemCollectionIsolationTests(unittest.TestCase):
    def test_new_system_returns_only_new_schema_collections(self):
        self.assertEqual(
            TurathCollectionRegistry.get_new_system_collections(domain="الفقه"),
            ["c1_zad_fiqh"],
        )
        self.assertEqual(
            TurathCollectionRegistry.NEW_SYSTEM_COLLECTIONS,
            ("c1_zad_fiqh",),
        )
        for legacy_domain in ("الحديث", "التاريخ", "النحو والصرف", "اللغة العربية"):
            with self.subTest(domain=legacy_domain):
                self.assertEqual(
                    TurathCollectionRegistry.get_new_system_collections(domain=legacy_domain),
                    [],
                )

    def test_legacy_resolver_keeps_old_collections_for_parent_mode(self):
        self.assertEqual(
            TurathCollectionRegistry.get_collections_for_query(domain="الحديث"),
            ["zad_hadith_collection"],
        )

    def test_searcher_never_leaks_legacy_collections_in_child_windows(self):
        self.assertEqual(
            TurathCollectionSearcher.resolve_target_collections(
                domain="الحديث",
                target_collection="zad_hadith_collection",
            ),
            [],
        )
        self.assertEqual(
            TurathCollectionSearcher.resolve_target_collections(
                domain="الفقه",
                target_collection="zad_hadith_collection",
            ),
            ["c1_zad_fiqh"],
        )
        self.assertEqual(
            TurathCollectionSearcher.resolve_target_collections(
                target_collection="c1_zad_fiqh",
            ),
            ["c1_zad_fiqh"],
        )

    def test_salafi_scope_in_child_windows_respects_feature_flag(self):
        with patch.object(settings, "ENABLE_SALAFI_DAWAH", False):
            self.assertEqual(
                TurathCollectionSearcher.resolve_target_collections(
                    domain="الفقه",
                    source_scope="salafi_dawah",
                ),
                ["c1_zad_fiqh"],
            )
        with patch.object(settings, "ENABLE_SALAFI_DAWAH", True):
            self.assertEqual(
                TurathCollectionSearcher.resolve_target_collections(
                    domain="الفقه",
                    source_scope="salafi_dawah",
                ),
                ["zad_salafi_dawah"],
            )


class EngineRuntimeSwitchTests(unittest.TestCase):
    def test_defaults_are_auto_and_child_windows_without_env_or_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.json"
            env = {"RAG_RETRIEVAL_MODE": "", "RAG_ENGINE_MODE": ""}
            with (
                patch("services.ai_rag_engine.app.config.engine_runtime.CONFIG_FILE", config_path),
                patch.dict(os.environ, env),
                patch.object(settings, "RAG_RETRIEVAL_MODE", ""),
            ):
                manager = EngineRuntimeManager()
            self.assertEqual(manager.get_mode(), "auto")
            self.assertEqual(manager.get_retrieval_mode(), "child_windows")

    def test_env_overrides_persisted_config_at_startup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.json"
            config_path.write_text(
                json.dumps(
                    {
                        "engine_mode": "mongo",
                        "use_reranker": True,
                        "retrieval_mode": "child_windows",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("services.ai_rag_engine.app.config.engine_runtime.CONFIG_FILE", config_path),
                patch.dict(
                    os.environ,
                    {"RAG_ENGINE_MODE": "turath", "RAG_RETRIEVAL_MODE": "parent"},
                ),
            ):
                manager = EngineRuntimeManager()
            self.assertEqual(manager.get_mode(), "turath")
            self.assertEqual(manager.get_retrieval_mode(), "parent")
            self.assertTrue(manager.get_use_reranker())

    def test_persisted_modes_are_used_without_env_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.json"
            config_path.write_text(
                json.dumps(
                    {
                        "engine_mode": "mongo",
                        "use_reranker": False,
                        "retrieval_mode": "parent",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("services.ai_rag_engine.app.config.engine_runtime.CONFIG_FILE", config_path),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("RAG_ENGINE_MODE", None)
                os.environ.pop("RAG_RETRIEVAL_MODE", None)
                manager = EngineRuntimeManager()
            self.assertEqual(manager.get_mode(), "mongo")
            self.assertEqual(manager.get_retrieval_mode(), "parent")


class OrchestratorModeRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def _run_route(self, active_mode, retrieval_mode, turath_result=None, turath_error=None):
        from services.ai_rag_engine.app.pipeline.orchestrator import PipelineOrchestrator

        orchestrator = object.__new__(PipelineOrchestrator)
        orchestrator.retrieval_service = MagicMock()
        orchestrator.retrieval_service.retrieve_multi = AsyncMock(
            return_value=[SimpleNamespace(name="mongo-parent")]
        )
        orchestrator._retrieve_via_turath = AsyncMock(
            side_effect=turath_error,
            return_value=[] if turath_result is None else turath_result,
        )

        with (
            patch.object(engine_manager, "get_mode", return_value=active_mode),
            patch.object(engine_manager, "get_retrieval_mode", return_value="child_windows"),
        ):
            parents, engine_used, mode_used = await orchestrator._run_retrieval_by_mode(
                search_queries=["سؤال"],
                domain="الفقه",
                global_madhhab=None,
                multi_filters=[{}],
                retrieval_mode=retrieval_mode,
            )
        return orchestrator, parents, engine_used, mode_used

    async def test_auto_with_parent_routes_to_legacy_mongo(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="auto",
            retrieval_mode="parent",
        )

        self.assertEqual(engine_used, "mongo")
        self.assertEqual(mode_used, "parent")
        self.assertEqual(parents[0].name, "mongo-parent")
        orchestrator.retrieval_service.retrieve_multi.assert_awaited_once()
        orchestrator._retrieve_via_turath.assert_not_awaited()

    async def test_auto_with_child_windows_uses_new_turath_path(self):
        turath_parents = [SimpleNamespace(name="child-window")]
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="auto",
            retrieval_mode="child_windows",
            turath_result=turath_parents,
        )

        self.assertEqual(engine_used, "turath")
        self.assertEqual(mode_used, "child_windows")
        self.assertEqual(parents[0].name, "child-window")
        _, kwargs = orchestrator._retrieve_via_turath.await_args
        self.assertEqual(kwargs["retrieval_mode"], "child_windows")
        orchestrator.retrieval_service.retrieve_multi.assert_not_awaited()

    async def test_auto_child_windows_falls_back_to_mongo_when_empty(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="auto",
            retrieval_mode="child_windows",
            turath_result=[],
        )

        self.assertEqual(engine_used, "mongo (fallback)")
        self.assertEqual(mode_used, "parent")
        self.assertEqual(parents[0].name, "mongo-parent")
        orchestrator.retrieval_service.retrieve_multi.assert_awaited_once()

    async def test_auto_child_windows_falls_back_to_mongo_on_error(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="auto",
            retrieval_mode="child_windows",
            turath_error=RuntimeError("qdrant down"),
        )

        self.assertEqual(engine_used, "mongo (fallback)")
        self.assertEqual(parents[0].name, "mongo-parent")

    async def test_mongo_mode_always_uses_mongo(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="mongo",
            retrieval_mode="child_windows",
        )

        self.assertEqual(engine_used, "mongo")
        self.assertEqual(mode_used, "parent")
        orchestrator._retrieve_via_turath.assert_not_awaited()

    async def test_turath_mode_is_stateless(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="turath",
            retrieval_mode="parent",
            turath_result=[SimpleNamespace(name="legacy-turath")],
        )

        self.assertEqual(engine_used, "turath")
        self.assertEqual(mode_used, "parent")
        self.assertEqual(parents[0].name, "legacy-turath")
        orchestrator.retrieval_service.retrieve_multi.assert_not_awaited()


class CitationFullTextTests(unittest.TestCase):
    def test_citation_keeps_full_text_beyond_snippet_limit(self):
        long_text = " ".join(f"كلمة{i}" for i in range(400))
        window = RetrievedWindow(
            parent_id="p1",
            content=long_text,
            original_content=long_text,
            metadata={
                "book_title": "كتاب",
                "author": "مؤلف",
                "page_id": 7,
                "start_page": 7,
                "end_page": 7,
                "source_url": "https://example.org/book/1?page=7",
            },
            best_child_score=0.9,
        )

        citations, _ = prepare_citations_payloads([window])
        citation = citations["cit_1"]

        self.assertLessEqual(len(citation["snippet"]), 401)
        self.assertTrue(citation["snippet"].endswith("…"))
        self.assertEqual(citation["full_text"], long_text)
        self.assertGreater(len(citation["full_text"]), 400)


if __name__ == "__main__":
    unittest.main()
