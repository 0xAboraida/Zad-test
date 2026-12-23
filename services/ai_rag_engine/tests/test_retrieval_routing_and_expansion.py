"""Tests for collection routing, metadata filters/fallback, neighbor scrolling, and expansion explanations."""

import asyncio
import importlib.util
import logging
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from qdrant_client.http import models


def _ensure_lightweight_retrieval_pkg():
    """Avoid importing torch/sentence_transformers via pipeline.retrieval.__init__ during unit tests."""
    pkg_name = "services.ai_rag_engine.app.pipeline.retrieval"
    if pkg_name in sys.modules:
        return
    repo_root = Path(__file__).resolve().parents[3]
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(repo_root / "services" / "ai_rag_engine" / "app" / "pipeline" / "retrieval")]
    sys.modules[pkg_name] = pkg


_ensure_lightweight_retrieval_pkg()

from services.ai_rag_engine.app.turath_rag.retrieval.child_window_retriever import (  # noqa: E402
    TurathChildWindowRetriever,
)
from services.ai_rag_engine.app.turath_rag.retrieval.collection_search import (  # noqa: E402
    TurathCollectionSearcher,
)
from services.ai_rag_engine.app.turath_rag.retrieval.expansion_agent import (  # noqa: E402
    ChildWindowExpansionAgent,
    ChunkExpansionDecision,
    ExpansionPlan,
)
from services.ai_rag_engine.app.turath_rag.retrieval.neighbor_expander import (  # noqa: E402
    TurathNeighborExpander,
)
from services.ai_rag_engine.app.turath_rag.storage.collection_registry import (  # noqa: E402
    TurathCollectionRegistry,
)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class RegistryRoutingTests(unittest.TestCase):
    def test_domains_route_to_actual_qdrant_collections(self):
        cases = {
            "فقه": "c1_zad_fiqh",
            "الفقه الحنبلي": "c1_zad_fiqh",
            "الحديث": "zad_hadith_collection",
            "علوم اللغة": "zad_nahwSarf_collection",
            "النحو والصرف": "zad_nahwSarf_collection",
            "التاريخ": "zad_tarikh_collection",
        }
        for domain, expected in cases.items():
            with self.subTest(domain=domain):
                self.assertEqual(
                    TurathCollectionRegistry.get_collections_for_query(domain=domain),
                    [expected],
                )

    def test_unknown_or_unsupported_domains_fall_back_to_fiqh_collection(self):
        for domain in ("العقيدة", "التفسير", "", None):
            with self.subTest(domain=domain):
                self.assertEqual(
                    TurathCollectionRegistry.get_collections_for_query(domain=domain),
                    [TurathCollectionRegistry.DEFAULT_COLLECTION],
                )

    def test_meta_matches_real_collections_without_stale_keys(self):
        meta = TurathCollectionRegistry.get_all_collections_meta()
        self.assertIn("c1_zad_fiqh", meta)
        self.assertIn("zad_hadith_collection", meta)
        self.assertIn("zad_nahwSarf_collection", meta)
        self.assertIn("zad_tarikh_collection", meta)
        stale = [
            key
            for key in meta
            if key not in {
                "c1_zad_fiqh",
                "zad_hadith_collection",
                "zad_nahwSarf_collection",
                "zad_tarikh_collection",
                "zad_turath_general",
                "zad_salafi_dawah",
            }
        ]
        self.assertEqual(stale, [])
        self.assertEqual(TurathCollectionRegistry.get_cluster_for_collection("zad_hadith_collection"), "cluster_1")


class _FakeAsyncClient:
    """Mimics enough of AsyncQdrantClient for filter + fallback assertions."""

    def __init__(self):
        self.calls = []

    async def collection_exists(self, name):
        return True

    async def query_points(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("query_filter") is not None:
            return SimpleNamespace(points=[])
        payload = {
            "chunk_id": "child_3162_6021_396_5",
            "parent_id": "parent_3162_6021__396",
            "content": "نص تجريبي",
            "metadata": {"book_title": "جامع الأصول", "domain": "الحديث"},
        }
        point = SimpleNamespace(id="p1", score=0.9, payload=payload)
        return SimpleNamespace(points=[point])


class CollectionSearchFilterTests(unittest.TestCase):
    def _searcher(self):
        fake_client = _FakeAsyncClient()
        fake_mgr = SimpleNamespace(async_client=fake_client)
        searcher = TurathCollectionSearcher(cluster_managers={"cluster_1": fake_mgr})
        # The fake collection name is always considered verified across tests.
        searcher._verified_collections = set()
        return searcher, fake_client

    def test_fiqh_domain_and_madhhab_map_to_stored_payload_values(self):
        import services.ai_rag_engine.app.turath_rag.retrieval.collection_search as cs

        searcher, fake_client = self._searcher()
        original_use_sparse = cs.turath_config.use_sparse
        cs.turath_config.use_sparse = True
        try:
            asyncio.run(
                searcher.search_single_collection(
                    collection_name="c1_zad_fiqh",
                    dense_query=[0.1, 0.2],
                    sparse_query={"1": 0.5},
                    top_k=4,
                    author="ابن قدامة",
                    book_title="العدة شرح العمدة",
                    domain="فقه",
                    madhhab="حنابلي",
                )
            )
        finally:
            cs.turath_config.use_sparse = original_use_sparse
            TurathCollectionSearcher._verified_collections.discard("c1_zad_fiqh")

        dense_call = next(c for c in fake_client.calls if c["using"] == "dense")
        must = dense_call["query_filter"].must
        applied = {(c.key, c.match.value) for c in must}
        self.assertIn(("metadata.category", "الفقه الحنبلي"), applied)
        self.assertIn(("metadata.sub_category", "الفقه الحنبلي"), applied)
        self.assertIn(("metadata.author", "ابن قدامة"), applied)
        self.assertIn(("metadata.book_title", "العدة شرح العمدة"), applied)

    def test_dense_and_sparse_both_fallback_when_strict_filter_returns_zero(self):
        import services.ai_rag_engine.app.turath_rag.retrieval.collection_search as cs

        searcher, fake_client = self._searcher()
        original_use_sparse = cs.turath_config.use_sparse
        cs.turath_config.use_sparse = True
        try:
            results = asyncio.run(
                searcher.search_single_collection(
                    collection_name="zad_hadith_collection",
                    dense_query=[0.1, 0.2],
                    sparse_query={"1": 0.5},
                    top_k=4,
                    domain="الحديث",
                )
            )
        finally:
            cs.turath_config.use_sparse = original_use_sparse
            TurathCollectionSearcher._verified_collections.discard("zad_hadith_collection")

        dense_calls = [c for c in fake_client.calls if c["using"] == "dense"]
        sparse_calls = [c for c in fake_client.calls if c["using"] == "sparse"]
        self.assertEqual(len(dense_calls), 2)
        self.assertEqual(len(sparse_calls), 2)
        self.assertIsNotNone(dense_calls[0]["query_filter"])
        self.assertIsNone(dense_calls[1]["query_filter"])
        self.assertIsNotNone(sparse_calls[0]["query_filter"])
        self.assertIsNone(sparse_calls[1]["query_filter"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], "child_3162_6021_396_5")

    def test_hadith_domain_filter_uses_metadata_domain(self):
        import services.ai_rag_engine.app.turath_rag.retrieval.collection_search as cs

        searcher, fake_client = self._searcher()
        original_use_sparse = cs.turath_config.use_sparse
        cs.turath_config.use_sparse = False
        try:
            asyncio.run(
                searcher.search_single_collection(
                    collection_name="zad_hadith_collection",
                    dense_query=[0.1, 0.2],
                    sparse_query=None,
                    top_k=4,
                    domain="الحديث",
                )
            )
        finally:
            cs.turath_config.use_sparse = original_use_sparse
            TurathCollectionSearcher._verified_collections.discard("zad_hadith_collection")

        first = fake_client.calls[0]
        must = first["query_filter"].must
        self.assertEqual([(c.key, c.match.value) for c in must], [("metadata.domain", "الحديث")])


class NeighborScrollFallbackTests(unittest.TestCase):
    def test_scroll_fallback_parses_child_index_from_chunk_id_when_payload_lacks_it(self):
        async def _run():
            fake_async = MagicMock()
            points = [
                SimpleNamespace(
                    id=f"pt{i}",
                    payload={
                        "chunk_id": f"child_3162_6021_396_{i}",
                        "parent_id": "parent_3162_6021__396",
                        "content": f"جزء {i}",
                        "metadata": {"book_title": "جامع الأصول"},
                    },
                )
                for i in range(1, 6)
            ]

            async def _scroll(**kwargs):
                scroll_filter = kwargs["scroll_filter"]
                keys = [cond.key for cond in scroll_filter.must]
                if "child_index" in keys:
                    return ([], None)
                return (points, None)

            fake_async.scroll = AsyncMock(side_effect=_scroll)
            fake_mgr = MagicMock()
            fake_mgr.async_client = fake_async
            expander = TurathNeighborExpander(cluster_managers={"cluster_1": fake_mgr}, max_neighbor_span=12)
            center = {
                "chunk_id": "child_3162_6021_396_3",
                "parent_id": "parent_3162_6021__396",
                "child_index": 3,
                "collection": "zad_hadith_collection",
                "fallback_content": "جزء 3",
            }
            chunks = await expander._scroll_neighbors(center, neighbors=2, direction="both")
            self.assertEqual([c["child_index"] for c in chunks], [1, 2, 3, 4, 5])
            self.assertEqual(fake_async.scroll.call_count, 2)

        asyncio.run(_run())


class ExpansionExplanationTests(unittest.TestCase):
    def test_agent_logs_per_chunk_reason_and_returns_it(self):
        async def _run():
            agent = ChildWindowExpansionAgent(max_steps=4, timeout_seconds=2.0)
            plan = ExpansionPlan(
                decisions=[
                    ChunkExpansionDecision(
                        chunk_id="c1",
                        direction="prev",
                        steps=2,
                        reason="المقطع مهم لكن أوله مقطوع فيحتاج جزءين قبله",
                    ),
                    ChunkExpansionDecision(
                        chunk_id="c2",
                        direction="drop",
                        steps=0,
                        reason="لا علاقة له بالسؤال",
                    ),
                ]
            )
            agent._invoke_provider = AsyncMock(return_value=plan)
            chunks = [
                {
                    "chunk_id": "c1",
                    "fallback_content": "نص أول",
                    "metadata": {"book_title": "كتاب"},
                },
                {
                    "chunk_id": "c2",
                    "fallback_content": "نص ثان",
                    "metadata": {"book_title": "كتاب"},
                },
            ]
            logger = logging.getLogger("zad.flow")
            previous_level = logger.level
            logger.setLevel(logging.INFO)
            handler = _ListHandler()
            logger.addHandler(handler)
            try:
                decisions = await agent.decide_round("سؤال؟", chunks, round_num=1)
            finally:
                logger.removeHandler(handler)
                logger.setLevel(previous_level)

            self.assertEqual(decisions["c1"]["direction"], "prev")
            self.assertEqual(decisions["c1"]["steps"], 2)
            self.assertIn("جزءين", decisions["c1"]["reason"])
            self.assertEqual(decisions["c2"]["direction"], "drop")

            joined = "\n".join(handler.messages)
            self.assertIn("prev:2", joined)
            self.assertIn("تقييم: المقطع مهم لكن أوله مقطوع", joined)
            self.assertIn("drop:0", joined)
            self.assertIn("تقييم: لا علاقة له بالسؤال", joined)

        asyncio.run(_run())

    def test_child_retriever_notes_when_round_yields_no_new_edges(self):
        async def _run():
            selected = {
                "chunk_id": "c1",
                "parent_id": "p1",
                "book_id": 100,
                "child_index": 1,
                "total_children": 1,
                "start_page": 1,
                "end_page": 1,
                "child_start_page": 1,
                "child_end_page": 1,
                "rrf_score": 0.9,
                "fallback_content": "[ص: 1] نص",
                "metadata": {"book_title": "كتاب", "author": "مؤلف"},
                "collection": "c1_zad_fiqh",
            }
            fake_searcher = MagicMock()
            fake_searcher.resolve_target_collections.return_value = ["c1_zad_fiqh"]
            fake_searcher.search_collections = AsyncMock(return_value=[[selected]])

            fake_expander = MagicMock()
            fake_expander.expand = AsyncMock(
                return_value={
                    "source": "qdrant",
                    "text": "[ص: 1] نص",
                    "chunk_ids": ["c1"],
                    "chunks": [dict(selected)],
                    "pages": [1],
                }
            )

            fake_agent = MagicMock()
            fake_agent.decide_round = AsyncMock(
                return_value={
                    "c1": {
                        "chunk_id": "c1",
                        "direction": "prev",
                        "steps": 2,
                        "reason": "يحتاج ما قبله",
                    }
                }
            )

            retriever = TurathChildWindowRetriever(
                cluster_managers={},
                searcher=fake_searcher,
                expander=fake_expander,
                expansion_agent=fake_agent,
            )
            logger = logging.getLogger("zad.flow")
            previous_level = logger.level
            logger.setLevel(logging.INFO)
            handler = _ListHandler()
            logger.addHandler(handler)
            try:
                windows = await retriever.retrieve(
                    query="سؤال؟",
                    dense_query=[0.1, 0.2],
                    sparse_query=None,
                    domain="فقه",
                )
            finally:
                logger.removeHandler(handler)
                logger.setLevel(previous_level)

            self.assertEqual(len(windows), 1)
            joined = "\n".join(handler.messages)
            self.assertIn("new edge chunks=0", joined)
            self.assertIn("stop expanding", joined)
            self.assertIn("c1:prev-all-known", joined)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
