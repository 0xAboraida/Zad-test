"""Unit tests for the iterative expansion agent, pruning, dedup, direct answer, and scores."""

import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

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

from services.ai_rag_engine.app.turath_rag.retrieval.child_window_retriever import (
    TurathChildWindowRetriever,
)
from services.ai_rag_engine.app.turath_rag.retrieval.expansion_agent import (
    ChildWindowExpansionAgent,
    ChunkExpansionDecision,
    clamp_decision,
)
from services.ai_rag_engine.app.turath_rag.retrieval.neighbor_expander import (
    TurathNeighborExpander,
)
from services.ai_rag_engine.app.turath_rag.retrieval.result_fusion import ResultFusion
from services.ai_rag_engine.app.turath_rag.storage.qdrant_client_manager import (
    TurathQdrantManager,
)


class _FakeQdrantClient:
    def __init__(self):
        self.created = []

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.created.append((collection_name, field_name, field_schema))


class ExpansionAgentAndScoresTests(unittest.TestCase):
    def test_payload_indices_include_prev_and_next_chunk_ids(self):
        manager = object.__new__(TurathQdrantManager)
        manager.client = _FakeQdrantClient()
        manager._setup_payload_indices("c1_zad_fiqh")
        created = {name: schema for col, name, schema in manager.client.created if col == "c1_zad_fiqh"}
        self.assertEqual(created.get("child_index"), models.PayloadSchemaType.INTEGER)
        self.assertEqual(created.get("previous_chunk_id"), models.PayloadSchemaType.KEYWORD)
        self.assertEqual(created.get("next_chunk_id"), models.PayloadSchemaType.KEYWORD)

    def test_result_fusion_preserves_dense_and_sparse_scores(self):
        dense = [{"chunk_id": "c1", "score": 0.88, "dense_score": 0.88}]
        sparse = [{"chunk_id": "c1", "score": 12.4, "sparse_score": 12.4}]
        fused = ResultFusion.rrf_merge([dense, sparse], k=60, top_n=5)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["dense_score"], 0.88)
        self.assertEqual(fused[0]["sparse_score"], 12.4)
        self.assertAlmostEqual(fused[0]["rrf_score"], 2.0 / 61.0, places=6)

    def test_clamp_decision_supports_drop_and_caps_steps_at_4(self):
        dec_over = ChunkExpansionDecision(chunk_id="c1", direction="next", steps=4, reason="incomplete end")
        clamped = clamp_decision(dec_over, max_steps=4)
        self.assertEqual(clamped["direction"], "next")
        self.assertEqual(clamped["steps"], 4)

        dec_drop = ChunkExpansionDecision(chunk_id="c2", direction="drop", steps=2, reason="not relevant")
        clamped_drop = clamp_decision(dec_drop, max_steps=4)
        self.assertEqual(clamped_drop["direction"], "drop")
        self.assertEqual(clamped_drop["steps"], 0)

    def test_expansion_agent_fallback_when_providers_fail(self):
        # No automatic expansion: when the agent cannot decide, centers are kept as-is.
        agent = ChildWindowExpansionAgent(max_steps=4, timeout_seconds=1.0)
        agent._invoke_provider = AsyncMock(return_value=None)
        chunks = [{"chunk_id": "c1", "fallback_content": "نص تجريبي"}]
        decisions = asyncio.run(agent.decide("سؤال؟", chunks))
        self.assertEqual(decisions["c1"]["direction"], "keep")
        self.assertEqual(decisions["c1"]["steps"], 0)
        self.assertEqual(decisions["c1"]["reason"], "agent_unavailable_keep_center")

    def test_agent_failure_does_not_auto_expand(self):
        agent = ChildWindowExpansionAgent(max_steps=4, timeout_seconds=1.0)
        agent._invoke_provider = AsyncMock(return_value=None)
        chunks = [{"chunk_id": "c1", "fallback_content": "نص"}]
        decisions = asyncio.run(
            agent.decide_round("سؤال؟", chunks, round_num=1, timeout_override=0.5)
        )
        self.assertEqual(decisions["c1"]["direction"], "keep")
        self.assertEqual(decisions["c1"]["steps"], 0)

    def test_neighbor_expander_directional_scroll_ranges(self):
        async def _run():
            fake_async = MagicMock()
            fake_async.scroll = AsyncMock(return_value=([], None))
            fake_mgr = MagicMock()
            fake_mgr.async_client = fake_async
            expander = TurathNeighborExpander(cluster_managers={"cluster_1": fake_mgr}, max_neighbor_span=12)
            center = {
                "chunk_id": "c5",
                "parent_id": "p1",
                "child_index": 5,
                "collection": "c1_zad_fiqh",
                "fallback_content": "[ص: 10] نص",
            }
            await expander._scroll_neighbors(center, neighbors=2, direction="prev")
            rng_prev = fake_async.scroll.call_args_list[0].kwargs["scroll_filter"].must[1].range
            self.assertEqual((rng_prev.gte, rng_prev.lte), (3, 5))

            fake_async.scroll.reset_mock()
            await expander._scroll_neighbors(center, neighbors=2, direction="next")
            rng_next = fake_async.scroll.call_args_list[0].kwargs["scroll_filter"].must[1].range
            self.assertEqual((rng_next.gte, rng_next.lte), (5, 7))

        asyncio.run(_run())

    def test_retriever_drops_irrelevant_deduplicates_neighbors_and_loops_boundary_only(self):
        def _chunk(cid, idx, page, text):
            return {
                "chunk_id": cid,
                "parent_id": "p1",
                "book_id": 100,
                "child_index": idx,
                "child_start_page": page,
                "child_end_page": page,
                "start_page": page,
                "rrf_score": 0.9 - idx * 0.01,
                "fallback_content": f"[ص: {page}] {text}",
                "metadata": {"book_title": "كتاب", "author": "مؤلف"},
                "collection": "c1_zad_fiqh",
            }

        c1 = _chunk("c1", 1, 1, "مقطع أول")
        c2 = _chunk("c2", 2, 2, "مقطع ثاني")
        c3 = _chunk("c3", 3, 3, "مقطع ثالث غير مهم")
        c4 = _chunk("c4", 4, 4, "تتمة أولى")

        fake_searcher = MagicMock()
        fake_searcher.resolve_target_collections.return_value = ["c1_zad_fiqh"]
        fake_searcher.search_collections = AsyncMock(return_value=[[c1, c2, c3]])

        fake_expander = MagicMock()
        fake_expander.expand = AsyncMock(
            return_value={
                "source": "qdrant",
                "text": "",
                "chunk_ids": ["c1", "c2", "c4"],
                "chunks": [c1, c2, c4],  # c2 is already in selected -> must NOT duplicate into c1
                "pages": [1, 2, 4],
            }
        )

        round_calls = []

        async def _fake_decide_round(query, chunks, round_num=1, **kwargs):
            round_calls.append((round_num, [c["chunk_id"] for c in chunks]))
            if round_num == 1:
                return {
                    "c1": {"chunk_id": "c1", "direction": "next", "steps": 1, "reason": "needs next"},
                    "c2": {"chunk_id": "c2", "direction": "keep", "steps": 0, "reason": "ok"},
                    "c3": {"chunk_id": "c3", "direction": "drop", "steps": 0, "reason": "irrelevant"},
                }
            # Round 2 should ONLY receive the newly fetched boundary chunk c4
            return {"c4": {"chunk_id": "c4", "direction": "keep", "steps": 0, "reason": "complete"}}

        fake_agent = MagicMock()
        fake_agent.decide_round = AsyncMock(side_effect=_fake_decide_round)

        retriever = TurathChildWindowRetriever(
            cluster_managers={},
            searcher=fake_searcher,
            expander=fake_expander,
            expansion_agent=fake_agent,
        )

        with patch("services.ai_rag_engine.app.turath_rag.retrieval.child_window_retriever.settings") as mock_settings:
            mock_settings.CHILD_WINDOW_TOP_N = 6
            mock_settings.CHILD_WINDOW_CANDIDATES = 24
            mock_settings.CHILD_WINDOW_SCORE_RATIO = 0.5
            mock_settings.MAX_EXPANSION_STEPS = 4
            mock_settings.EXPANSION_AGENT_TOTAL_TIMEOUT_SECONDS = 10.0

            windows = asyncio.run(
                retriever.retrieve(query="سؤال", dense_query=[0.1, 0.2], domain="فقه")
            )

        # c3 was dropped; only c1 and c2 windows remain
        self.assertEqual([w.chunk_id for w in windows], ["c1", "c2"])
        # c2 was NOT duplicated inside c1's expanded chunk list
        w1 = windows[0]
        self.assertNotIn("c2", w1.metadata["window_chunk_ids"])
        self.assertIn("c4", w1.metadata["window_chunk_ids"])
        # Round 2 inspected only the new boundary chunk c4 (not c1, c2, c3)
        self.assertEqual(round_calls, [(1, ["c1", "c2", "c3"]), (2, ["c4"])])


if __name__ == "__main__":
    unittest.main()
