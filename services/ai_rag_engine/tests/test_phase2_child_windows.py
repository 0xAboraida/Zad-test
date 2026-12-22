"""Phase 2 regression tests: child-window selection, assembly and routing keys.

Run from the repository root:
    python -m unittest discover -s services/ai_rag_engine/tests -t . -v
"""

import unittest
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from services.ai_rag_engine.app.config.engine_runtime import (
    EngineRuntimeManager,
    VALID_RETRIEVAL_MODES,
    engine_manager,
)
from services.ai_rag_engine.app.models.schemas import ChatRequest, ChatResponse
from services.ai_rag_engine.app.pipeline.generation.citations import (
    prepare_citations_payloads,
)
from services.ai_rag_engine.app.pipeline.generation.llm_service import LLMService
from services.ai_rag_engine.app.pipeline.generation.prompt_builder import (
    build_context_string,
)
from services.ai_rag_engine.app.pipeline.retrieval.child_windows import (
    select_best_windows,
)
from services.ai_rag_engine.app.pipeline.retrieval.retrieved_window import (
    RetrievedWindow,
)
from services.ai_rag_engine.app.turath_rag.retrieval.child_window_retriever import (
    TurathChildWindowRetriever,
    build_turath_window,
)
from services.ai_rag_engine.app.turath_rag.retrieval.collection_search import (
    map_qdrant_point,
)
from services.ai_rag_engine.app.turath_rag.retrieval.neighbor_expander import (
    TurathNeighborExpander,
)


def _center(chunk_id: str = "turath_c_1234_240_1_2", score: float = 0.9) -> dict:
    return {
        "chunk_id": chunk_id,
        "parent_id": "turath_p_1234_240_1",
        "book_id": 1234,
        "child_index": 2,
        "start_page": 240,
        "end_page": 248,
        "child_start_page": 245,
        "child_end_page": 246,
        "snippet": "النص المطابق من الشِلد",
        "chapter_title": "باب الأذان",
        "hierarchy": ["كتاب الصلاة", "باب الأذان"],
        "fallback_content": "[ص: 245]\nالنص المطابق من الشِلد\n[ص: 246]\nتكملة",
        "rrf_score": score,
        "score": 0.8,
        "collection": "c1_zad_fiqh_hanbali_1",
        "metadata": {
            "book_title": "المغني",
            "author": "ابن قدامة",
            "author_death": "ت 620هـ",
            "category": "الفقه",
            "sub_category": "الحنابلة",
            "madhhab": "حنبلي",
            "chapter_url": "https://app.turath.io/book/1234?page=240",
        },
    }


class ChildWindowSelectionTests(unittest.TestCase):
    def test_selects_top_n_above_relative_threshold_and_dedupes(self):
        candidates = [
            {"chunk_id": "a", "rrf_score": 0.032},
            {"chunk_id": "b", "rrf_score": 0.030},
            {"chunk_id": "a", "rrf_score": 0.010},  # duplicate, lower score ignored
            {"chunk_id": "c", "rrf_score": 0.020},
            {"chunk_id": "d", "rrf_score": 0.010},
        ]
        selected = select_best_windows(candidates, top_n=3, score_ratio=0.7)
        self.assertEqual([c["chunk_id"] for c in selected], ["a", "b"])
        self.assertEqual(candidates[0]["rrf_score"], 0.032)

    def test_always_keeps_best_candidate(self):
        selected = select_best_windows(
            [{"chunk_id": "a", "score": 1.0}, {"chunk_id": "b", "score": 0.1}],
            top_n=5,
            score_ratio=0.7,
        )
        self.assertEqual([c["chunk_id"] for c in selected], ["a"])

    def test_keeps_distinct_chunks_from_same_parent_for_multi_page_citations(self):
        candidates = [
            {"chunk_id": "page_10", "parent_id": "p1", "rrf_score": 0.9},
            {"chunk_id": "page_20", "parent_id": "p1", "rrf_score": 0.8},
        ]
        selected = select_best_windows(candidates, top_n=2, score_ratio=0.7)
        self.assertEqual([c["chunk_id"] for c in selected], ["page_10", "page_20"])

    def test_handles_empty_candidates(self):
        self.assertEqual(select_best_windows([], top_n=6, score_ratio=0.7), [])


class ChildWindowAssemblyTests(unittest.TestCase):
    def test_build_window_maps_exact_page_snippet_and_metadata(self):
        expansion = {
            "source": "qdrant",
            "text": "[ص: 244]\nسابق\n\n[ص: 245]\nالنص المطابق من الشِلد\n\n[ص: 246]\nلاحق",
            "chunk_ids": ["prev", "turath_c_1234_240_1_2", "next"],
        }
        window = build_turath_window(
            center=_center(),
            expansion=expansion,
            fallback_domain="فقه",
            fallback_madhhab="حنبلي",
        )

        self.assertIsInstance(window, RetrievedWindow)
        self.assertEqual(window.page_start, 245)
        self.assertEqual(window.page_end, 246)
        self.assertEqual(window.chunk_id, "turath_c_1234_240_1_2")
        self.assertEqual(window.snippet, "النص المطابق من الشِلد")
        self.assertEqual(window.neighbor_chunk_ids, ["prev", "next"])
        self.assertEqual(window.metadata["book_id"], 1234)
        self.assertEqual(window.metadata["page_id"], 245)
        # Window text also contains the neighbour page [ص: 244], which the LLM
        # legitimately sees and may cite, so it must be an allowed page too.
        self.assertEqual(window.metadata["citation_pages"], [244, 245, 246])
        self.assertEqual(window.metadata["matched_page"], 245)
        self.assertEqual(window.metadata["engine"], "turath_child_windows")
        self.assertEqual(window.metadata["retrieval_mode"], "child_windows")
        self.assertEqual(window.metadata["window_source"], "qdrant")
        self.assertEqual(
            window.metadata["source_url"],
            "/library?book=1234&page=245",
        )

    def test_window_citation_matches_existing_payload_contract(self):
        window = build_turath_window(
            center=_center(),
            expansion={
                "source": "cdn",
                "text": "[ص: 245]\nالنص المطابق من الشِلد",
                "chunk_ids": [],
            },
        )
        citations, context = prepare_citations_payloads([window])
        cit = citations["cit_1"]

        self.assertEqual(cit["page_id"], 245)
        self.assertEqual(cit["start_page"], 245)
        self.assertEqual(cit["end_page"], 246)
        self.assertEqual(cit["book_id"], 1234)
        self.assertEqual(cit["snippet"], "النص المطابق من الشِلد")
        self.assertEqual(cit["chunk_id"], "turath_c_1234_240_1_2")
        self.assertEqual(cit["parent_id"], "turath_p_1234_240_1")
        self.assertEqual(cit["engine"], "turath_child_windows")
        self.assertEqual(cit["source_type"], "book")
        self.assertEqual(cit["hierarchy"], "كتاب الصلاة > باب الأذان")
        self.assertEqual(cit["chapter_title"], "باب الأذان")
        self.assertEqual(context[0]["page_id"], 245)
        self.assertEqual(context[0]["snippet"], "النص المطابق من الشِلد")

    def test_prompt_includes_page_markers_and_requires_page_qualified_citations(self):
        window = build_turath_window(
            center=_center(),
            expansion={"source": "center", "text": _center()["fallback_content"], "chunk_ids": []},
        )

        context = build_context_string([window])
        self.assertIn("صفحات الدليل المتاحة للاستشهاد بهذا المصدر: 245, 246", context)
        from services.ai_rag_engine.app.pipeline.generation.prompt_builder import build_prompt

        prompt = build_prompt("ما الدليل؟", "فقه", [window])
        self.assertIn("[[cite:", prompt)
        self.assertIn("[[cite:1@17,18;3@42]]", prompt[prompt.index("مثال:"):])
        self.assertIn("لا تخمّن صفحة", prompt)
        # Child-window compatibility addendum is additive; base prompt is intact.
        self.assertIn("مسار النوافذ النصية", prompt)
        self.assertIn("[[cite:1@245,246]]", prompt)
        self.assertIn("صفحات الدليل المتاحة للاستشهاد بهذا المصدر: 245, 246", context)

    def test_page_qualified_citations_are_validated_and_mapped_per_page(self):
        window = build_turath_window(
            center=_center(),
            expansion={"source": "center", "text": _center()["fallback_content"], "chunk_ids": []},
        )
        all_citations, context = prepare_citations_payloads([window])

        result = LLMService()._finalize_generation_output(
            "الدليل الأول.\n[[cite:1@245]]\n\nالدليل الآخر.\n[[cite:1@246]]\n\nالخاطئ.\n[[cite:1@999]]",
            all_citations,
            context,
            current_llm_model=None,
            input_tokens=0,
            domain="فقه",
            response_mode="summary",
        )

        self.assertEqual(result["answer"], "الدليل الأول.\n\nالدليل الآخر.\n\nالخاطئ.")
        self.assertEqual(len(result["paragraphs"]), 3)
        self.assertEqual(result["paragraphs"][0]["citation_ids"], ["cit_1"])
        self.assertEqual(result["paragraphs"][1]["citation_ids"], ["cit_2"])
        self.assertEqual(result["paragraphs"][2]["citation_ids"], [])
        self.assertEqual(result["citations"]["cit_1"]["page_id"], 245)
        self.assertEqual(result["citations"]["cit_2"]["page_id"], 246)
        self.assertEqual(result["citations"]["cit_2"]["start_page"], 246)
        self.assertEqual(result["citations"]["cit_2"]["end_page"], 246)
        self.assertIn("page=246", result["citations"]["cit_2"]["source_url"])

    def test_neighbour_page_citation_is_accepted_when_marker_is_in_window(self):
        window = build_turath_window(
            center=_center(),
            expansion={
                "source": "qdrant",
                "text": "[ص: 244]\nسابق\n\n[ص: 245]\nالنص المطابق من الشِلد\n\n[ص: 246]\nلاحق",
                "chunk_ids": ["prev", "turath_c_1234_240_1_2", "next"],
            },
        )
        all_citations, context = prepare_citations_payloads([window])

        result = LLMService()._finalize_generation_output(
            "الدليل من الصفحة المجاورة.\n[[cite:1@244]]",
            all_citations,
            context,
            current_llm_model=None,
            input_tokens=0,
            domain="فقه",
            response_mode="summary",
        )

        self.assertEqual(result["answer"], "الدليل من الصفحة المجاورة.")
        self.assertEqual(result["citations"]["cit_1"]["page_id"], 244)
        self.assertEqual(result["citations"]["cit_1"]["start_page"], 244)
        self.assertIn("page=244", result["citations"]["cit_1"]["source_url"])

    def test_same_chapter_windows_keep_separate_exact_page_citations(self):
        first_center = _center("turath_c_1234_240_1_2")
        first_center.update(
            {
                "child_start_page": 245,
                "child_end_page": 245,
                "fallback_content": "[ص: 245]\nالدليل الأول من الصفحة.",
                "snippet": "الدليل الأول من الصفحة.",
            }
        )
        second_center = _center("turath_c_1234_240_1_4")
        second_center.update(
            {
                "child_start_page": 247,
                "child_end_page": 247,
                "fallback_content": "[ص: 247]\nالدليل الثاني من صفحة أخرى.",
                "snippet": "الدليل الثاني من صفحة أخرى.",
            }
        )

        first_window = build_turath_window(
            first_center,
            {"source": "center", "text": first_center["fallback_content"], "chunk_ids": []},
        )
        second_window = build_turath_window(
            second_center,
            {"source": "center", "text": second_center["fallback_content"], "chunk_ids": []},
        )
        citations, _ = prepare_citations_payloads([first_window, second_window])

        self.assertEqual(len(citations), 2)
        self.assertEqual(citations["cit_1"]["parent_id"], citations["cit_2"]["parent_id"])
        self.assertEqual(citations["cit_1"]["page_id"], 245)
        self.assertEqual(citations["cit_2"]["page_id"], 247)
        self.assertNotEqual(citations["cit_1"]["chunk_id"], citations["cit_2"]["chunk_id"])

    def test_window_falls_back_to_child_page_range_without_markers(self):
        center = _center()
        center["fallback_content"] = "نص قديم بلا علامات صفحات"
        window = build_turath_window(
            center=center,
            expansion={"source": "center", "text": "نص قديم", "chunk_ids": []},
        )
        self.assertEqual(window.page_start, 245)
        self.assertEqual(window.page_end, 246)
        self.assertTrue(window.snippet)

    def test_map_qdrant_point_exposes_child_index_and_existing_fields(self):
        class _Point:
            id = "uuid-1"
            score = 0.5
            payload = {
                "chunk_id": "turath_c_1",
                "previous_chunk_id": "turath_c_1_prev",
                "next_chunk_id": "turath_c_1_next",
                "parent_id": "turath_p_1",
                "book_id": 1,
                "child_index": 3,
                "start_page": 10,
                "end_page": 20,
                "content": "[ص: 12]\nنص",
                "metadata": {"book_title": "كتاب"},
            }

        mapped = map_qdrant_point(_Point(), "col")
        self.assertEqual(mapped["chunk_id"], "turath_c_1")
        self.assertEqual(mapped["previous_chunk_id"], "turath_c_1_prev")
        self.assertEqual(mapped["next_chunk_id"], "turath_c_1_next")
        self.assertEqual(mapped["child_index"], 3)
        self.assertEqual(mapped["fallback_content"], "[ص: 12]\nنص")
        self.assertEqual(mapped["collection"], "col")

    def test_neighbor_expander_marker_and_page_helpers(self):
        text = "[ص: 7]\nنص"
        self.assertEqual(
            TurathNeighborExpander._ensure_page_marker(text, 7),
            text,
        )
        self.assertEqual(
            TurathNeighborExpander._ensure_page_marker("نص", 7),
            "[ص: 7]\nنص",
        )
        self.assertEqual(
            TurathNeighborExpander._center_pages(
                {"fallback_content": "[ص: 11]\nنص\n[ص: 12]\nنص"}
            ),
            (11, 12),
        )

    def test_cdn_fallback_text_keeps_page_markers(self):
        class _FakeParentFetcher:
            async def fetch_pages_window(self, book_id, low, high):
                return [(244, "نص سابق"), (245, "نص مطابق"), (246, "نص لاحق")]

        expander = TurathNeighborExpander(
            cluster_managers={},
            parent_fetcher=_FakeParentFetcher(),
        )
        import asyncio

        result = asyncio.run(expander._fetch_cdn_window(_center(), neighbors=1))
        self.assertIsNotNone(result)
        self.assertIn("[ص: 244]", result["text"])
        self.assertIn("[ص: 245]", result["text"])
        self.assertIn("[ص: 246]", result["text"])


class _FakeSearcher:
    def __init__(self, candidates):
        self._candidates = candidates
        self.calls = []

    def resolve_target_collections(self, **kwargs):
        return ["c1_zad_fiqh_hanbali_1"]

    async def search_collections(self, collections, **kwargs):
        self.calls.append((collections, kwargs))
        return [self._candidates]


class _FakeExpander:
    def __init__(self):
        self.expanded = []

    async def expand(self, center, neighbors=0, direction="both"):
        self.expanded.append((center["chunk_id"], neighbors, direction))
        return {
            "source": "qdrant",
            "text": f"[ص: 245]\n{center.get('fallback_content', '')}",
            "chunk_ids": [center["chunk_id"]],
        }


class _FakeExpansionAgent:
    def __init__(self, decision=None):
        self._decision = decision or {"direction": "both", "steps": 1, "reason": "needs context"}

    async def decide_round(self, query, chunks, **kwargs):
        return {
            str(c.get("chunk_id")): {
                "chunk_id": str(c.get("chunk_id")),
                **self._decision,
            }
            for c in chunks
            if c.get("chunk_id")
        }


class ChildWindowRetrieverTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieve_selects_and_expands_candidates(self):
        candidates = [
            _center(f"good_{i}", score=1.0 - i * 0.05)
            for i in range(8)
        ]
        for i, candidate in enumerate(candidates):
            candidate["parent_id"] = f"turath_p_{i}"
        searcher = _FakeSearcher(candidates)
        expander = _FakeExpander()
        retriever = TurathChildWindowRetriever(
            cluster_managers={},
            searcher=searcher,
            expander=expander,
            expansion_agent=_FakeExpansionAgent(),
        )

        windows = await retriever.retrieve(
            query="سؤال",
            dense_query=[0.0],
            sparse_query=None,
            domain="فقه",
            madhhab="حنبلي",
            book_id=1234,
        )

        # top_n=6 from fused candidates (0.7 ratio keeps all 8 RRF-ranked candidates)
        self.assertEqual(len(windows), 6)
        self.assertEqual(len(expander.expanded), 6)
        self.assertTrue(all(w.chunk_id.startswith("good_") for w in windows))
        self.assertEqual(searcher.calls[0][1]["book_id"], 1234)
        self.assertEqual(searcher.calls[0][1]["madhhab"], "حنبلي")


class RetrievalModeContractTests(unittest.TestCase):
    def test_container_env_overrides_persisted_mode_at_startup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.json"
            config_path.write_text(
                json.dumps({"engine_mode": "auto", "retrieval_mode": "child_windows"}),
                encoding="utf-8",
            )
            with (
                patch("services.ai_rag_engine.app.config.engine_runtime.CONFIG_FILE", config_path),
                patch.dict(os.environ, {"RAG_RETRIEVAL_MODE": "parent"}),
            ):
                manager = EngineRuntimeManager()
            self.assertEqual(manager.get_retrieval_mode(), "parent")

    def test_runtime_switch_updates_mode_without_restarting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.json"
            with (
                patch("services.ai_rag_engine.app.config.engine_runtime.CONFIG_FILE", config_path),
                patch.dict(os.environ, {"RAG_RETRIEVAL_MODE": "parent"}),
            ):
                manager = EngineRuntimeManager()
                result = manager.set_retrieval_mode("child_windows")
                self.assertEqual(manager.get_retrieval_mode(), "child_windows")
                self.assertEqual(result["active_retrieval_mode"], "child_windows")
                self.assertEqual(
                    json.loads(config_path.read_text(encoding="utf-8"))["retrieval_mode"],
                    "child_windows",
                )

    def test_chat_request_retrieval_mode_is_optional_and_backward_compatible(self):
        legacy = ChatRequest(query="ما حكم؟", domain=1)
        self.assertIsNone(legacy.retrieval_mode)

        explicit = ChatRequest(
            query="ما حكم؟",
            domain=1,
            preferred_engine="turath",
            retrieval_mode="child_windows",
        )
        self.assertEqual(explicit.retrieval_mode, "child_windows")

    def test_chat_response_exposes_retrieval_mode_used(self):
        response = ChatResponse(
            answer="نص",
            retrieval_mode_used="child_windows",
        )
        dumped = response.model_dump(exclude_none=True)
        self.assertEqual(dumped["retrieval_mode_used"], "child_windows")

    def test_runtime_retrieval_mode_defaults_to_valid_parent_or_child(self):
        self.assertIn(engine_manager.get_retrieval_mode(), VALID_RETRIEVAL_MODES)
        self.assertIn("parent", VALID_RETRIEVAL_MODES)
        status = engine_manager.get_status()
        self.assertIn("retrieval_mode", status)
        self.assertIn("valid_retrieval_modes", status)


if __name__ == "__main__":
    unittest.main()
