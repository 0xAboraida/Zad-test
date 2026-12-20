"""Phase 0 regression tests: page-level citations, target_page and page markers.

Run from the repository root:
    python -m unittest discover -s services/ai_rag_engine/tests -t . -v
"""

import unittest

from services.ai_rag_engine.app.pipeline.generation.citations import (
    prepare_citations_payloads,
)
from services.ai_rag_engine.app.pipeline.generation.prompt_builder import (
    build_context_string,
)
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent
from services.ai_rag_engine.app.turath_rag.ingestion.heading_slicer import (
    TurathHeadingAnchorSlicer,
)
from services.ai_rag_engine.app.turath_rag.ingestion.chunk_metadata import (
    build_child_metadata,
    build_snippet,
    resolve_child_page_range,
)
from services.ai_rag_engine.app.turath_rag.models import TurathBookMeta
from services.ai_rag_engine.app.turath_rag.reader_links import build_zad_reader_url
from services.ai_rag_engine.app.turath_rag.retrieval.fanout_retriever import (
    TurathFanoutRetriever,
)


class CitationMappingTests(unittest.TestCase):
    def test_turath_parent_maps_page_and_snippet(self):
        parent = RetrievedParent(
            parent_id="turath_p_1234_240_0",
            content="نص مُشكَّل مختصر",
            original_content="نص مُشكَّل مختصر",
            metadata={
                "book_title": "المغني",
                "author": "ابن قدامة",
                "book_id": 1234,
                "start_page": 240,
                "end_page": 248,
                "page_id": 245,
                "hierarchy": ["كتاب الصلاة", "باب الأذان"],
                "source_url": "https://app.turath.io/book/1234?page=245",
                "engine": "turath_stateless",
            },
            best_child_score=0.9,
            triggered_by=["turath_c_1234_240_0_3"],
        )

        citations, context = prepare_citations_payloads([parent])
        cit = citations["cit_1"]

        self.assertEqual(cit["page_id"], 245)
        self.assertEqual(cit["start_page"], 240)
        self.assertEqual(cit["end_page"], 248)
        self.assertEqual(cit["book_id"], 1234)
        self.assertEqual(cit["snippet"], "نص مُشكَّل مختصر")
        self.assertEqual(cit["chunk_id"], "turath_c_1234_240_0_3")
        self.assertEqual(cit["parent_id"], "turath_p_1234_240_0")
        self.assertEqual(cit["engine"], "turath_stateless")
        self.assertEqual(cit["source_type"], "book")
        self.assertEqual(cit["hierarchy"], "كتاب الصلاة > باب الأذان")
        self.assertEqual(context[0]["page_id"], 245)
        self.assertEqual(context[0]["snippet"], "نص مُشكَّل مختصر")

    def test_mongo_parent_keeps_legacy_fields(self):
        long_text = " ".join(["كلمة"] * 300)
        parent = RetrievedParent(
            parent_id="mongo_parent_1",
            content=long_text,
            original_content=long_text,
            metadata={
                "book_title": "زاد المستقنع",
                "part": 2,
                "page_id": 88,
                "madhhab": "حنبلي",
            },
            best_child_score=0.8,
        )

        citations, _ = prepare_citations_payloads([parent])
        cit = citations["cit_1"]

        self.assertEqual(cit["part"], "2")
        self.assertEqual(cit["page_id"], 88)
        self.assertEqual(cit["start_page"], 88)
        self.assertEqual(cit["end_page"], 88)
        self.assertEqual(cit["source_type"], "book")
        self.assertLessEqual(len(cit["snippet"]), 401)
        self.assertTrue(cit["snippet"].endswith("…"))

    def test_prompt_context_uses_turath_page(self):
        parent = RetrievedParent(
            parent_id="turath_p_1",
            content="محتوى الحكم",
            original_content="محتوى الحكم",
            metadata={
                "book_title": "المغني",
                "author": "ابن قدامة",
                "start_page": 10,
                "end_page": 12,
                "page_id": 11,
            },
            best_child_score=0.5,
        )

        context = build_context_string([parent])
        self.assertIn("الصفحة: 11", context)
        self.assertIn("من 10 إلى 12", context)


class ChunkMetadataTests(unittest.TestCase):
    def test_zad_reader_link_keeps_book_id_and_page(self):
        self.assertEqual(build_zad_reader_url(803, 517), "/library?book=803&page=517")

    def test_child_page_range_uses_embedded_markers(self):
        text = "[ص: 7]\nنص بداية\n[ص: 8]\nنص تالٍ"
        self.assertEqual(resolve_child_page_range(text, 5, 20), (7, 8))

    def test_child_page_range_falls_back_to_chapter_bounds(self):
        self.assertEqual(resolve_child_page_range("نص بلا علامات", 5, 20), (5, 20))

    def test_snippet_strips_markers_and_truncates_on_word_boundary(self):
        text = "[ص: 9]\n" + " ".join(["كلمة"] * 200)
        snippet = build_snippet(text, max_chars=40)
        self.assertNotIn("[ص:", snippet)
        self.assertTrue(snippet.endswith("…"))
        self.assertLessEqual(len(snippet), 41)

    def test_build_child_metadata_keeps_legacy_and_adds_unified_fields(self):
        meta = TurathBookMeta(
            book_id=123,
            title="المغني",
            author="ابن قدامة",
            author_death="ت 620هـ",
            category="الفقه",
            sub_category="الحنابلة",
            madhhab="حنبلي",
        )
        merged = build_child_metadata(
            book_meta=meta,
            book_id=123,
            child_start_page=45,
            existing={
                "book_id": 123,
                "madhhab": "حنبلي",
                "snippet": "مقتطف",
                "chapter_url": "https://app.turath.io/book/123?page=40",
            },
        )
        self.assertEqual(merged["book_title"], "المغني")
        self.assertEqual(merged["author"], "ابن قدامة")
        self.assertNotIn("book_id", merged)
        self.assertEqual(merged["category"], "الفقه")
        self.assertEqual(merged["source_url"], "/library?book=123&page=45")
        self.assertNotIn("madhhab", merged)
        self.assertNotIn("chapter_url", merged)
        self.assertNotIn("snippet", merged)


class PageMarkerTests(unittest.TestCase):
    def test_extract_page_numbers_supports_arabic_digits_and_dedupes(self):
        text = "بداية [ص: ٤٥] ثم [ص: 46] ثم تكرار [ص: 45]"
        self.assertEqual(TurathHeadingAnchorSlicer.extract_page_numbers(text), [45, 46])

    def test_extract_page_numbers_handles_empty_text(self):
        self.assertEqual(TurathHeadingAnchorSlicer.extract_page_numbers(""), [])
        self.assertEqual(TurathHeadingAnchorSlicer.extract_page_numbers("بلا علامات"), [])

    def test_resolve_target_page_prefers_child_marker(self):
        chunk = {
            "start_page": 100,
            "fallback_content": "نص [ص: 104] المزيد من النص",
        }
        self.assertEqual(TurathFanoutRetriever._resolve_target_page(chunk), 104)

    def test_resolve_target_page_falls_back_to_chapter_start(self):
        chunk = {"start_page": 100, "fallback_content": "نص بلا علامات"}
        self.assertEqual(TurathFanoutRetriever._resolve_target_page(chunk), 100)


if __name__ == "__main__":
    unittest.main()
