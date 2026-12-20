"""test_phase7_salafi_dawah.py
----------------------------
Unit tests for Phase 7: Salafi Da'wah Collection (Registry, Ingestion, Article Batcher,
and Scope Routing).
"""

import unittest
from unittest.mock import MagicMock, patch

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.turath_rag.ingestion.article_batcher import (
    SalafiDawahArticleBatcher,
    clean_article_html,
    chunk_article_text,
    normalize_article,
)
from services.ai_rag_engine.app.turath_rag.ingestion.turath_inspector import (
    TurathBookInspector,
)
from services.ai_rag_engine.app.turath_rag.retrieval.child_window_retriever import (
    build_turath_window,
)
from services.ai_rag_engine.app.turath_rag.retrieval.collection_search import (
    TurathCollectionSearcher,
)
from services.ai_rag_engine.app.turath_rag.storage.collection_registry import (
    TurathCollectionRegistry,
)
from services.ai_rag_engine.app.pipeline.generation.citations import prepare_citations_payloads
from services.ai_rag_engine.app.pipeline.generation.prompt_builder import build_context_string


class TestSalafiDawahIngestion(unittest.TestCase):
    def test_clean_article_html(self):
        html = """
        <html>
            <head><title>صفة صلاة النبي</title></head>
            <body>
                <nav><a href="/">الرئيسية</a></nav>
                <article>
                    <h1>صفة صلاة النبي صلى الله عليه وسلم</h1>
                    <p>كان النبي صلى الله عليه وسلم إذا قام إلى الصلاة استقبل القبلة ورفع يديه.</p>
                    <p>ثم قرأ الفاتحة وسورة من القرآن الكريم.</p>
                </article>
                <footer>جميع الحقوق محفوظة</footer>
            </body>
        </html>
        """
        title, clean_text = clean_article_html(html)
        self.assertEqual(title, "صفة صلاة النبي صلى الله عليه وسلم")
        self.assertNotIn("الرئيسية", clean_text)
        self.assertNotIn("جميع الحقوق محفوظة", clean_text)
        self.assertIn("استقبل القبلة", clean_text)

    def test_chunk_article_text(self):
        # Generate 600 words text
        words = ["كلمة"] * 600
        long_text = " ".join(words)
        chunks = chunk_article_text(long_text, max_words=300, overlap_words=50)
        self.assertGreater(len(chunks), 1)

    def test_turath_chunks_use_300_words_with_50_word_overlap(self):
        words = [f"w{i}" for i in range(700)]
        chunks = TurathBookInspector._chunk_preserving_paragraphs(" ".join(words))
        first_words = chunks[0].split()
        second_words = chunks[1].split()
        self.assertEqual(len(first_words), 300)
        self.assertEqual(first_words[-50:], second_words[:50])

    def test_turath_chunk_carries_active_page_marker_when_window_starts_mid_page(self):
        text = "[ص: 101]\n" + " ".join(f"word{i}" for i in range(300))
        text += "\n[ص: 102]\n" + " ".join(f"next{i}" for i in range(350))
        chunks = TurathBookInspector._chunk_preserving_paragraphs(
            text, max_words=300, overlap_words=50
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[1].startswith("[ص: 101]"))

    def test_normalize_article(self):
        raw = {
            "title": "منهج السلف في الدعوة",
            "html": "<p>الدعوة إلى الله على بصيرة هي سبيل الرسل عليهم السلام.</p>",
            "url": "https://example.com/article/1",
            "author": "الشيخ فلان",
            "tags": ["منهج", "دعوة"],
        }
        normalized = normalize_article(raw)
        self.assertEqual(normalized["title"], "منهج السلف في الدعوة")
        self.assertEqual(normalized["source_type"], "article")
        self.assertEqual(normalized["author"], "الشيخ فلان")
        self.assertEqual(len(normalized["tags"]), 2)
        self.assertIn("على بصيرة", normalized["text"])


class TestSalafiDawahArticleBatcher(unittest.TestCase):
    def test_build_points_generates_dense_vector_and_unified_metadata(self):
        qdrant_mock = MagicMock()
        embedder_mock = MagicMock()
        embedder_mock.embed_documents.return_value = [
            MagicMock(dense=[0.1] * 1024, sparse={10: 0.5, 20: 0.8})
        ]

        batcher = SalafiDawahArticleBatcher(
            qdrant_manager=qdrant_mock,
            embedding_model=embedder_mock,
        )
        article = {
            "title": "أصول في التوحيد",
            "text": "التوحيد هو إفراد الله تعالى بالعبادة، وهو أصل الأصول وأساس الدين.",
            "url": "https://example.com/article/tauhid",
            "author": "الشيخ الألباني",
            "tags": "عقيدة, توحيد",
        }

        points = batcher.build_points(article, collection_name="zad_salafi_dawah")
        self.assertGreaterEqual(len(points), 1)
        point = points[0]
        self.assertEqual(len(point.vector["dense"]), 1024)
        self.assertIsNotNone(point.vector.get("sparse"))
        payload = point.payload
        self.assertEqual(payload["source_type"], "article")
        self.assertEqual(payload["url"], "https://example.com/article/tauhid")
        self.assertEqual(payload["metadata"]["author"], "الشيخ الألباني")
        self.assertIn("عقيدة", payload["metadata"]["tags"])


class TestSalafiDawahRoutingAndScope(unittest.TestCase):
    def test_salafi_scope_resolution_flag_off(self):
        with patch.object(settings, "ENABLE_SALAFI_DAWAH", False):
            colls = TurathCollectionRegistry.get_collections_for_query(
                domain="فقه",
                source_scope="salafi_dawah",
            )
            # Should not resolve to the salafi collection when flag is false
            self.assertNotIn("zad_salafi_dawah", colls)

    def test_salafi_scope_resolution_flag_on(self):
        with patch.object(settings, "ENABLE_SALAFI_DAWAH", True):
            colls = TurathCollectionRegistry.get_collections_for_query(
                domain="فقه",
                source_scope="salafi_dawah",
            )
            self.assertEqual(colls, ["zad_salafi_dawah"])

            searcher_colls = TurathCollectionSearcher.resolve_target_collections(
                domain="فقه",
                source_scope="salafi_dawah",
            )
            self.assertEqual(searcher_colls, ["zad_salafi_dawah"])

    def test_salafi_article_child_window_building_and_citations(self):
        center = {
            "chunk_id": "salafi_article_c_123_1",
            "parent_id": "salafi_article_p_123",
            "fallback_content": "بيان وجوب لزوم السنة والتحذير من البدع والمحدثات.",
            "source_type": "article",
            "source": "شبكة سحاب السلفية",
            "url": "https://sahab.net/article/123",
            "score": 0.89,
            "metadata": {
                "book_title": "وجوب لزوم السنة",
                "author": "الشيخ ربيع المدخلي",
                "source_type": "article",
                "source": "شبكة سحاب السلفية",
                "url": "https://sahab.net/article/123",
                "date": "1440 هـ",
                "tags": ["منهج", "سنة"],
            },
        }
        expansion = {
            "source": "center",
            "text": "بيان وجوب لزوم السنة والتحذير من البدع والمحدثات.",
            "chunk_ids": ["salafi_article_c_123_1"],
        }
        window = build_turath_window(center, expansion)
        self.assertEqual(window.metadata["source_type"], "article")
        self.assertEqual(window.metadata["source_url"], "https://sahab.net/article/123")
        self.assertEqual(window.metadata["source"], "شبكة سحاب السلفية")

        # Check prompt context string formatting for articles
        context_str = build_context_string([window])
        self.assertIn("نوع المصدر: مقال دعوي موثق", context_str)
        self.assertIn("الشيخ ربيع المدخلي", context_str)
        self.assertIn("شبكة سحاب السلفية", context_str)

        # Check citation mapping
        citations, _ = prepare_citations_payloads([window])
        self.assertIn("cit_1", citations)
        cit = citations["cit_1"]
        self.assertEqual(cit["source_type"], "article")
        self.assertEqual(cit["source_url"], "https://sahab.net/article/123")
        self.assertEqual(cit["author"], "الشيخ ربيع المدخلي")


if __name__ == "__main__":
    unittest.main()
