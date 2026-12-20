"""test_phase6_fatwa_mcp.py
-------------------------
Unit tests for Phase 6: External Fatwa Tools layer (IslamWeb, IslamQA, Ibn Baz, Ibn Uthaymeen).
Tests normalizer, client caching, rate limiting, and graceful degradation behind ENABLE_FATWA_MCP.
"""

import unittest
from unittest.mock import AsyncMock, patch

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.integrations.fatwa_mcp.client import HttpToolClient, TTLCache
from services.ai_rag_engine.app.integrations.fatwa_mcp.normalizer import (
    dedupe_fatwa_items,
    normalize_fatwa_item,
    strip_html,
)
from services.ai_rag_engine.app.integrations.fatwa_mcp.service import (
    FatwaService,
    fatwa_item_to_parent,
)
from services.ai_rag_engine.app.integrations.fatwa_mcp.tools import (
    DEFAULT_FATWA_SOURCES,
    FatwaSource,
    FatwaTool,
    parse_fatwa_html,
)
from services.ai_rag_engine.app.pipeline.generation.citations import prepare_citations_payloads
from services.ai_rag_engine.app.pipeline.generation.prompt_builder import build_context_string


class TestFatwaNormalizer(unittest.TestCase):
    def test_strip_html(self):
        html = "<p>السلام <b>عليكم</b> ورحمة الله</p>"
        self.assertEqual(strip_html(html), "السلام عليكم ورحمة الله")
        self.assertEqual(strip_html(None), "")

    def test_normalize_fatwa_item(self):
        raw = {
            "title": "حكم صلاة الوتر",
            "url": "/fatwa/123",
            "answer": "<p>صلاة الوتر سنة مؤكدة عند جمهور الفقهاء.</p>",
            "scholar": "الشيخ ابن عثيمين",
            "date": "2024-01-01",
        }
        item = normalize_fatwa_item(
            raw,
            source="ibn_uthaymeen",
            source_label="موقع ابن عثيمين",
            base_url="https://binothaimeen.net",
        )
        self.assertIsNotNone(item)
        self.assertEqual(item["title"], "حكم صلاة الوتر")
        self.assertEqual(item["url"], "https://binothaimeen.net/fatwa/123")
        self.assertEqual(item["source_type"], "fatwa")
        self.assertEqual(item["scholar"], "الشيخ ابن عثيمين")
        self.assertIn("سنة مؤكدة", item["snippet"])

    def test_dedupe_fatwa_items(self):
        items = [
            {"url": "https://islamqa.info/ar/1", "title": "مسألة 1", "source": "islamqa"},
            {"url": "https://islamqa.info/ar/1", "title": "مسألة 1 مكررة", "source": "islamqa"},
            {"url": "https://islamweb.net/1", "title": "مسألة 2", "source": "islamweb"},
        ]
        deduped = dedupe_fatwa_items(items)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["url"], "https://islamqa.info/ar/1")
        self.assertEqual(deduped[1]["url"], "https://islamweb.net/1")


class TestFatwaClientAndCache(unittest.TestCase):
    def test_ttl_cache_expiration(self):
        cache = TTLCache(max_size=2)
        cache.set(("k1",), "v1", ttl=0.15)
        self.assertEqual(cache.get(("k1",)), "v1")
        import time
        time.sleep(0.25)
        self.assertIsNone(cache.get(("k1",)))

    def test_ttl_cache_eviction(self):
        cache = TTLCache(max_size=2)
        cache.set(("k1",), "v1", ttl=10)
        cache.set(("k2",), "v2", ttl=10)
        cache.set(("k3",), "v3", ttl=10)
        self.assertIsNone(cache.get(("k1",)))
        self.assertEqual(cache.get(("k2",)), "v2")
        self.assertEqual(cache.get(("k3",)), "v3")


class TestFatwaHtmlParsing(unittest.TestCase):
    def test_parse_fatwa_html_cards(self):
        source = DEFAULT_FATWA_SOURCES[0]  # islamweb
        html = """
        <html>
            <body>
                <div class="result-item">
                    <a href="/fatwa/999">حكم قراءة سورة الكهف يوم الجمعة</a>
                    <p>يستحب قراءة سورة الكهف يوم الجمعة وليلتها لورود الأحاديث في ذلك.</p>
                </div>
            </body>
        </html>
        """
        items = parse_fatwa_html(html, source, limit=2)
        self.assertEqual(len(items), 1)
        self.assertIn("حكم قراءة سورة الكهف", items[0]["title"])
        self.assertEqual(items[0]["url"], "https://www.islamweb.net/fatwa/999")
        self.assertIn("يستحب قراءة", items[0]["snippet"])


class TestFatwaServiceIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_fatwa_flag_off_returns_empty(self):
        with patch.object(settings, "ENABLE_FATWA_MCP", False):
            service = FatwaService()
            results = await service.search("حكم صلاة الضحى")
            self.assertEqual(results, [])

    async def test_fatwa_flag_on_converts_to_retrieved_parents(self):
        mock_tool = FatwaTool(
            FatwaSource(
                name="test_site",
                label="موقع تجريبي",
                scholar="الشيخ التجريبي",
                base_url="https://example.test",
                search_url="https://example.test/search?q={query}",
            )
        )
        mock_tool.search = AsyncMock(return_value=[
            {
                "title": "حكم التورك في الصلاة",
                "url": "https://example.test/f/1",
                "scholar": "الشيخ التجريبي",
                "date": "1445 هـ",
                "snippet": "التورك مسنون في التشهد الأخير من الصلاة الثلاثية أو الرباعية.",
                "source": "test_site",
                "source_label": "موقع تجريبي",
                "source_type": "fatwa",
            }
        ])

        with patch.object(settings, "ENABLE_FATWA_MCP", True):
            service = FatwaService(tools=[mock_tool])
            results = await service.search("التورك في الصلاة")
            self.assertEqual(len(results), 1)
            parent = results[0]
            self.assertEqual(parent.metadata["source_type"], "fatwa")
            self.assertEqual(parent.metadata["source_url"], "https://example.test/f/1")

            # Check prompt context string formatting
            context_str = build_context_string([parent])
            self.assertIn("نوع المصدر: فتوى خارجية موثقة", context_str)
            self.assertIn("التورك مسنون", context_str)

            # Check citation payload mapping
            citations, contexts = prepare_citations_payloads([parent])
            self.assertIn("cit_1", citations)
            cit = citations["cit_1"]
            self.assertEqual(cit["source_type"], "fatwa")
            self.assertEqual(cit["source_url"], "https://example.test/f/1")
            self.assertIn("التورك مسنون", cit["snippet"])


if __name__ == "__main__":
    unittest.main()
