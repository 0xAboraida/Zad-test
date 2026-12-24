"""Tests for the provider-neutral hosted corpus retrieval path."""

import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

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
    """Keep these tests lightweight (no torch/embedding initialization)."""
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

from services.ai_rag_engine.app.config.engine_runtime import engine_manager  # noqa: E402
from services.ai_rag_engine.app.config.settings import settings  # noqa: E402
from services.ai_rag_engine.app.integrations.hosted_corpus import (  # noqa: E402
    BOOK_GENRES,
    GENRE_SLUGS,
    HostedCorpusAuthError,
    HostedCorpusRateLimitError,
    HostedCorpusRetriever,
    HostedPage,
    HostedPassage,
    HostedPassageDetail,
    QafHostedCorpusProvider,
    build_hosted_window,
    normalize_genres,
)
from services.ai_rag_engine.app.pipeline.generation.citation_contract import (  # noqa: E402
    build_structured_citation_response,
)
from services.ai_rag_engine.app.pipeline.generation.citations import (  # noqa: E402
    prepare_citations_payloads,
)


def _passage(
    passage_id="p-1",
    *,
    text="نص المقطع الأول",
    pages=None,
    version_id=21660,
    sequence=10,
    book_title_ar="فيض القدير",
    author_ar="عبد الرؤوف المناوي",
    footnotes="",
):
    pages = pages if pages is not None else [HostedPage(volume="4", page=233)]
    return HostedPassage(
        id=passage_id,
        text=text,
        pages=tuple(pages),
        book_id="31f522f9-b85c-5c78-a8ff-dc48ebce183c",
        book_title="Fayd al-Qadir",
        book_title_ar=book_title_ar,
        author_id=423,
        author_name="Abd al-Rauf al-Munawi",
        author_name_ar=author_ar,
        version_id=version_id,
        sequence_number=sequence,
        url="https://example.invalid/passage/" + passage_id,
        turath_url="https://example.invalid/book/" + str(version_id),
        footnotes=footnotes,
    )


def _search_payload(passage_id="d9335f69-e54b-59ae-a78c-50db734b8d50"):
    return {
        "results": [
            {
                "id": passage_id,
                "title": "Fayd al-Qadir — Abd al-Rauf al-Munawi, vol. 4, p. 233",
                "url": "https://example.invalid/passages/" + passage_id,
                "turathUrl": "https://app.example.invalid/book/21660?print_page=4%2C233",
                "text": "الصبر عند أول صدمة",
                "pages": [{"vol": "4", "page": 233}],
                "book": {
                    "id": "31f522f9-b85c-5c78-a8ff-dc48ebce183c",
                    "title": "Fayd al-Qadir",
                    "titleArabic": "فيض القدير",
                },
                "author": {
                    "id": 423,
                    "name": "Abd al-Rauf al-Munawi",
                    "nameArabic": "عبد الرؤوف المناوي",
                },
                "versionId": 21660,
                "sequenceNumber": 4929,
            }
        ]
    }


class HostedProviderAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_sends_expected_body_and_parses_passage(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=_search_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = QafHostedCorpusProvider(
            api_key="server-side-test-key",
            base_url="https://api.example.invalid/v1",
            client=client,
        )
        try:
            passages = await provider.search(
                "الصبر",
                limit=50,
                filters={"authorIds": [423]},
                locale="ar",
            )
        finally:
            await client.aclose()

        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(str(request.url), "https://api.example.invalid/v1/search")
        self.assertEqual(request.headers["authorization"], "Bearer server-side-test-key")
        body = json.loads(request.content.decode("utf-8"))
        self.assertEqual(body["query"], "الصبر")
        self.assertEqual(body["limit"], 20)
        self.assertEqual(body["locale"], "ar")
        self.assertEqual(body["filters"], {"authorIds": [423]})
        self.assertEqual(body["filterOperator"], "AND")

        self.assertEqual(len(passages), 1)
        passage = passages[0]
        self.assertEqual(passage.id, "d9335f69-e54b-59ae-a78c-50db734b8d50")
        self.assertEqual(passage.book_title_ar, "فيض القدير")
        self.assertEqual(passage.author_name_ar, "عبد الرؤوف المناوي")
        self.assertEqual(passage.version_id, 21660)
        self.assertEqual(passage.printed_pages, [233])
        self.assertEqual(passage.volume_label, "4")

    async def test_rate_limit_reports_reason_and_cooldown_without_leaking_name(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                429,
                headers={"Retry-After": "30"},
                json={
                    "code": "RATE_LIMITED",
                    "status": 429,
                    "message": "Too many requests.",
                    "data": {"reason": "minute", "retryAfter": 30},
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = QafHostedCorpusProvider(
            api_key="server-side-test-key",
            base_url="https://api.example.invalid/v1",
            client=client,
        )
        try:
            with self.assertRaises(HostedCorpusRateLimitError) as first:
                await provider.search("الصبر")
            self.assertEqual(first.exception.status_code, 429)
            self.assertEqual(first.exception.reason, "minute")
            self.assertEqual(first.exception.retry_after, 30)
            self.assertNotIn("qaf", str(first.exception).lower())

            with self.assertRaises(HostedCorpusRateLimitError):
                await provider.search("الصبر")
            self.assertEqual(len(calls), 1)
        finally:
            await client.aclose()

    async def test_auth_failure_is_neutral(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={
                    "code": "UNAUTHORIZED",
                    "status": 401,
                    "message": "Invalid API key.",
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = QafHostedCorpusProvider(
            api_key="bad-key",
            base_url="https://api.example.invalid/v1",
            client=client,
        )
        try:
            with self.assertRaises(HostedCorpusAuthError) as ctx:
                await provider.search("الصبر")
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertNotIn("qaf", str(ctx.exception).lower())
        finally:
            await client.aclose()

    async def test_transient_5xx_is_retried(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(503, json={"code": "SERVICE_UNAVAILABLE"})
            return httpx.Response(200, json=_search_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = QafHostedCorpusProvider(
            api_key="server-side-test-key",
            base_url="https://api.example.invalid/v1",
            max_retries=2,
            retry_base_delay=0,
            client=client,
        )
        try:
            passages = await provider.search("الصبر")
        finally:
            await client.aclose()

        self.assertEqual(len(calls), 2)
        self.assertEqual(len(passages), 1)

    async def test_get_passage_parses_neighbours(self):
        detail_payload = _search_payload()["results"][0]
        detail_payload = dict(detail_payload)
        detail_payload["footnotes"] = "حاشية"
        detail_payload["before"] = [
            {**detail_payload, "id": "before-1", "text": "المقطع السابق", "pages": [{"vol": "4", "page": 232}]}
        ]
        detail_payload["after"] = [
            {**detail_payload, "id": "after-1", "text": "المقطع التالي", "pages": [{"vol": "4", "page": 234}]}
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.params["radius"], "5")
            self.assertEqual(request.url.params["locale"], "ar")
            return httpx.Response(200, json=detail_payload)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = QafHostedCorpusProvider(
            api_key="server-side-test-key",
            base_url="https://api.example.invalid/v1",
            client=client,
        )
        try:
            detail = await provider.get_passage("passage-uuid", radius=99, locale="ar")
        finally:
            await client.aclose()

        self.assertEqual(detail.center.footnotes, "حاشية")
        self.assertEqual([p.id for p in detail.before], ["before-1"])
        self.assertEqual([p.id for p in detail.after], ["after-1"])


class HostedWindowAndCitationTests(unittest.TestCase):
    def test_window_metadata_is_complete_neutral_and_citable(self):
        before = _passage("p-before", text="المقطع السابق", pages=[HostedPage("4", 232)], sequence=8)
        center = _passage(
            "p-center",
            text="الصبر عند أول صدمة",
            pages=[HostedPage("4", 233), HostedPage("4", 234)],
            sequence=9,
            footnotes="حاشية المناوي",
        )
        after = _passage("p-after", text="المقطع التالي", pages=[HostedPage("4", 235)], sequence=10)

        window = build_hosted_window(
            center,
            ordered_passages=[before, center, after],
            score=0.9,
            domain="فقه",
            madhhab="",
        )

        metadata = window.metadata
        self.assertEqual(metadata["book_title"], "فيض القدير")
        self.assertEqual(metadata["author"], "عبد الرؤوف المناوي")
        self.assertEqual(metadata["book_id"], 21660)
        self.assertEqual(metadata["start_page"], 232)
        self.assertEqual(metadata["end_page"], 235)
        self.assertEqual(metadata["page_id"], 233)
        self.assertEqual(metadata["part"], "4")
        self.assertEqual(metadata["citation_pages"], [232, 233, 234, 235])
        self.assertEqual(metadata["engine"], "hosted_corpus")
        self.assertEqual(metadata["retrieval_mode"], "hosted_passages")
        self.assertEqual(metadata["source_type"], "book")
        self.assertEqual(metadata["source_url"], "/library?book=21660&page=233")
        self.assertIn("[ص: 232]", window.content)
        self.assertIn("[ص: 233]", window.content)
        self.assertIn("الحواشي: حاشية المناوي", window.content)
        self.assertEqual(window.chunk_id, "p-center")
        self.assertEqual(window.neighbor_chunk_ids, ["p-before", "p-after"])
        self.assertNotIn("qaf", json.dumps(metadata, ensure_ascii=False).lower())

    def test_citation_payload_and_contract_enforce_available_pages(self):
        window = build_hosted_window(
            _passage(
                "p-center",
                text="الصبر عند أول صدمة",
                pages=[HostedPage("4", 233), HostedPage("4", 234)],
            ),
            score=0.95,
            domain="فقه",
        )

        citations, context_payload = prepare_citations_payloads([window])
        citation = citations["cit_1"]
        self.assertEqual(citation["book_title"], "فيض القدير")
        self.assertEqual(citation["book_id"], 21660)
        self.assertEqual(citation["citation_pages"], [233, 234])
        self.assertEqual(citation["engine"], "hosted_corpus")
        self.assertEqual(context_payload[0]["page_id"], 233)

        structured = build_structured_citation_response(
            "الصبر عند أول صدمة [[cite:1@233,234]]",
            citations,
        )
        self.assertEqual(structured.answer, "الصبر عند أول صدمة")
        self.assertEqual(len(structured.paragraphs), 1)
        self.assertEqual(len(structured.paragraphs[0].citation_ids), 2)
        resolved = list(structured.citations.values())
        self.assertEqual({item["page_id"] for item in resolved}, {233, 234})
        by_page = {item["page_id"]: item for item in resolved}
        self.assertEqual(by_page[234]["source_url"], "/library?book=21660&page=234")
        self.assertNotIn("qaf", json.dumps(structured.model_dump(), ensure_ascii=False).lower())

        rejected = build_structured_citation_response(
            "الصبر عند أول صدمة [[cite:1@999]]",
            citations,
        )
        self.assertEqual(rejected.citations, {})
        self.assertEqual(rejected.paragraphs[0].citation_ids, [])


class FakeHostedProvider:
    def __init__(self, *, search_results=None, details=None):
        self.is_configured = True
        self.search_results = search_results or {}
        self.details = details or {}
        self.search_calls = []
        self.lookup_calls = []
        self.detail_calls = []

    async def search(self, query, **kwargs):
        self.search_calls.append((query, kwargs))
        value = self.search_results.get(query, [])
        if isinstance(value, Exception):
            raise value
        return list(value)

    async def get_passage(self, passage_id, **kwargs):
        self.detail_calls.append((passage_id, kwargs))
        value = self.details.get(passage_id)
        if isinstance(value, Exception):
            raise value
        if value is not None:
            return value
        center = _passage(passage_id)
        return HostedPassageDetail(center=center)

    async def lookup(self, kind, query, **kwargs):
        self.lookup_calls.append((kind, query, kwargs))
        if kind == "author":
            return [{"type": "author", "id": 423, "label": query, "matchScore": 0.9}]
        return [
            {
                "type": "book",
                "id": "31f522f9-b85c-5c78-a8ff-dc48ebce183c",
                "label": query,
                "matchScore": 0.9,
            }
        ]

    async def aclose(self):
        return None


class GenreTaxonomyTests(unittest.TestCase):
    def test_taxonomy_has_40_unique_slugs(self):
        self.assertEqual(len(BOOK_GENRES), 40)
        self.assertEqual(len(set(GENRE_SLUGS)), 40)
        self.assertIn("hanbali-fiqh", GENRE_SLUGS)
        self.assertIn("other-sciences", GENRE_SLUGS)

    def test_normalize_accepts_slugs_and_arabic_labels_and_dedupes(self):
        self.assertEqual(
            normalize_genres(["الفقه الحنبلي", "hanbali-fiqh", "unknown", "history"]),
            ["hanbali-fiqh", "history"],
        )
        self.assertEqual(normalize_genres("hadith-commentary"), ["hadith-commentary"])
        self.assertEqual(normalize_genres(None), [])

    def test_normalize_caps_at_provider_limit(self):
        result = normalize_genres(list(GENRE_SLUGS))
        self.assertEqual(len(result), 20)
        self.assertEqual(result, list(GENRE_SLUGS[:20]))


class HostedRetrieverTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieve_resolves_filters_expands_top_result_and_dedupes(self):
        p1 = _passage("p-1", text="الأول", pages=[HostedPage("4", 233)], sequence=9)
        p2 = _passage("p-2", text="الثاني", pages=[HostedPage("4", 240)], sequence=14)
        before = _passage("p-0", text="السابق", pages=[HostedPage("4", 232)], sequence=8)
        after = _passage("p-3", text="اللاحق", pages=[HostedPage("4", 234)], sequence=10)
        provider = FakeHostedProvider(
            search_results={"الصبر": [p1, p2]},
            details={
                "p-1": HostedPassageDetail(
                    center=_passage("p-1", text="الأول مع الحاشية", pages=[HostedPage("4", 233)], footnotes="تنبيه"),
                    before=(before,),
                    after=(after,),
                )
            },
        )
        retriever = HostedCorpusRetriever(provider)
        with (
            patch.object(settings, "HOSTED_CORPUS_TOP_K", 2),
            patch.object(settings, "HOSTED_CORPUS_SEARCH_LIMIT", 2),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_TOP_N", 1),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_RADIUS", 1),
            patch.object(settings, "HOSTED_CORPUS_LOCALE", "ar"),
        ):
            windows = await retriever.retrieve(
                ["الصبر"],
                domain="فقه",
                author="عبد الرؤوف المناوي",
                source_book="فيض القدير",
                multi_filters=[{}],
            )

        self.assertEqual(len(windows), 2)
        self.assertEqual(provider.lookup_calls[0][0], "author")
        self.assertEqual(provider.lookup_calls[1][0], "book")
        _, kwargs = provider.search_calls[0]
        self.assertEqual(
            kwargs["filters"],
            {
                "authorIds": [423],
                "bookIds": ["31f522f9-b85c-5c78-a8ff-dc48ebce183c"],
            },
        )
        self.assertEqual(windows[0].chunk_id, "p-1")
        self.assertEqual(windows[0].metadata["citation_pages"], [232, 233, 234])
        self.assertEqual(windows[0].neighbor_chunk_ids, ["p-0", "p-3"])
        self.assertIn("الحواشي: تنبيه", windows[0].content)
        self.assertEqual(windows[1].chunk_id, "p-2")
        self.assertEqual(windows[1].metadata["citation_pages"], [240])
        self.assertEqual(provider.detail_calls[0][0], "p-1")

    async def test_retrieve_applies_forced_book_id_and_caches_search(self):
        p_other = _passage("p-other", version_id=100)
        p_target = _passage("p-target", version_id=200)
        provider = FakeHostedProvider(search_results={"الصبر": [p_other, p_target]})
        retriever = HostedCorpusRetriever(provider)
        with (
            patch.object(settings, "HOSTED_CORPUS_TOP_K", 2),
            patch.object(settings, "HOSTED_CORPUS_SEARCH_LIMIT", 2),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_TOP_N", 0),
            patch.object(settings, "HOSTED_CORPUS_LOCALE", "ar"),
        ):
            first = await retriever.retrieve(
                ["الصبر"],
                multi_filters=[{"book_id": 200}],
            )
            second = await retriever.retrieve(
                ["الصبر"],
                multi_filters=[{"book_id": 200}],
            )

        self.assertEqual([w.chunk_id for w in first], ["p-target"])
        self.assertEqual([w.chunk_id for w in second], ["p-target"])
        self.assertEqual(len(provider.search_calls), 1)

    async def test_retrieve_applies_normalized_genres_filter(self):
        p1 = _passage("p-1", text="الأول")
        provider = FakeHostedProvider(search_results={"الصبر": [p1]})
        retriever = HostedCorpusRetriever(provider)
        with (
            patch.object(settings, "HOSTED_CORPUS_TOP_K", 2),
            patch.object(settings, "HOSTED_CORPUS_SEARCH_LIMIT", 2),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_TOP_N", 0),
            patch.object(settings, "HOSTED_CORPUS_LOCALE", "ar"),
        ):
            windows = await retriever.retrieve(
                ["الصبر"],
                multi_filters=[{"genres": ["الفقه الحنبلي"]}],
                genres=["hanbali-fiqh", "unknown"],
            )

        self.assertEqual(len(windows), 1)
        _, kwargs = provider.search_calls[0]
        self.assertEqual(kwargs["filters"], {"genres": ["hanbali-fiqh"]})

    async def test_retrieve_propagates_rate_limit_from_search(self):
        provider = FakeHostedProvider(
            search_results={
                "الصبر": HostedCorpusRateLimitError(
                    "Hosted corpus rate limited (minute)",
                    status_code=429,
                    reason="minute",
                    retry_after=20,
                )
            }
        )
        retriever = HostedCorpusRetriever(provider)
        with (
            patch.object(settings, "HOSTED_CORPUS_TOP_K", 2),
            patch.object(settings, "HOSTED_CORPUS_SEARCH_LIMIT", 2),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_TOP_N", 0),
        ):
            with self.assertRaises(HostedCorpusRateLimitError):
                await retriever.retrieve(["الصبر"])

    async def test_detail_rate_limit_degrades_to_search_passages(self):
        p1 = _passage("p-1", text="الأول")
        provider = FakeHostedProvider(
            search_results={"الصبر": [p1]},
            details={
                "p-1": HostedCorpusRateLimitError(
                    "Hosted corpus rate limited (minute)",
                    status_code=429,
                    reason="minute",
                    retry_after=20,
                )
            },
        )
        retriever = HostedCorpusRetriever(provider)
        with (
            patch.object(settings, "HOSTED_CORPUS_TOP_K", 2),
            patch.object(settings, "HOSTED_CORPUS_SEARCH_LIMIT", 2),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_TOP_N", 2),
            patch.object(settings, "HOSTED_CORPUS_EXPAND_RADIUS", 1),
        ):
            windows = await retriever.retrieve(["الصبر"], multi_filters=[{}])

        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].chunk_id, "p-1")
        self.assertEqual(len(provider.detail_calls), 1)


class HostedCorpusRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def _run_route(
        self,
        *,
        active_mode="auto",
        preferred_engine=None,
        retrieval_mode="hosted_passages",
        hosted_result=None,
        hosted_error=None,
        turath_result=None,
        enabled=True,
        api_key="server-side-test-key",
        genres=None,
    ):
        from services.ai_rag_engine.app.pipeline.orchestrator import PipelineOrchestrator

        orchestrator = object.__new__(PipelineOrchestrator)
        orchestrator.retrieval_service = MagicMock()
        orchestrator.retrieval_service.retrieve_multi = AsyncMock(
            return_value=[SimpleNamespace(name="mongo-parent")]
        )
        orchestrator._retrieve_via_turath = AsyncMock(
            return_value=[] if turath_result is None else turath_result
        )
        orchestrator._retrieve_via_hosted_corpus = AsyncMock(
            side_effect=hosted_error,
            return_value=[] if hosted_result is None else hosted_result,
        )

        with (
            patch.object(settings, "HOSTED_CORPUS_ENABLED", enabled),
            patch.object(settings, "HOSTED_CORPUS_API_KEY", api_key),
            patch.object(engine_manager, "get_mode", return_value=active_mode),
            patch.object(engine_manager, "get_retrieval_mode", return_value="child_windows"),
        ):
            parents, engine_used, mode_used = await orchestrator._run_retrieval_by_mode(
                search_queries=["سؤال"],
                domain="الفقه",
                global_madhhab=None,
                multi_filters=[{}],
                preferred_engine=preferred_engine,
                retrieval_mode=retrieval_mode,
                genres=genres,
            )
        return orchestrator, parents, engine_used, mode_used

    async def test_request_override_uses_hosted_corpus(self):
        hosted = [SimpleNamespace(name="hosted-window")]
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            hosted_result=hosted,
        )

        self.assertEqual(engine_used, "hosted_corpus")
        self.assertEqual(mode_used, "hosted_passages")
        self.assertEqual(parents[0].name, "hosted-window")
        orchestrator._retrieve_via_hosted_corpus.assert_awaited_once()
        orchestrator._retrieve_via_turath.assert_not_awaited()
        orchestrator.retrieval_service.retrieve_multi.assert_not_awaited()

    async def test_preferred_hosted_engine_uses_hosted_corpus(self):
        hosted = [SimpleNamespace(name="hosted-window")]
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            active_mode="auto",
            preferred_engine="hosted_corpus",
            retrieval_mode=None,
            hosted_result=hosted,
        )

        self.assertEqual(engine_used, "hosted_corpus")
        self.assertEqual(mode_used, "hosted_passages")
        self.assertEqual(parents[0].name, "hosted-window")
        orchestrator._retrieve_via_hosted_corpus.assert_awaited_once()

    async def test_genres_are_forwarded_to_hosted_retrieval(self):
        hosted = [SimpleNamespace(name="hosted-window")]
        orchestrator, _, engine_used, _ = await self._run_route(
            hosted_result=hosted,
            genres=["hadith-commentary"],
        )

        self.assertEqual(engine_used, "hosted_corpus")
        _, kwargs = orchestrator._retrieve_via_hosted_corpus.await_args
        self.assertEqual(kwargs["genres"], ["hadith-commentary"])

    async def test_disabled_hosted_falls_back_to_auto_child_windows(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            enabled=False,
            turath_result=[SimpleNamespace(name="child-window")],
        )

        self.assertEqual(engine_used, "turath")
        self.assertEqual(mode_used, "child_windows")
        self.assertEqual(parents[0].name, "child-window")
        orchestrator._retrieve_via_hosted_corpus.assert_not_awaited()
        _, kwargs = orchestrator._retrieve_via_turath.await_args
        self.assertEqual(kwargs["retrieval_mode"], "child_windows")

    async def test_rate_limited_hosted_falls_back_safely(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            hosted_error=HostedCorpusRateLimitError(
                "Hosted corpus rate limited (minute)",
                status_code=429,
                reason="minute",
                retry_after=20,
            ),
            turath_result=[SimpleNamespace(name="child-window")],
        )

        self.assertEqual(engine_used, "turath")
        self.assertEqual(mode_used, "child_windows")
        self.assertEqual(parents[0].name, "child-window")
        orchestrator._retrieve_via_hosted_corpus.assert_awaited_once()
        orchestrator._retrieve_via_turath.assert_awaited_once()

    async def test_empty_hosted_falls_back_to_mongo_when_turath_empty(self):
        orchestrator, parents, engine_used, mode_used = await self._run_route(
            hosted_result=[],
            turath_result=[],
        )

        self.assertEqual(engine_used, "mongo (fallback)")
        self.assertEqual(mode_used, "parent")
        self.assertEqual(parents[0].name, "mongo-parent")
        orchestrator.retrieval_service.retrieve_multi.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
