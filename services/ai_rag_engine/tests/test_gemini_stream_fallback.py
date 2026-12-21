import asyncio
import sys
import types
import unittest

try:
    from langchain_core.messages import BaseMessage  # noqa: F401
except ImportError:  # local test environments without provider extras
    _core = types.ModuleType("langchain_core")
    _messages = types.ModuleType("langchain_core.messages")

    class _BaseMessage:
        pass

    _messages.BaseMessage = _BaseMessage
    _core.messages = _messages
    sys.modules.setdefault("langchain_core", _core)
    sys.modules.setdefault("langchain_core.messages", _messages)

try:
    import langchain_google_genai  # noqa: F401
except ImportError:  # local test environments without provider extras
    _stub = types.ModuleType("langchain_google_genai")

    class _DummyChat:
        pass

    _stub.ChatGoogleGenerativeAI = _DummyChat
    _stub.HarmCategory = types.SimpleNamespace(
        HARM_CATEGORY_HARASSMENT="harassment",
        HARM_CATEGORY_HATE_SPEECH="hate",
        HARM_CATEGORY_SEXUALLY_EXPLICIT="sexual",
        HARM_CATEGORY_DANGEROUS_CONTENT="dangerous",
    )
    _stub.HarmBlockThreshold = types.SimpleNamespace(BLOCK_NONE="none")
    sys.modules["langchain_google_genai"] = _stub

for _module_name, _class_name in (
    ("langchain_groq", "ChatGroq"),
    ("langchain_openai", "ChatOpenAI"),
):
    try:
        __import__(_module_name)
    except ImportError:
        _module = types.ModuleType(_module_name)
        setattr(_module, _class_name, type(_class_name, (), {}))
        sys.modules[_module_name] = _module

from services.ai_rag_engine.app.models.LLM.gemini_model import (
    GeminiLLMModel,
    StreamReplacementError,
)


class _FakeChunk:
    def __init__(self, content):
        self.content = content
        self.usage_metadata = None


class _FakeClient:
    def __init__(self, chunks, error_after_chunks, invoke_content):
        self._chunks = chunks
        self._error_after_chunks = error_after_chunks
        self._invoke_content = invoke_content
        self.invoke_calls = 0

    def stream(self, messages):
        for index, chunk in enumerate(self._chunks):
            if index == self._error_after_chunks:
                raise RuntimeError("stream interrupted")
            yield _FakeChunk(chunk)
        if self._error_after_chunks is not None and self._error_after_chunks >= len(self._chunks):
            raise RuntimeError("stream interrupted")

    def invoke(self, messages):
        self.invoke_calls += 1
        return _FakeChunk(self._invoke_content)


def _make_model(client):
    model = object.__new__(GeminiLLMModel)
    model._client = client
    model.usage_metadata = {}
    return model


class GeminiStreamFallbackTests(unittest.TestCase):
    def test_stream_fallback_emits_only_unseen_suffix_after_partial_output(self):
        client = _FakeClient(
            chunks=["الحمد لله ", "رب العالمين"],
            error_after_chunks=2,
            invoke_content="الحمد لله رب العالمين والصلاة والسلام على رسوله",
        )
        model = _make_model(client)

        async def collect():
            return [chunk async for chunk in model.astream([])]

        chunks = asyncio.run(collect())

        self.assertEqual(client.invoke_calls, 1)
        self.assertEqual(
            "".join(chunks),
            "الحمد لله رب العالمين والصلاة والسلام على رسوله",
        )

    def test_stream_fallback_never_concatenates_unrelated_second_generation(self):
        client = _FakeClient(
            chunks=["جملة مقطوعة سب"],
            error_after_chunks=1,
            invoke_content="### شروط الصلاة\nجواب مختلف تماماً",
        )
        model = _make_model(client)

        async def collect():
            return [chunk async for chunk in model.astream([])]

        with self.assertRaises(StreamReplacementError) as raised:
            asyncio.run(collect())
        self.assertEqual(client.invoke_calls, 1)
        self.assertEqual(
            raised.exception.replacement_text,
            "### شروط الصلاة\nجواب مختلف تماماً",
        )

    def test_stream_failure_before_any_output_is_propagated_without_duplicate_request(self):
        client = _FakeClient(
            chunks=[],
            error_after_chunks=0,
            invoke_content="الإجابة الكاملة",
        )
        model = _make_model(client)

        async def collect():
            return [chunk async for chunk in model.astream([])]

        with self.assertRaisesRegex(RuntimeError, "stream interrupted"):
            asyncio.run(collect())

        self.assertEqual(client.invoke_calls, 0)

    def test_agenerate_uses_single_invoke_call(self):
        client = _FakeClient(
            chunks=["partial"],
            error_after_chunks=None,
            invoke_content="النص الكامل",
        )
        model = _make_model(client)

        result = asyncio.run(model.agenerate([]))

        self.assertEqual(result, "النص الكامل")
        self.assertEqual(client.invoke_calls, 1)


if __name__ == "__main__":
    unittest.main()
