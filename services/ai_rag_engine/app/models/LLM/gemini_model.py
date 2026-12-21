import asyncio
import logging
import queue
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncGenerator, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.config.key_manager import get_gemini_extra_kwargs
from .base import LLMModel

logger = logging.getLogger(__name__)


class StreamReplacementError(RuntimeError):
    """Raised when a partial stream cannot be continued and must be replaced by a full generation."""

    def __init__(self, message: str, replacement_text: str):
        super().__init__(message)
        self.replacement_text = replacement_text


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
            else:
                parts.append(str(part))
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


class GeminiLLMModel(LLMModel):
    """
    Implementation of LLMModel for Google Gemini using Langchain.
    """
    def __init__(
        self,
        api_key: str,
        force_vertex: Optional[bool] = None,
        model_name: Optional[str] = None,
    ):
        super().__init__()
        from langchain_google_genai import HarmCategory, HarmBlockThreshold
        target_model = (model_name or settings.LLM_MODEL_NAME).strip()
        extra_kwargs = get_gemini_extra_kwargs(
            api_key,
            target_model,
            force_vertex=force_vertex,
        )

        self._client = ChatGoogleGenerativeAI(
            model=target_model,
            google_api_key=api_key,
            streaming=True,
            safety_settings={
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            },
            **extra_kwargs
        )

    def get_client(self) -> ChatGoogleGenerativeAI:
        return self._client

    async def agenerate(self, messages: list) -> str:
        """Single-shot generation without streaming (used by non-stream endpoints)."""
        res = await asyncio.to_thread(self._client.invoke, messages)
        if getattr(res, "usage_metadata", None):
            self.usage_metadata = res.usage_metadata
        return _extract_text(getattr(res, "content", res))

    async def astream(self, messages: list) -> AsyncGenerator[str, None]:
        """Streams tokens from Gemini via LangChain's sync stream interface in a thread to bypass astream bugs."""
        q: queue.Queue = queue.Queue()
        sentinel = object()

        def run_stream():
            streamed_parts: list[str] = []
            try:
                try:
                    for chunk in self._client.stream(messages):
                        if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                            self.usage_metadata = chunk.usage_metadata
                        text = _extract_text(getattr(chunk, "content", ""))
                        if text:
                            streamed_parts.append(text)
                            q.put(text)
                except Exception as stream_err:
                    already_streamed = "".join(streamed_parts)
                    # Let LLMService rotate keys/models when generation fails
                    # before any token; retrying invoke immediately wastes a
                    # quota-limited request and delays provider fallback.
                    if not already_streamed:
                        raise

                    # Recover partial streams, emitting only a continuation or
                    # signaling the complete replacement to the caller.
                    logger.warning(
                        f"[GeminiLLMModel] Streaming interrupted after partial output; "
                        f"recovering with invoke: {stream_err}"
                    )
                    res = self._client.invoke(messages)
                    if hasattr(res, "usage_metadata") and res.usage_metadata:
                        self.usage_metadata = res.usage_metadata
                    full_text = _extract_text(getattr(res, "content", res))
                    if already_streamed:
                        if full_text.startswith(already_streamed):
                            remainder = full_text[len(already_streamed):]
                            if remainder:
                                q.put(remainder)
                        else:
                            logger.warning(
                                "[GeminiLLMModel] Fallback response does not continue the "
                                "streamed prefix; replacing the partial stream with the full response."
                            )
                            raise StreamReplacementError(
                                "Fallback response replaced partial stream",
                                full_text,
                            ) from stream_err
                    elif full_text:
                        q.put(full_text)
            except Exception as e:
                q.put(e)
            finally:
                q.put(sentinel)

        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            # Start the synchronous stream in a background thread
            future = loop.run_in_executor(executor, run_stream)

            # Yield from the queue asynchronously
            while True:
                # We use run_in_executor to avoid blocking the event loop while waiting for the queue
                item = await loop.run_in_executor(None, q.get)
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
            await future
        finally:
            executor.shutdown(wait=False)
