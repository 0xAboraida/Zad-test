from typing import AsyncGenerator, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.config.key_manager import get_gemini_extra_kwargs
from .base import LLMModel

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

    async def astream(self, messages: list) -> AsyncGenerator[str, None]:
        """Streams tokens from Gemini via LangChain's sync stream interface in a thread to bypass astream bugs."""
        import asyncio
        import queue
        from concurrent.futures import ThreadPoolExecutor

        q = queue.Queue()
        sentinel = object()

        def run_stream():
            try:
                try:
                    for chunk in self._client.stream(messages):
                        if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                            self.usage_metadata = chunk.usage_metadata
                        if chunk.content:
                            if isinstance(chunk.content, str):
                                q.put(chunk.content)
                            elif isinstance(chunk.content, list):
                                parts_text = []
                                for p in chunk.content:
                                    if isinstance(p, str):
                                        parts_text.append(p)
                                    elif isinstance(p, dict) and "text" in p:
                                        parts_text.append(str(p["text"]))
                                    else:
                                        parts_text.append(str(p))
                                q.put("".join(parts_text))
                            else:
                                q.put(str(chunk.content))
                except Exception as stream_err:
                    # If streaming fails (e.g. LangChain stream concatenation bug with list content in Gemini 3.6), fall back to invoke
                    res = self._client.invoke(messages)
                    if hasattr(res, "usage_metadata") and res.usage_metadata:
                        self.usage_metadata = res.usage_metadata
                    content = res.content
                    if isinstance(content, str):
                        q.put(content)
                    elif isinstance(content, list):
                        parts_text = []
                        for p in content:
                            if isinstance(p, str):
                                parts_text.append(p)
                            elif isinstance(p, dict) and "text" in p:
                                parts_text.append(str(p["text"]))
                            else:
                                parts_text.append(str(p))
                        q.put("".join(parts_text))
                    else:
                        q.put(str(content))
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
