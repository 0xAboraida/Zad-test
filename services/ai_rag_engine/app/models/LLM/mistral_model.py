import os
import logging
from typing import AsyncGenerator, Any
from langchain_openai import ChatOpenAI
from services.ai_rag_engine.app.models.LLM.base import LLMModel
from services.ai_rag_engine.app.config.settings import settings

logger = logging.getLogger(__name__)


class MistralLLMModel(LLMModel):
    def __init__(self, api_key: str = None, model_name: str = None, base_url: str = None):
        super().__init__()

        api_key = api_key or settings.MISTRAL_API_KEY
        if not api_key:
            logger.warning("[MistralLLMModel] MISTRAL_API_KEY is missing in settings!")

        self._client = ChatOpenAI(
            model=model_name or settings.MISTRAL_MODEL_NAME,
            api_key=api_key,
            base_url=base_url or settings.MISTRAL_BASE_URL,
            temperature=settings.LLM_TEMPERATURE,
            streaming=True,
            max_tokens=4096,
        )

    def get_client(self) -> Any:
        return self._client

    def generate(self, messages: list[Any]) -> str:
        """
        (Synchronous).
        """
        response = self._client.invoke(messages)
        return str(response.content)

    async def agenerate(self, messages: list[Any]) -> str:
        """
        (Asynchronous).
        """
        response = await self._client.ainvoke(messages)
        return str(response.content)

    def stream(self, messages: list[Any]):
        """
        (Synchronous streaming).
        """
        for chunk in self._client.stream(messages):
            if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                self.usage_metadata = chunk.usage_metadata
            if chunk.content:
                yield str(chunk.content)

    async def astream(self, messages: list[Any]) -> AsyncGenerator[str, None]:
        """
        astream (Asynchronous streaming).
        """
        try:
            async for chunk in self._client.astream(messages):
                if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
                    self.usage_metadata = chunk.usage_metadata
                if chunk.content:
                    yield str(chunk.content)
        except Exception as e:
            logger.error(f"[MistralLLMModel] Streaming error: {e}")
            raise
