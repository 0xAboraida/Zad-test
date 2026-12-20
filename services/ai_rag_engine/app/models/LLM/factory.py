from enum import Enum
from typing import Optional
from .base import LLMModel
from .gemini_model import GeminiLLMModel
from .groq_model import GroqLLMModel


class ModelType(Enum):
    GEMINI = "gemini"
    GROQ = "groq"
    OPENAI = "openai"
    MISTRAL = "mistral"


def get_llm_model(
    model_type: ModelType = ModelType.GEMINI,
    api_key: str = None,
    force_vertex: Optional[bool] = None,
    model_name: Optional[str] = None,
) -> LLMModel:
    """
    Factory method to retrieve the appropriate LLM model instance.
    """
    # Allow string input or Enum
    if isinstance(model_type, str):
        try:
            model_type = ModelType(model_type.lower())
        except ValueError:
            raise ValueError(f"Unknown LLM model type string: {model_type}")

    if model_type == ModelType.GEMINI:
        from services.ai_rag_engine.app.config.key_manager import gemini_key_manager

        key_to_use = api_key if api_key else gemini_key_manager.get_next_key()
        return GeminiLLMModel(
            api_key=key_to_use,
            force_vertex=force_vertex,
            model_name=model_name,
        )
    elif model_type == ModelType.MISTRAL:
        from .mistral_model import MistralLLMModel

        return MistralLLMModel(api_key=api_key)
    elif model_type == ModelType.GROQ:
        return GroqLLMModel()
    elif model_type == ModelType.OPENAI:
        from .openai_model import OpenAILLMModel

        return OpenAILLMModel()
    else:
        raise ValueError(f"Unknown LLM model type: {model_type}")
