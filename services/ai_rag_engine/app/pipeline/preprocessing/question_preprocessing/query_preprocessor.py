"""
query_preprocessor.py
---------------------
The Initial Filter and Analyzer of the Zad-AI Pipeline.
Uses Gemini (with multi-key rotation) as Primary Model, falling back to Groq.
"""

from typing import List, Dict, Any, Optional
import logging
import sys
import os
from pathlib import Path

# Setup Python Path so it works from anywhere
current_path = Path(__file__).resolve()
project_root = None

for parent in [current_path] + list(current_path.parents):
    if (parent / "services").is_dir() and (
        parent / "services" / "ai_rag_engine"
    ).is_dir():
        project_root = parent
        break

if project_root is None:
    project_root = Path("/app")

if project_root and str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from dotenv import load_dotenv

if project_root:
    env_path = project_root / "services" / "ai_rag_engine" / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)
    else:
        load_dotenv()
else:
    load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    HarmCategory,
    HarmBlockThreshold,
)
from langchain_groq import ChatGroq
from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.models import (
    get_schema_for_domain,
    match_canonical_book,
    CATALOG_REGISTRY,
)
from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.prompt import (
    ENGLISH_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


class QueryPreprocessor:
    """
    Online Phase: Processes user queries in real-time.
    Uses Gemini Multi-Key Rotation as Primary LLM, with Groq as fallback.
    """

    def __init__(self, model_name: Optional[str] = None, temperature: float = 0.0):
        self.actual_model_name = model_name or settings.LLM_MODEL_NAME
        self.temperature = temperature

        # Setup prompt template
        self.prompt_template = PromptTemplate(
            template=ENGLISH_SYSTEM_PROMPT,
            input_variables=["chat_history", "user_input", "domain"],
        )

    def _post_process_result(self, result: Any, domain: str) -> Any:
        """
        Post-processes extracted questions to ensure canonical book matching,
        madhhab inference, and metadata normalization.
        """
        if not result or not hasattr(result, "questions"):
            return result

        for q in result.questions:
            if not q.metadata:
                continue

            # 1. Canonical book normalization via aliases map
            if q.metadata.source_book:
                normalized_books = []
                for b in q.metadata.source_book:
                    canonical = match_canonical_book(b) or b
                    normalized_books.append(canonical)
                q.metadata.source_book = normalized_books

            # 2. Madhhab inference from book if not set
            if q.metadata.source_book and not q.metadata.madhhab:
                first_book = q.metadata.source_book[0]
                for item in CATALOG_REGISTRY.get("فقه", []):
                    if item["title"] == first_book and item.get("madhhab"):
                        q.metadata.madhhab = item["madhhab"]
                        break

        return result

    async def process_query(
        self, user_input: str, domain: str, chat_history: Optional[str] = None
    ):
        """
        Processes natural language input and returns strongly-typed structured output.
        """
        history_str = chat_history if chat_history else "No previous conversation."
        formatted_prompt = self.prompt_template.format(
            chat_history=history_str, user_input=user_input, domain=domain
        )

        DynamicSchema = get_schema_for_domain(domain)

        # ── 1. Primary: Gemini Multi-Key Rotation Pool ───────────────────────
        from services.ai_rag_engine.app.config.key_manager import (
            UserApiKeyError,
            call_gemini_with_fallbacks,
            classify_user_key_exception,
            gemini_key_manager,
            get_gemini_extra_kwargs,
            invoke_sync_with_timeout,
            is_model_not_found_error,
            is_transient_gemini_error,
            is_using_user_keys,
            redact_api_keys,
        )

        byok_active = is_using_user_keys()
        all_keys = [k for k in gemini_key_manager.get_all_keys() if k and k.strip()]
        if not byok_active and not all_keys:
            single_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if single_key:
                all_keys = [single_key.strip()]

        if byok_active and not all_keys:
            raise UserApiKeyError(*classify_user_key_exception(None))

        valid_keys = [
            k
            for k in all_keys
            if k.startswith("AIzaSy") or k.startswith("AQ.") or len(k) > 15
        ]
        if not valid_keys and all_keys:
            valid_keys = all_keys

        last_gemini_exc: Optional[Exception] = None
        transient_failures = 0
        for attempt, key in enumerate(valid_keys):
            try:
                logger.info(
                    f"[Preprocessor] Extraction via Gemini (Attempt {attempt+1}/{len(valid_keys)})"
                )
                raw_result = await call_gemini_with_fallbacks(
                    lambda bk, model_name, k=key: ChatGoogleGenerativeAI(
                        model=model_name,
                        google_api_key=k,
                        max_retries=0,
                        request_timeout=20,
                        safety_settings={
                            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                        },
                        temperature=self.temperature,
                        **get_gemini_extra_kwargs(
                            k,
                            model_name,
                            force_vertex=bool(bk["vertexai"]) if "vertexai" in bk else None,
                        ),
                    ).with_structured_output(DynamicSchema),
                    lambda structured: invoke_sync_with_timeout(
                        structured.invoke, formatted_prompt, timeout=22.0
                    ),
                    key,
                )
                result = self._post_process_result(raw_result, domain)
                logger.info(
                    f"[Preprocessor] Successfully processed {result.total_questions} question(s) via Gemini."
                )
                return result

            except Exception as e:
                last_gemini_exc = e
                err_str = redact_api_keys(e)
                logger.warning(
                    f"[Preprocessor] Gemini attempt {attempt+1} failed: {err_str[:160]}"
                )
                if not byok_active and (is_transient_gemini_error(e) or is_model_not_found_error(e)):
                    transient_failures += 1
                    if transient_failures >= 2 and attempt + 1 < len(valid_keys):
                        logger.warning(
                            "[Preprocessor] Multiple transient Gemini failures; switching early to Groq fallback."
                        )
                        break
                continue

        if byok_active:
            status_code, err_msg = classify_user_key_exception(last_gemini_exc)
            logger.warning(
                f"[Preprocessor] All user Gemini keys failed (HTTP {status_code}); skipping Groq fallback."
            )
            raise UserApiKeyError(status_code, err_msg)

        # ── 2. Fallback: Groq ────────────────────────────────────────────────
        if settings.GROQ_API_KEY:
            try:
                logger.info(
                    f"[Preprocessor] Fallback to Groq ({settings.GROQ_MODEL_NAME})..."
                )
                groq_llm = ChatGroq(
                    api_key=settings.GROQ_API_KEY,
                    model_name=settings.GROQ_MODEL_NAME,
                    temperature=self.temperature,
                )
                structured_groq = groq_llm.with_structured_output(DynamicSchema)
                raw_result = await structured_groq.ainvoke(formatted_prompt)
                result = self._post_process_result(raw_result, domain)
                logger.info(
                    f"[Preprocessor] Successfully processed {result.total_questions} question(s) via Groq."
                )
                return result
            except Exception as groq_e:
                logger.error(f"[Preprocessor] Groq fallback failed: {groq_e}")

        raise RuntimeError(
            "[Preprocessor] All LLM providers (Gemini & Groq) failed to process the query."
        )
