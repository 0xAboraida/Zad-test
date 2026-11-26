"""
chat.py
-------
The main API endpoint for the RAG Chat Engine.

Flow:
    1. Request Handling: Receives incoming JSON payloads matching the `ChatRequest` schema.
    2. Validation & Mapping: Maps integer `domain_id`s from the frontend to literal Arabic domain names using the `DOMAIN_MAPPING`.
    3. Delegation: Passes the validated inputs to the `orchestrator.generate_chat_response` method.
    4. Response: Returns the resulting generated answer and structured citations in JSON format.

Why this file?
    Separating the REST API routing logic from the core pipeline (`orchestrator.py`) 
    ensures that our RAG engine remains decoupled from FastAPI. This makes the system 
    easier to test, and allows us to swap out frameworks in the future without touching 
    the core AI logic.
"""

import logging
import asyncio
from typing import List, Optional
from fastapi import APIRouter, Header, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from services.ai_rag_engine.app.config.key_manager import (
    UserApiKeyError,
    classify_user_key_exception,
    parse_api_keys,
    redact_api_keys,
    reset_user_gemini_keys,
    set_user_gemini_keys,
)
from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.models.schemas import (
    ChatRequest,
    ChatResponse,
    KeyValidationItem,
    ValidateKeysRequest,
    ValidateKeysResponse,
)
from services.ai_rag_engine.app.pipeline.orchestrator import orchestrator
from services.ai_rag_engine.app.pipeline.audio.audio_service import audio_service

logger = logging.getLogger(__name__)

router = APIRouter()

from services.ai_rag_engine.app.config.settings import settings

DOMAIN_MAPPING = settings.DOMAIN_MAPPING

def _mask_key_hint(api_key: str) -> str:
    clean = (api_key or "").strip()
    if len(clean) >= 10:
        return f"{clean[:4]}••••{clean[-4:]}"
    return "••••"


def _bind_request_gemini_keys(
    x_gemini_api_keys: Optional[str],
    body_keys: Optional[List[str]] = None,
):
    if x_gemini_api_keys is None and body_keys is None:
        return None
    combined: List[str] = []
    if x_gemini_api_keys is not None:
        combined.extend(parse_api_keys(x_gemini_api_keys))
    if body_keys:
        combined.extend(body_keys)
    return set_user_gemini_keys(combined)


async def _validate_single_gemini_key(raw_key: str) -> KeyValidationItem:
    clean_key = (raw_key or "").strip()
    hint = _mask_key_hint(clean_key)
    if len(clean_key) < 20:
        return KeyValidationItem(
            key_hint=hint,
            status="invalid",
            is_valid=False,
            message="صيغة المفتاح غير صالحة أو قصيرة جداً.",
        )

    extra_kwargs = {}
    if "lite" not in settings.LLM_MODEL_NAME.lower():
        extra_kwargs["thinking_budget"] = 0

    try:
        llm = ChatGoogleGenerativeAI(
            model=settings.LLM_MODEL_NAME,
            google_api_key=clean_key,
            max_retries=0,
            max_output_tokens=16,
            request_timeout=12,
            temperature=0.0,
            **extra_kwargs,
        )
        await llm.ainvoke([HumanMessage(content="1")])
        return KeyValidationItem(
            key_hint=hint,
            status="valid",
            is_valid=True,
            message="المفتاح صالح ويعمل بنجاح.",
        )
    except Exception as exc:
        safe_err = redact_api_keys(exc).lower()
        status_code, classified_msg = classify_user_key_exception(exc)
        if status_code == 429:
            return KeyValidationItem(
                key_hint=hint,
                status="quota_exceeded",
                is_valid=False,
                message=classified_msg,
            )
        if any(
            m in safe_err
            for m in ("api_key_invalid", "api key not valid", "401", "403", "permission_denied", "unauthenticated", "invalid argument")
        ):
            return KeyValidationItem(
                key_hint=hint,
                status="invalid",
                is_valid=False,
                message=classified_msg,
            )
        logger.warning(f"[KeyValidation] Unexpected validation error for {hint}: {safe_err[:150]}")
        return KeyValidationItem(
            key_hint=hint,
            status="error",
            is_valid=False,
            message="تعذر التحقق من المفتاح مؤقتاً بسبب اتصال الشبكة أو المهلة. يمكنك المحاولة مرة أخرى.",
        )


@router.post("/validate-keys", response_model=ValidateKeysResponse, summary="Validate user-supplied Gemini API keys")
async def validate_keys_endpoint(payload: ValidateKeysRequest):
    results = await asyncio.gather(*(_validate_single_gemini_key(k) for k in payload.keys))
    return ValidateKeysResponse(results=list(results))


@router.post("/ask", response_model=ChatResponse, response_model_exclude_none=True, summary="Get a chat response based on RAG")
async def chat_endpoint(
    request: ChatRequest,
    x_gemini_api_keys: Optional[str] = Header(default=None, alias="X-Gemini-Api-Keys"),
):
    key_token = None
    try:
        domain_str = DOMAIN_MAPPING.get(request.domain)
        if not domain_str:
            logger.warning(f"Invalid domain ID received: {request.domain}")
            raise HTTPException(status_code=400, detail="Invalid domain ID")

        key_token = _bind_request_gemini_keys(x_gemini_api_keys, request.user_api_keys)

        import datetime
        logger.info(f"\n{'=' * 70}")
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"🚀 [{current_time}] Received API request for /ask | Session ID: {request.session_id} | Domain: {domain_str}")

        response_data = await orchestrator.generate_chat_response(
            query=request.query,
            domain=domain_str,
            session_id=request.session_id,
            response_mode=request.response_mode or "student",
            preferred_engine=request.preferred_engine
        )

        return response_data

    except UserApiKeyError as uke:
        logger.warning(f"[ChatEndpoint] BYOK Gemini error (HTTP {uke.status_code}): {uke.message}")
        raise HTTPException(status_code=uke.status_code, detail=uke.message)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat endpoint: {redact_api_keys(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal Server Error")
    finally:
        reset_user_gemini_keys(key_token)


@router.post("/transcribe", summary="Transcribe audio to text using Groq Whisper API")
async def transcribe_endpoint(file: UploadFile = File(...)):
    try:
        # pyrefly: ignore [missing-attribute]
        if not file.content_type.startswith("audio/"):
            raise HTTPException(status_code=400, detail="File must be an audio format")
            
        transcription = await audio_service.transcribe_audio(file)
        return {"text": transcription}
        
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=500, detail=str(ve))
    except Exception as e:
        logger.error(f"Error in transcribe endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Error processing audio transcription")

@router.post("/chunks", summary="Voice-optimized endpoint for retrieving raw chunks")
async def chunks_endpoint(
    request: ChatRequest,
    x_gemini_api_keys: Optional[str] = Header(default=None, alias="X-Gemini-Api-Keys"),
):
    """
    Voice-optimized endpoint: runs preprocessing + retrieval only.
    Skips local LLM generation — the LiveKit voice agent's LLM synthesizes
    the final answer from the returned source chunks.
    Request body: same as /ask  →  { session_id, query, domain }
    Response:
    {
        "guardrail": "ok" | "unsafe" | "ambiguous" | "error",
        "message": "...",          # only when guardrail != "ok"
        "search_queries": [...],   # rewritten queries used for retrieval
        "chunks": [...]            # serialized RetrievedParent objects
    }
    """
    key_token = None
    try:
        domain_str = DOMAIN_MAPPING.get(request.domain)
        if not domain_str:
            raise HTTPException(status_code=400, detail="Invalid domain ID")
        key_token = _bind_request_gemini_keys(x_gemini_api_keys, request.user_api_keys)
        result = await orchestrator.retrieve_chunks_for_voice(
            query=request.query,
            domain=domain_str,
            session_id=request.session_id,
            preferred_engine=request.preferred_engine
        )
        return result
    except UserApiKeyError as uke:
        logger.warning(f"[ChunksEndpoint] BYOK Gemini error (HTTP {uke.status_code}): {uke.message}")
        raise HTTPException(status_code=uke.status_code, detail=uke.message)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chunks endpoint: {redact_api_keys(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal Server Error")
    finally:
        reset_user_gemini_keys(key_token)
