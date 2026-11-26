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
    gemini_key_manager,
    get_gemini_backend_kwargs,
    is_using_user_keys,
    is_vertex_express_key,
    mark_vertex_express_key,
    parse_api_keys,
    redact_api_keys,
    reset_user_gemini_keys,
    set_user_gemini_keys,
    supports_vertexai_mode,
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


async def _invoke_validation_probe(
    clean_key: str,
    model_name: str,
    include_thinking_budget: bool,
    force_vertex: bool,
) -> None:
    extra_kwargs: dict = {}
    if include_thinking_budget and "lite" not in model_name.lower():
        extra_kwargs["thinking_budget"] = 0
    extra_kwargs.update(get_gemini_backend_kwargs(clean_key, force_vertex=force_vertex))

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=clean_key,
        max_retries=0,
        request_timeout=20,
        temperature=0.0,
        **extra_kwargs,
    )
    await asyncio.wait_for(llm.ainvoke([HumanMessage(content="1")]), timeout=22)


def _classify_validation_failure(
    clean_key: str,
    exc: Exception,
    extra_note: str = "",
) -> KeyValidationItem:
    hint = _mask_key_hint(clean_key)
    safe_raw = redact_api_keys(exc).strip()
    safe_err = safe_raw.lower()
    status_code, classified_msg = classify_user_key_exception(exc)

    if status_code == 429:
        return KeyValidationItem(
            key_hint=hint,
            status="quota_exceeded",
            is_valid=False,
            message=classified_msg,
        )

    short_reason = (safe_raw.splitlines()[0] if safe_raw else type(exc).__name__)[:340]
    logger.warning(
        f"[KeyValidation] Key {hint} rejected (model={settings.LLM_MODEL_NAME}, vertex_supported={supports_vertexai_mode()}): {safe_raw[:340]}"
    )

    if any(
        m in safe_err
        for m in (
            "api_key_invalid",
            "api key not valid",
            "api_key",
            "api key",
            "expected oauth",
            "api keys are not supported",
            "401",
            "403",
            "permission_denied",
            "permission denied",
            "unauthenticated",
            "invalid_argument",
            "invalid argument",
            "service_disabled",
            "api_key_service_blocked",
            "failed_precondition",
            "location is not supported",
        )
    ):
        extra_hint = ""
        if clean_key.startswith("AQ.") and any(
            m in safe_err
            for m in ("oauth", "not supported", "api key not valid", "api_key_invalid")
        ):
            extra_hint = " (تأكد أن المفتاح من نوع Gemini API في Google AI Studio وليس مفتاح خدمة مقيدة أو مشروع غير مفعّل عليه Generative Language API)."
        elif (
            "location is not supported" in safe_err or "failed_precondition" in safe_err
        ):
            extra_hint = " (الخدمة أو المنطقة غير مفعّلة لهذا المفتاح في Google Cloud)."
        note_part = f" {extra_note}" if extra_note else ""
        return KeyValidationItem(
            key_hint=hint,
            status="invalid",
            is_valid=False,
            message=f"{classified_msg}{extra_hint}{note_part} [{short_reason}]",
        )

    is_network_or_timeout = isinstance(
        exc, (TimeoutError, asyncio.TimeoutError)
    ) or any(
        m in safe_err
        for m in (
            "timed out",
            "timeout",
            "deadline_exceeded",
            "connecterror",
            "connection",
            "ssl",
            "dns",
            "nameresolution",
            "unreachable",
            "reset by peer",
            "502",
            "503",
            "504",
            "service unavailable",
        )
    )
    if is_network_or_timeout:
        return KeyValidationItem(
            key_hint=hint,
            status="error",
            is_valid=False,
            message="تعذر التحقق من المفتاح مؤقتاً بسبب اتصال الشبكة أو المهلة. يمكنك المحاولة مرة أخرى.",
        )

    note_part = f" {extra_note}" if extra_note else ""
    return KeyValidationItem(
        key_hint=hint,
        status="invalid",
        is_valid=False,
        message=f"تعذر قبول المفتاح من خادم Google ({short_reason}).{note_part}",
    )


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

    model_name = settings.LLM_MODEL_NAME
    dev_exc: Optional[Exception] = None
    last_exc: Optional[Exception] = None
    initial_vertex = is_vertex_express_key(clean_key)

    attempts: List[tuple[str, bool, bool]] = [(model_name, True, initial_vertex)]
    if clean_key.startswith("AQ.") and supports_vertexai_mode():
        alt_vertex = not initial_vertex
        attempts.append((model_name, True, alt_vertex))

    idx = 0
    while idx < len(attempts):
        probe_model, use_tb, use_vertex = attempts[idx]
        idx += 1
        try:
            await _invoke_validation_probe(clean_key, probe_model, use_tb, use_vertex)
            if clean_key.startswith("AQ."):
                mark_vertex_express_key(clean_key, use_vertex)
            return KeyValidationItem(
                key_hint=hint,
                status="valid",
                is_valid=True,
                message="المفتاح صالح ويعمل بنجاح.",
            )
        except Exception as exc:
            last_exc = exc
            if not use_vertex and dev_exc is None:
                dev_exc = exc
            err_lower = redact_api_keys(exc).lower()

            if use_tb and ("thinking" in err_lower or "thinking_budget" in err_lower):
                attempts.insert(idx, (probe_model, False, use_vertex))
                continue

            if (
                ("not_found" in err_lower or "404" in err_lower)
                and probe_model != "gemini-2.5-flash"
                and ("gemini-2.5-flash", use_tb, use_vertex) not in attempts
            ):
                attempts.append(("gemini-2.5-flash", use_tb, use_vertex))

            # If status is 429 quota, no need to probe further modes — the key authenticated cleanly
            status_code, _ = classify_user_key_exception(exc)
            if status_code == 429:
                if clean_key.startswith("AQ."):
                    mark_vertex_express_key(clean_key, use_vertex)
                dev_exc = exc
                break

    # Do not let a secondary Vertex Express probe ("Agent Platform API has not been used")
    # mask the primary Gemini Developer API error when an AI Studio key fails.
    primary_exc = dev_exc or last_exc or RuntimeError("Unknown error")
    extra_note = ""

    # Diagnostic check: if primary model failed with non-429 on Developer API, test gemini-2.5-flash
    # to clarify whether the key itself is invalid or only settings.LLM_MODEL_NAME is blocked.
    if dev_exc is not None and model_name != "gemini-2.5-flash":
        primary_status, _ = classify_user_key_exception(primary_exc)
        if primary_status != 429:
            try:
                await _invoke_validation_probe(clean_key, "gemini-2.5-flash", True, False)
                extra_note = f"(المفتاح نفسه يعمل على gemini-2.5-flash لكن الموديل '{model_name}' مرفوض من حسابك)"
            except Exception:
                pass

    return _classify_validation_failure(clean_key, primary_exc, extra_note=extra_note)


@router.post(
    "/validate-keys",
    response_model=ValidateKeysResponse,
    summary="Validate user-supplied Gemini API keys",
)
async def validate_keys_endpoint(payload: ValidateKeysRequest):
    results = await asyncio.gather(
        *(_validate_single_gemini_key(k) for k in payload.keys)
    )
    return ValidateKeysResponse(results=list(results))


@router.post(
    "/ask",
    response_model=ChatResponse,
    response_model_exclude_none=True,
    summary="Get a chat response based on RAG",
)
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
        if is_using_user_keys():
            active_hints = [_mask_key_hint(k) for k in gemini_key_manager.get_all_keys()]
            key_source_log = f"BYOK ({len(active_hints)} key(s): {', '.join(active_hints) or 'none'})"
        else:
            key_source_log = f"Platform (default, {len(gemini_key_manager.get_all_keys())} server key(s))"
        logger.info(
            f"🚀 [{current_time}] Received API request for /ask | Session ID: {request.session_id} | Domain: {domain_str} | KeySource: {key_source_log}"
        )

        response_data = await orchestrator.generate_chat_response(
            query=request.query,
            domain=domain_str,
            session_id=request.session_id,
            response_mode=request.response_mode or "student",
            preferred_engine=request.preferred_engine,
        )

        return response_data

    except UserApiKeyError as uke:
        logger.warning(
            f"[ChatEndpoint] BYOK Gemini error (HTTP {uke.status_code}): {uke.message}"
        )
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
        raise HTTPException(
            status_code=500, detail="Error processing audio transcription"
        )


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
            preferred_engine=request.preferred_engine,
        )
        return result
    except UserApiKeyError as uke:
        logger.warning(
            f"[ChunksEndpoint] BYOK Gemini error (HTTP {uke.status_code}): {uke.message}"
        )
        raise HTTPException(status_code=uke.status_code, detail=uke.message)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chunks endpoint: {redact_api_keys(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal Server Error")
    finally:
        reset_user_gemini_keys(key_token)
