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

import json
import logging
import asyncio
import re
import time
from collections import Counter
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
    is_key_auth_rejection,
    is_model_not_found_error,
    is_transient_gemini_error,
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
from services.ai_rag_engine.app.observability import flow

logger = logging.getLogger(__name__)

FLOW_TOTAL_STAGES = 8


def _flow_response_summary(response_data: dict) -> str:
    answer = str((response_data or {}).get("answer") or "")
    citations = (response_data or {}).get("citations") or {}
    paragraphs = (response_data or {}).get("paragraphs") or []
    cited_paragraphs = sum(1 for p in paragraphs if p.get("citation_ids"))
    return (
        f"answer_chars={len(answer)} | paragraphs={len(paragraphs)} "
        f"(cited={cited_paragraphs}) | citation_refs={len(citations)}"
    )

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


_DEFAULT_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)

_EXCLUDED_MODEL_SUBSTRINGS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "robotics",
    "computer-use",
    "live",
    "native-audio",
    "aqa",
)


def _is_transient_probe_error(
    exc: Exception, safe_err_lower: Optional[str] = None
) -> bool:
    return is_transient_gemini_error(exc, safe_err_lower)


def _is_model_not_found_error(err_lower: str) -> bool:
    return is_model_not_found_error(None, err_lower)


def _is_key_auth_rejection(err_lower: str) -> bool:
    return is_key_auth_rejection(None, err_lower)


def _extract_suggested_models(err_text: str) -> List[str]:
    matches = re.findall(
        r"(?:use|try|switch to)\s+models/(gemini-[a-zA-Z0-9._-]+)",
        err_text or "",
        flags=re.IGNORECASE,
    )
    seen = set()
    ordered: List[str] = []
    for name in matches:
        clean = name.rstrip(".,;:)'\"")
        if clean and clean not in seen:
            seen.add(clean)
            ordered.append(clean)
    return ordered


def _list_key_flash_models(clean_key: str) -> List[str]:
    """Queries Developer API models.list() for active generateContent Gemini models available to this key."""
    try:
        from google import genai
    except Exception:
        return []

    client = genai.Client(
        api_key=clean_key,
        vertexai=False,
        http_options={"timeout": 8000},
    )
    candidates: List[tuple[tuple[int, int, int, str], str]] = []
    try:
        for model in client.models.list():
            raw_name = getattr(model, "name", "") or ""
            short = raw_name.removeprefix("models/").strip()
            lower = short.lower()
            if not lower.startswith("gemini-"):
                continue
            if any(bad in lower for bad in _EXCLUDED_MODEL_SUBSTRINGS):
                continue
            actions = getattr(model, "supported_actions", None)
            if actions and not any(
                "generatecontent" in str(a).lower() for a in actions
            ):
                continue
            is_flash = 1 if "flash" in lower else 0
            is_stable = 0 if ("exp" in lower or "preview" in lower) else 1
            nums = [int(n) for n in re.findall(r"\d+", lower)[:2]]
            ver = (nums[0] * 100 + (nums[1] if len(nums) > 1 else 0)) if nums else 0
            candidates.append(((is_flash, is_stable, ver, short), short))
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in candidates]


async def _collect_fallback_models(
    clean_key: str,
    primary_model: str,
    primary_exc: Exception,
) -> List[str]:
    """Builds an ordered deduplicated list of active fallback Developer API models to probe."""
    suggested = _extract_suggested_models(redact_api_keys(primary_exc))
    discovered: List[str] = []
    try:
        discovered = await asyncio.wait_for(
            asyncio.to_thread(_list_key_flash_models, clean_key),
            timeout=10,
        )
    except Exception as exc:
        logger.debug(
            f"[KeyValidation] Could not list models for fallback: {redact_api_keys(exc)[:180]}"
        )

    ordered: List[str] = []
    seen = {primary_model}

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)

    for name in suggested:
        _add(name)

    # Prefer known stable Flash targets confirmed in live catalog first, then any active discovered Flash model
    if discovered:
        discovered_set = set(discovered)
        for name in _DEFAULT_FALLBACK_MODELS:
            if name in discovered_set:
                _add(name)
        for name in discovered:
            if "flash" in name.lower():
                _add(name)

    for name in _DEFAULT_FALLBACK_MODELS:
        _add(name)

    return ordered[:4]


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
    # Run synchronous invoke in a worker thread to avoid google-genai's
    # unawaited ClientResponse.json warning under async timeout cancellation.
    await asyncio.wait_for(
        asyncio.to_thread(llm.invoke, [HumanMessage(content="1")]),
        timeout=22,
    )


async def _probe_model_resilient(
    clean_key: str,
    model_name: str,
    force_vertex: bool,
) -> None:
    """Invokes the probe and automatically retries once without thinking_budget if rejected."""
    try:
        await _invoke_validation_probe(clean_key, model_name, True, force_vertex)
    except Exception as exc:
        if "thinking" in redact_api_keys(exc).lower():
            await _invoke_validation_probe(clean_key, model_name, False, force_vertex)
            return
        raise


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
    note_part = f" {extra_note}" if extra_note else ""
    logger.warning(
        f"[KeyValidation] Key {hint} rejected (model={settings.LLM_MODEL_NAME}, vertex_supported={supports_vertexai_mode()}): {safe_raw[:340]}"
    )

    if _is_key_auth_rejection(safe_err):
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
        return KeyValidationItem(
            key_hint=hint,
            status="invalid",
            is_valid=False,
            message=f"{classified_msg}{extra_hint}{note_part} [{short_reason}]",
        )

    if _is_transient_probe_error(exc, safe_err):
        is_overload = any(
            m in safe_err for m in ("503", "unavailable", "high demand")
        )
        base_msg = (
            "نموذج الفحص يعاني حالياً من ضغط مؤقت من خوادم Google."
            if is_overload
            else "تعذر التحقق من المفتاح مؤقتاً بسبب اتصال الشبكة أو المهلة."
        )
        return KeyValidationItem(
            key_hint=hint,
            status="error",
            is_valid=False,
            message=f"{base_msg}{note_part} يمكنك المحاولة مرة أخرى [{short_reason}]",
        )

    if _is_model_not_found_error(safe_err):
        return KeyValidationItem(
            key_hint=hint,
            status="error",
            is_valid=False,
            message=f"نموذج الفحص غير متاح حالياً لدى Google أو تم إيقافه.{note_part} [{short_reason}]",
        )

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

    vertex_modes = [initial_vertex]
    if clean_key.startswith("AQ.") and supports_vertexai_mode():
        vertex_modes.append(not initial_vertex)

    for use_vertex in vertex_modes:
        try:
            await _probe_model_resilient(clean_key, model_name, use_vertex)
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

            status_code, _ = classify_user_key_exception(exc)
            if status_code == 429:
                if clean_key.startswith("AQ."):
                    mark_vertex_express_key(clean_key, use_vertex)
                dev_exc = exc
                break

            # Overload / gateway timeout / deprecated model ID won't be resolved by Vertex Express
            if _is_transient_probe_error(exc, err_lower) or _is_model_not_found_error(err_lower):
                break

    # Do not let a secondary Vertex Express probe ("Agent Platform API has not been used")
    # mask the primary Gemini Developer API error when an AI Studio key fails.
    primary_exc = dev_exc or last_exc or RuntimeError("Unknown error")
    extra_note = ""

    # Fallback / diagnostic check on Developer API against active Gemini Flash models:
    # - If primary failed due to 404 model retirement or transient 503/504 overload and an active model succeeds,
    #   accept the key as valid with a clear explanation naming the verified model.
    # - If primary rejected with 403/other permission issue, check an active model to isolate key vs model scope.
    if dev_exc is not None and classify_user_key_exception(primary_exc)[0] != 429:
        primary_lower = redact_api_keys(primary_exc).lower()
        primary_is_transient = _is_transient_probe_error(primary_exc, primary_lower)
        primary_is_404 = _is_model_not_found_error(primary_lower)
        fallback_models = await _collect_fallback_models(clean_key, model_name, primary_exc)

        for fb_model in fallback_models:
            try:
                await _probe_model_resilient(clean_key, fb_model, False)
                if primary_is_transient or primary_is_404:
                    if clean_key.startswith("AQ."):
                        mark_vertex_express_key(clean_key, False)
                    return KeyValidationItem(
                        key_hint=hint,
                        status="valid",
                        is_valid=True,
                        message=(
                            f"المفتاح صالح ويعمل بنجاح (تم التحقق عبر {fb_model} "
                            f"نظراً لتعذر أو ضغط النموذج الأساسي {model_name})."
                        ),
                    )
                extra_note = f"(المفتاح نفسه يعمل على {fb_model} لكن الموديل '{model_name}' مرفوض من حسابك)"
                break
            except Exception as fallback_exc:
                fb_status, _ = classify_user_key_exception(fallback_exc)
                if fb_status == 429:
                    return _classify_validation_failure(clean_key, fallback_exc)
                fb_lower = redact_api_keys(fallback_exc).lower()
                if _is_key_auth_rejection(fb_lower):
                    if primary_is_transient or primary_is_404:
                        primary_exc = fallback_exc
                    break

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
    flow_started = False
    flow_ok = False
    flow_summary = ""
    flow_start = time.perf_counter()
    try:
        domain_str = DOMAIN_MAPPING.get(request.domain)
        if not domain_str:
            logger.warning(f"Invalid domain ID received: {request.domain}")
            raise HTTPException(status_code=400, detail="Invalid domain ID")

        key_token = _bind_request_gemini_keys(x_gemini_api_keys, request.user_api_keys)

        if is_using_user_keys():
            active_hints = [_mask_key_hint(k) for k in gemini_key_manager.get_all_keys()]
            key_source_log = f"BYOK ({len(active_hints)} key(s): {', '.join(active_hints) or 'none'})"
        else:
            key_source_log = f"Platform ({len(gemini_key_manager.get_all_keys())} server key(s))"
        logger.info(
            "[ChatEndpoint] /ask received | session=%s | domain=%s | key_source=%s",
            request.session_id,
            domain_str,
            key_source_log,
        )
        flow.begin(
            endpoint="POST /v1/chat/ask",
            query=request.query,
            session_id=request.session_id,
            domain=domain_str,
            mode=request.response_mode or "student",
            engine=request.preferred_engine,
            retrieval_mode=request.retrieval_mode,
            book_id=request.book_id,
            source_scope=request.source_scope,
        )
        flow.line(f"key source     : {key_source_log}")
        flow_started = True

        response_data = await orchestrator.generate_chat_response(
            query=request.query,
            domain=domain_str,
            session_id=request.session_id,
            response_mode=request.response_mode or "student",
            preferred_engine=request.preferred_engine,
            retrieval_mode=request.retrieval_mode,
            book_id=request.book_id,
            source_scope=request.source_scope,
            genres=request.genres,
        )
        flow_ok = True
        flow_summary = _flow_response_summary(response_data)
        return response_data

    except UserApiKeyError as uke:
        flow_summary = f"BYOK error HTTP {uke.status_code}"
        logger.warning(
            f"[ChatEndpoint] BYOK Gemini error (HTTP {uke.status_code}): {uke.message}"
        )
        raise HTTPException(status_code=uke.status_code, detail=uke.message)
    except HTTPException as he:
        flow_summary = f"HTTP {he.status_code}: {he.detail}"
        raise
    except Exception as e:
        flow_summary = f"error: {type(e).__name__}: {redact_api_keys(e)}"
        logger.error(f"Error in chat endpoint: {redact_api_keys(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal Server Error")
    finally:
        if flow_started:
            flow.end(
                ok=flow_ok,
                duration_s=time.perf_counter() - flow_start,
                summary=flow_summary,
            )
        reset_user_gemini_keys(key_token)


@router.post(
    "/ask-stream",
    summary="Stream RAG pipeline stages and answer tokens via SSE",
)
async def chat_stream_endpoint(
    request: ChatRequest,
    x_gemini_api_keys: Optional[str] = Header(default=None, alias="X-Gemini-Api-Keys"),
):
    domain_str = DOMAIN_MAPPING.get(request.domain)
    if not domain_str:
        logger.warning(f"Invalid domain ID received: {request.domain}")
        raise HTTPException(status_code=400, detail="Invalid domain ID")

    async def event_generator():
        key_token = None
        stream_started = time.perf_counter()
        event_counts: Counter[str] = Counter()
        terminal_event = "missing"
        complete_data: dict = {}
        failure_summary = ""
        logger.info(
            "[ChatStream] /ask-stream received | session=%s | domain=%s | mode=%s | engine=%s | retrieval=%s",
            request.session_id,
            domain_str,
            request.response_mode or "student",
            request.preferred_engine or "runtime",
            request.retrieval_mode or "runtime",
        )
        flow.begin(
            endpoint="POST /v1/chat/ask-stream (SSE)",
            query=request.query,
            session_id=request.session_id,
            domain=domain_str,
            mode=request.response_mode or "student",
            engine=request.preferred_engine,
            retrieval_mode=request.retrieval_mode,
            book_id=request.book_id,
            source_scope=request.source_scope,
        )
        try:
            key_token = _bind_request_gemini_keys(x_gemini_api_keys, request.user_api_keys)
            if is_using_user_keys():
                active_hints = [_mask_key_hint(k) for k in gemini_key_manager.get_all_keys()]
                key_source_log = f"BYOK ({len(active_hints)} key(s): {', '.join(active_hints) or 'none'})"
            else:
                key_source_log = f"Platform ({len(gemini_key_manager.get_all_keys())} server key(s))"
            flow.line(f"key source     : {key_source_log}")
            async for event in orchestrator.generate_chat_stream(
                query=request.query,
                domain=domain_str,
                session_id=request.session_id,
                response_mode=request.response_mode or "student",
                preferred_engine=request.preferred_engine,
                retrieval_mode=request.retrieval_mode,
                book_id=request.book_id,
                source_scope=request.source_scope,
                genres=request.genres,
            ):
                event_name = str(event.get("event", "unknown"))
                event_counts[event_name] += 1
                if event_name in {"complete", "error"}:
                    terminal_event = event_name
                    if event_name == "complete":
                        complete_data = event.get("data") or {}
                    else:
                        failure_summary = f"error event: {event.get('message', '-')}"
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except UserApiKeyError as uke:
            terminal_event = "error"
            event_counts["error"] += 1
            failure_summary = f"BYOK error HTTP {uke.status_code}"
            logger.warning(
                f"[ChatStreamEndpoint] BYOK Gemini error (HTTP {uke.status_code}): {uke.message}"
            )
            payload = {
                "event": "error",
                "status_code": uke.status_code,
                "message": uke.message,
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as e:
            terminal_event = "error"
            event_counts["error"] += 1
            failure_summary = f"error: {type(e).__name__}: {redact_api_keys(e)}"
            logger.error(f"Error in chat stream endpoint: {redact_api_keys(e)}", exc_info=True)
            payload = {
                "event": "error",
                "status_code": 500,
                "message": "Internal Server Error",
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            reset_user_gemini_keys(key_token)
            elapsed = time.perf_counter() - stream_started
            logger.info(
                "[ChatStream] stream_completed terminal=%s duration_ms=%.2f event_counts=%s",
                terminal_event,
                elapsed * 1000,
                dict(event_counts),
            )
            if terminal_event == "complete":
                summary = f"{_flow_response_summary(complete_data)} | stream_events={dict(event_counts)}"
            else:
                summary = f"{failure_summary or 'stream ended without complete event'} | stream_events={dict(event_counts)}"
            flow.end(
                ok=terminal_event == "complete",
                duration_s=elapsed,
                summary=summary,
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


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
            retrieval_mode=request.retrieval_mode,
            genres=request.genres,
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
