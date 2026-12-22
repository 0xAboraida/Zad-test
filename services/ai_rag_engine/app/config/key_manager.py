"""
key_manager.py
--------------
Thread-safe API Key Rotation Manager.

Flow:
    1. Parsing: Reads a comma-separated list of API keys from the settings.
    2. Rotation: Whenever `get_next_key()` is called, it returns the current key and safely increments the index to the next key.
    3. Thread Safety: Uses `threading.Lock()` to ensure that multiple concurrent async requests don't corrupt the rotation index.

Why a Key Manager?
    Free-tier LLM APIs (like Gemini) have strict Rate Limits (e.g., 15 requests per minute). 
    To support production-level traffic for a RAG system, we use multiple API keys. 
    This manager guarantees that keys are rotated evenly in a round-robin fashion 
    across all incoming user requests, effectively bypassing rate limits.
"""

import asyncio
import hashlib
import logging
import re
import threading
from collections import OrderedDict
from contextvars import ContextVar, Token
from typing import Dict, List, Optional, Tuple
from services.ai_rag_engine.app.config.settings import settings

logger = logging.getLogger(__name__)

_GEMINI_KEY_PATTERN = re.compile(r"(?:AIza[0-9A-Za-z_-]{10,}|AQ\.[0-9A-Za-z_.-]{10,})")
_VERTEX_CACHE_LOCK = threading.Lock()
_VERTEX_EXPRESS_KEYS: "OrderedDict[str, bool]" = OrderedDict()
_VERTEX_CACHE_MAX = 256
_VERTEX_FIELD_SUPPORTED: Optional[bool] = None

QUOTA_MARKERS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "rate limit",
    "ratelimit",
    "too many requests",
)

TRANSIENT_GEMINI_MARKERS = (
    "timed out",
    "timeout",
    "deadline_exceeded",
    "deadline expired",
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
    "unavailable",
    "high demand",
)

MODEL_NOT_FOUND_MARKERS = (
    "404",
    "not_found",
    "is no longer available",
)

AUTH_REJECTION_MARKERS = (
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


def supports_vertexai_mode() -> bool:
    """Checks once whether the installed ChatGoogleGenerativeAI accepts vertexai=True."""
    global _VERTEX_FIELD_SUPPORTED
    if _VERTEX_FIELD_SUPPORTED is not None:
        return _VERTEX_FIELD_SUPPORTED
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        fields = getattr(ChatGoogleGenerativeAI, "model_fields", None) or getattr(
            ChatGoogleGenerativeAI, "__fields__", {}
        )
        _VERTEX_FIELD_SUPPORTED = "vertexai" in fields
    except Exception:
        _VERTEX_FIELD_SUPPORTED = False
    return _VERTEX_FIELD_SUPPORTED


def _key_digest(api_key: str) -> str:
    return hashlib.sha256((api_key or "").strip().encode("utf-8")).hexdigest()


def is_vertex_express_key(api_key: str) -> bool:
    digest = _key_digest(api_key)
    with _VERTEX_CACHE_LOCK:
        return bool(_VERTEX_EXPRESS_KEYS.get(digest, False))


def mark_vertex_express_key(api_key: str, enabled: bool = True) -> None:
    digest = _key_digest(api_key)
    with _VERTEX_CACHE_LOCK:
        _VERTEX_EXPRESS_KEYS[digest] = enabled
        _VERTEX_EXPRESS_KEYS.move_to_end(digest)
        while len(_VERTEX_EXPRESS_KEYS) > _VERTEX_CACHE_MAX:
            _VERTEX_EXPRESS_KEYS.popitem(last=False)


def get_gemini_backend_kwargs(api_key: str, force_vertex: Optional[bool] = None) -> Dict[str, object]:
    """Returns explicit vertexai flag when supported so AQ. AI Studio keys stay on Developer API unless Vertex Express is chosen."""
    use_vertex = is_vertex_express_key(api_key) if force_vertex is None else bool(force_vertex)
    if supports_vertexai_mode():
        return {"vertexai": bool(use_vertex)}
    return {}


def get_gemini_candidate_models(primary_model: Optional[str] = None) -> List[str]:
    """Returns ordered, deduplicated Gemini model names starting with primary_model."""
    primary = (primary_model or settings.LLM_MODEL_NAME or "gemini-flash-lite-latest").strip()
    raw_fallbacks = getattr(settings, "GEMINI_FALLBACK_MODELS", "") or ""
    ordered: List[str] = []
    seen: set[str] = set()
    for name in [primary, *parse_api_keys(raw_fallbacks)]:
        clean = name.strip()
        if clean and clean not in seen:
            seen.add(clean)
            ordered.append(clean)
    return ordered


def get_gemini_extra_kwargs(
    api_key: str,
    model_name: str,
    force_vertex: Optional[bool] = None,
) -> Dict[str, object]:
    """Builds common Gemini kwargs (thinking_budget=0 for non-lite models + explicit vertexai flag)."""
    extra: Dict[str, object] = {}
    if "lite" not in (model_name or "").lower():
        extra["thinking_budget"] = 0
    extra.update(get_gemini_backend_kwargs(api_key, force_vertex=force_vertex))
    return extra


def is_transient_gemini_error(
    exc: Optional[BaseException], safe_err_lower: Optional[str] = None
) -> bool:
    """Returns True for Google overload, gateway timeout, or network transport failures."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    err_lower = safe_err_lower if safe_err_lower is not None else redact_api_keys(exc).lower()
    return any(marker in err_lower for marker in TRANSIENT_GEMINI_MARKERS)


def is_model_not_found_error(
    exc: Optional[BaseException], safe_err_lower: Optional[str] = None
) -> bool:
    """Returns True when the configured Gemini model ID is unavailable or retired."""
    err_lower = safe_err_lower if safe_err_lower is not None else redact_api_keys(exc).lower()
    return any(marker in err_lower for marker in MODEL_NOT_FOUND_MARKERS)


def is_key_auth_rejection(
    exc: Optional[BaseException], safe_err_lower: Optional[str] = None
) -> bool:
    """Returns True when Google rejected the key credentials or API permissions."""
    err_lower = safe_err_lower if safe_err_lower is not None else redact_api_keys(exc).lower()
    return any(marker in err_lower for marker in AUTH_REJECTION_MARKERS)


async def invoke_sync_with_timeout(fn, *args, timeout: float = 18.0, **kwargs):
    """Runs a sync LLM call in a worker thread with a hard asyncio timeout to avoid
    google-genai's unawaited aiohttp ClientResponse.json warnings."""
    return await asyncio.wait_for(
        asyncio.to_thread(fn, *args, **kwargs),
        timeout=timeout,
    )


async def call_with_aq_vertex_fallback(build_fn, invoke_fn, api_key: str):
    """Runs an async Gemini call, retrying once via Vertex Express only on auth/routing
    rejection (401) for AQ. keys, preserving the primary error if Vertex also fails."""
    try:
        client = build_fn(get_gemini_backend_kwargs(api_key))
        return await invoke_fn(client)
    except Exception as exc:
        status_code, _ = classify_user_key_exception(exc)
        if (
            status_code == 401
            and api_key.startswith("AQ.")
            and supports_vertexai_mode()
            and not is_vertex_express_key(api_key)
        ):
            try:
                vertex_client = build_fn(get_gemini_backend_kwargs(api_key, force_vertex=True))
                result = await invoke_fn(vertex_client)
                mark_vertex_express_key(api_key, True)
                return result
            except Exception:
                raise exc
        raise


async def call_gemini_with_fallbacks(
    build_fn,
    invoke_fn,
    api_key: str,
    models: Optional[List[str]] = None,
):
    """Runs an async Gemini call across candidate Gemini models on transient 503/504 or 404 errors."""
    candidates = models or get_gemini_candidate_models()
    for idx, model_name in enumerate(candidates):
        try:
            return await call_with_aq_vertex_fallback(
                lambda bk, m=model_name: build_fn(bk, m),
                invoke_fn,
                api_key,
            )
        except Exception as exc:
            has_next = idx + 1 < len(candidates)
            if has_next and (is_transient_gemini_error(exc) or is_model_not_found_error(exc)):
                logger.warning(
                    f"[GeminiFallback] Model '{model_name}' failed ({redact_api_keys(exc)[:140]}); trying '{candidates[idx + 1]}'."
                )
                continue
            raise


def redact_api_keys(value: object) -> str:
    """Masks any Google/Gemini API key substrings (AIza... and AQ....) so keys never leak into logs or responses."""
    if value is None:
        return ""
    return _GEMINI_KEY_PATTERN.sub(
        lambda m: "AIza***" if m.group(0).startswith("AIza") else "AQ.***",
        str(value),
    )


def parse_api_keys(raw_value: Optional[str]) -> List[str]:
    """Parses comma/newline/semicolon-separated keys and preserves unique order."""
    if not raw_value:
        return []
    seen = set()
    parsed: List[str] = []
    for part in re.split(r"[,;\s]+", raw_value):
        key = part.strip()
        if key and key not in seen:
            seen.add(key)
            parsed.append(key)
    return parsed


class UserApiKeyError(Exception):
    """Raised when BYOK user-provided Gemini API keys fail or exhaust quota."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = redact_api_keys(message)
        super().__init__(self.message)


def classify_user_key_exception(exc: Optional[BaseException]) -> Tuple[int, str]:
    """Maps a Gemini failure into an HTTP status code (401, 429, or 503) and safe Arabic guidance."""
    if exc is None:
        return (
            401,
            "لم يتم العثور على مفتاح Gemini شخصي صالح. يرجى إضافة مفتاح من إعدادات الملف الشخصي.",
        )

    safe_err = redact_api_keys(exc).lower()
    if any(marker in safe_err for marker in QUOTA_MARKERS):
        return (
            429,
            "نفدت الحصة المجانية أو تم تجاوز حد الطلبات لمفاتيح Gemini الخاصة بك حالياً. يمكنك إضافة مفتاح آخر أو التبديل مؤقتاً إلى مفاتيح المنصة.",
        )

    if is_transient_gemini_error(exc, safe_err) and not is_key_auth_rejection(exc, safe_err):
        return (
            503,
            "تواجه خوادم Google Gemini ضغطاً أو بطئاً مؤقتاً حالياً (وليس خللاً في مفتاح Gemini الخاص بك). يمكنك إعادة المحاولة أو التبديل مؤقتاً إلى مفاتيح المنصة.",
        )

    if is_model_not_found_error(exc, safe_err):
        return (
            503,
            "نموذج Gemini المستخدم غير متاح حالياً لدى Google (وليس خللاً في مفتاح Gemini الخاص بك). يمكنك المحاولة مرة أخرى أو التبديل مؤقتاً إلى مفاتيح المنصة.",
        )

    return (
        401,
        "مفتاح Gemini الشخصي غير صالح أو تم إلغاؤه. يرجى التحقق من المفتاح في إعدادات الملف الشخصي.",
    )


class _RequestKeyRing:
    """Thread-safe round-robin ring bound to a single async request context."""

    def __init__(self, keys: List[str]):
        self._keys: List[str] = list(keys)
        self._index = 0
        self._lock = threading.Lock()

    def get_next_key(self) -> str:
        if not self._keys:
            return ""
        with self._lock:
            key = self._keys[self._index]
            self._index = (self._index + 1) % len(self._keys)
            return key

    def get_all_keys(self) -> List[str]:
        return self._keys.copy()


_user_gemini_keys_ctx: ContextVar[Optional[_RequestKeyRing]] = ContextVar(
    "user_gemini_keys_ctx", default=None
)


def is_using_user_keys() -> bool:
    """Returns True when the current async request explicitly supplied user BYOK mode."""
    return _user_gemini_keys_ctx.get() is not None


def set_user_gemini_keys(keys: List[str]) -> Token:
    """Binds a request-isolated key ring for the active async context."""
    cleaned = []
    seen = set()
    for k in keys:
        trimmed = (k or "").strip()
        if trimmed and trimmed not in seen:
            seen.add(trimmed)
            cleaned.append(trimmed)
    return _user_gemini_keys_ctx.set(_RequestKeyRing(cleaned))


def reset_user_gemini_keys(token: Optional[Token]) -> None:
    """Restores the previous key context after request completion."""
    if token is not None:
        _user_gemini_keys_ctx.reset(token)


class APIKeyManager:
    """
    Manages API keys for round-robin rotation to avoid rate limits.
    Honors request-scoped BYOK keys when bound via ContextVar, falling back
    to platform keys only when BYOK mode is inactive.
    """
    def __init__(self, keys_string: str):
        self._keys: List[str] = [k.strip() for k in keys_string.split(",") if k.strip()]
        self._index = 0
        self._lock = threading.Lock()

    def get_next_key(self) -> str:
        """Returns the next available key in a round-robin fashion."""
        request_ring = _user_gemini_keys_ctx.get()
        if request_ring is not None:
            return request_ring.get_next_key()

        if not self._keys:
            return ""

        with self._lock:
            key = self._keys[self._index]
            self._index = (self._index + 1) % len(self._keys)
            return key

    def get_all_keys(self) -> List[str]:
        """Returns all active keys for the current request (user BYOK keys or server keys)."""
        request_ring = _user_gemini_keys_ctx.get()
        if request_ring is not None:
            return request_ring.get_all_keys()
        return self._keys.copy()


# Singleton instance of the manager for Gemini
gemini_key_manager = APIKeyManager(settings.GOOGLE_API_KEYS)


class SimpleAPIKeyManager:
    """Thread-safe round-robin API key manager (independent of Gemini BYOK context)."""

    def __init__(self, keys_string: str):
        seen = set()
        self._keys: List[str] = []
        for raw in (keys_string or "").split(","):
            k = raw.strip().strip('"').strip("'")
            if k and k not in seen:
                seen.add(k)
                self._keys.append(k)
        self._index = 0
        self._lock = threading.Lock()

    def get_next_key(self) -> str:
        if not self._keys:
            return ""
        with self._lock:
            key = self._keys[self._index]
            self._index = (self._index + 1) % len(self._keys)
            return key

    def get_all_keys(self) -> List[str]:
        """Returns keys starting from the next round-robin index so load spreads evenly."""
        if not self._keys:
            return []
        with self._lock:
            start = self._index
            self._index = (self._index + 1) % len(self._keys)
            return self._keys[start:] + self._keys[:start]


_groq_keys_raw = ",".join(
    part
    for part in (
        getattr(settings, "GROQ_API_KEYS", ""),
        getattr(settings, "GROQ_API_KEY", ""),
    )
    if part
)
groq_key_manager = SimpleAPIKeyManager(_groq_keys_raw)
