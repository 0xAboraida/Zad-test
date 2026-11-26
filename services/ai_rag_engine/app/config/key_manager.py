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

import re
import threading
from contextvars import ContextVar, Token
from typing import List, Optional, Tuple
from services.ai_rag_engine.app.config.settings import settings

_GEMINI_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{10,}")


def redact_api_keys(value: object) -> str:
    """Masks any Google API key substrings so keys never leak into logs or responses."""
    if value is None:
        return ""
    return _GEMINI_KEY_PATTERN.sub("AIza***", str(value))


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


def classify_user_key_exception(exc: Optional[Exception]) -> Tuple[int, str]:
    """Maps a Gemini failure into an HTTP status code (401 or 429) and safe Arabic guidance."""
    if exc is None:
        return (
            401,
            "لم يتم العثور على مفتاح Gemini شخصي صالح. يرجى إضافة مفتاح من إعدادات الملف الشخصي.",
        )

    safe_err = redact_api_keys(exc).lower()
    quota_markers = (
        "429",
        "resource_exhausted",
        "resource exhausted",
        "quota",
        "rate limit",
        "ratelimit",
        "too many requests",
    )
    if any(marker in safe_err for marker in quota_markers):
        return (
            429,
            "نفدت الحصة المجانية أو تم تجاوز حد الطلبات لمفاتيح Gemini الخاصة بك حالياً. يمكنك إضافة مفتاح آخر أو التبديل مؤقتاً إلى مفاتيح المنصة.",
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
