"""client.py
-----------
Small, dependency-light HTTP tool client for external fatwa sites.

Features:
- per-host politeness delay (rate limiting)
- in-memory TTL cache
- bounded retries with exponential backoff
- quiet failure: raises ``ExternalToolError`` so callers can skip a site
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)


class ExternalToolError(RuntimeError):
    """Raised when an external tool request fails after retries."""


@dataclass
class _CacheEntry:
    value: str
    expires_at: float


class TTLCache:
    """Minimal in-memory TTL cache (no external dependency)."""

    def __init__(self, max_size: int = 256):
        self.max_size = max(1, int(max_size))
        self._store: Dict[Tuple[Any, ...], _CacheEntry] = {}

    def get(self, key: Tuple[Any, ...]) -> Optional[str]:
        entry = self._store.get(key)
        if not entry:
            return None
        if entry.expires_at <= time.monotonic():
            self._store.pop(key, None)
            return None
        return entry.value

    def set(self, key: Tuple[Any, ...], value: str, ttl: float) -> None:
        if ttl <= 0:
            return
        if len(self._store) >= self.max_size:
            # Drop the oldest entry (insertion order in dicts is preserved).
            oldest = next(iter(self._store))
            self._store.pop(oldest, None)
        self._store[key] = _CacheEntry(value=value, expires_at=time.monotonic() + ttl)

    def clear(self) -> None:
        self._store.clear()


class HttpToolClient:
    """Async HTTP client with rate-limit, retry and cache semantics."""

    def __init__(
        self,
        *,
        timeout: float = 4.0,
        max_retries: int = 1,
        cache_ttl: float = 1800.0,
        min_interval: float = 0.25,
        client: Optional[httpx.AsyncClient] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        user_agent: str = "ZadRAG-FatwaMCP/1.0 (+https://zad.ai)",
    ):
        self.timeout = max(0.1, float(timeout))
        self.max_retries = max(0, int(max_retries))
        self.cache_ttl = max(0.0, float(cache_ttl))
        self.min_interval = max(0.0, float(min_interval))
        self._user_agent = user_agent
        self._transport = transport
        self._client = client
        self._owns_client = client is None
        self.cache = TTLCache()
        self._host_locks: Dict[str, asyncio.Lock] = {}
        self._host_last_request: Dict[str, float] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                transport=self._transport,
                headers={"User-Agent": self._user_agent, "Accept-Language": "ar,en;q=0.5"},
                follow_redirects=True,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    async def _respect_rate_limit(self, host: str) -> None:
        if self.min_interval <= 0:
            return
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            last = self._host_last_request.get(host, 0.0)
            wait = self.min_interval - (time.monotonic() - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._host_last_request[host] = time.monotonic()

    async def fetch_text(
        self,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Fetches a text/HTML/JSON response body with cache + retries."""
        cache_key = (url, tuple(sorted((str(k), str(v)) for k, v in (params or {}).items())))
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        client = self._get_client()
        host = urlparse(url).netloc or url
        attempts = self.max_retries + 1
        last_error: Optional[BaseException] = None

        for attempt in range(attempts):
            try:
                await self._respect_rate_limit(host)
                response = await client.get(url, params=params)
                if response.status_code >= 500 or response.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                text = response.text
                self.cache.set(cache_key, text, self.cache_ttl)
                return text
            except Exception as exc:  # noqa: BLE001 - intentionally quiet per-site failure
                last_error = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(0.5 * (2 ** attempt), 2.0))
                    continue
        logger.warning("[FatwaMCP] Fetch failed for %s: %s", host, last_error)
        raise ExternalToolError(f"Failed to fetch {host}: {last_error}") from last_error
