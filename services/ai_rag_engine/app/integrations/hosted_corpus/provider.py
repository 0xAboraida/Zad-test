"""Hosted corpus provider abstraction and HTTP adapter.

The rest of the application depends only on :class:`HostedCorpusProvider`
and the neutral data models. The concrete adapter and its configuration are
isolated here so the upstream provider can be replaced without touching the
retrieval pipeline, citations, or API responses.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote

import httpx

from .models import HostedPassage, HostedPassageDetail

logger = logging.getLogger(__name__)


class HostedCorpusError(Exception):
    """Base error for hosted corpus failures (messages stay neutral)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        reason: Optional[str] = None,
        retry_after: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason
        self.retry_after = float(retry_after or 0.0)


class HostedCorpusRateLimitError(HostedCorpusError):
    """Rate limit / quota refusal from the provider."""


class HostedCorpusAuthError(HostedCorpusError):
    """Missing, invalid, or unauthorized provider credentials."""


class HostedCorpusRequestError(HostedCorpusError):
    """Provider rejected the request shape or filters."""


class HostedCorpusProvider(ABC):
    """Provider-neutral contract used by the hosted retrieval path."""

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Whether credentials/base URL are available for calls."""

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        locale: str = "ar",
        exclude_ids: Optional[Sequence[str]] = None,
        filter_operator: str = "AND",
    ) -> List[HostedPassage]:
        """Run a semantic/lexical passage search."""

    @abstractmethod
    async def get_passage(
        self,
        passage_id: str,
        *,
        radius: int = 0,
        locale: str = "ar",
    ) -> HostedPassageDetail:
        """Fetch one passage with optional neighbouring context."""

    @abstractmethod
    async def lookup(
        self,
        kind: str,
        query: str,
        *,
        locale: str = "ar",
    ) -> List[Dict[str, Any]]:
        """Resolve an author or book name to candidate identifiers."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release any held network resources."""


def _parse_retry_after(response: httpx.Response, error_data: Dict[str, Any]) -> float:
    header_value = response.headers.get("Retry-After")
    if header_value:
        try:
            return max(0.0, float(header_value))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(header_value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    raw = error_data.get("retryAfter", error_data.get("retry_after"))
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 0.0


def _safe_json(response: httpx.Response) -> Dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


class QafHostedCorpusProvider(HostedCorpusProvider):
    """Concrete hosted corpus adapter (upstream provider details kept internal)."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.qaf.ai/v1",
        timeout_seconds: float = 12.0,
        max_retries: int = 2,
        retry_base_delay: float = 0.4,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._api_key = str(api_key or "").strip()
        self._base_url = str(base_url or "").rstrip("/")
        self._timeout = float(timeout_seconds or 12.0)
        self._max_retries = max(0, int(max_retries or 0))
        self._retry_base_delay = max(0.0, float(retry_base_delay or 0.0))
        self._client = client
        self._owns_client = client is None
        self._cooldown_until = 0.0
        self._cooldown_reason: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._base_url)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_client = True
        return self._client

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.is_configured:
            raise HostedCorpusAuthError("Hosted corpus is not configured")

        now = time.monotonic()
        if now < self._cooldown_until:
            raise HostedCorpusRateLimitError(
                f"Hosted corpus is cooling down ({self._cooldown_reason or 'rate_limit'})",
                status_code=429,
                reason=self._cooldown_reason or "minute",
                retry_after=max(0.0, self._cooldown_until - now),
            )

        client = self._get_client()
        url = f"{self._base_url}{path}"
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            try:
                response = await client.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    headers=self._headers(),
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._retry_base_delay * (2 ** attempt))
                    continue
                raise HostedCorpusError("Hosted corpus request failed (network error)") from exc
            except httpx.HTTPError as exc:
                raise HostedCorpusError("Hosted corpus request failed") from exc

            status = int(response.status_code)
            if status == 200:
                payload = _safe_json(response)
                if not payload and response.content:
                    raise HostedCorpusError("Hosted corpus returned an invalid response")
                return payload

            payload = _safe_json(response)
            data = payload.get("data") if isinstance(payload.get("data"), dict) else {}

            if status == 429:
                reason = str(data.get("reason") or "minute").strip().lower() or "minute"
                retry_after = _parse_retry_after(response, data)
                if reason in ("minute", "week") and retry_after > 0:
                    self._cooldown_until = max(
                        self._cooldown_until,
                        time.monotonic() + retry_after,
                    )
                    self._cooldown_reason = reason
                if reason == "invalid_keys":
                    raise HostedCorpusAuthError(
                        "Hosted corpus authentication failed (invalid key limit)",
                        status_code=429,
                        reason=reason,
                        retry_after=retry_after,
                    )
                raise HostedCorpusRateLimitError(
                    f"Hosted corpus rate limited ({reason})",
                    status_code=429,
                    reason=reason,
                    retry_after=retry_after,
                )

            if status in (401, 403):
                raise HostedCorpusAuthError(
                    f"Hosted corpus authentication failed (status={status})",
                    status_code=status,
                )

            if status in (500, 503):
                if attempt + 1 < attempts:
                    await asyncio.sleep(self._retry_base_delay * (2 ** attempt))
                    continue
                raise HostedCorpusError(
                    f"Hosted corpus service unavailable (status={status})",
                    status_code=status,
                )

            if status in (400, 413, 422):
                raise HostedCorpusRequestError(
                    f"Hosted corpus rejected the request (status={status})",
                    status_code=status,
                )

            raise HostedCorpusError(
                f"Hosted corpus request failed (status={status})",
                status_code=status,
            )

        raise HostedCorpusError("Hosted corpus request failed")

    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        locale: str = "ar",
        exclude_ids: Optional[Sequence[str]] = None,
        filter_operator: str = "AND",
    ) -> List[HostedPassage]:
        body: Dict[str, Any] = {
            "query": str(query or ""),
            "limit": max(1, min(20, int(limit or 10))),
            "locale": "en" if str(locale).lower() == "en" else "ar",
        }
        if filters:
            body["filters"] = filters
            body["filterOperator"] = "OR" if str(filter_operator).upper() == "OR" else "AND"
        if exclude_ids:
            body["excludeIds"] = [str(item) for item in list(exclude_ids)[:200] if item]

        payload = await self._request("POST", "/search", json_body=body)
        results = payload.get("results") or []
        if not isinstance(results, list):
            return []
        passages: List[HostedPassage] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            try:
                passages.append(HostedPassage.from_api(item))
            except Exception:  # noqa: BLE001 - skip malformed result items
                continue
        return passages

    async def get_passage(
        self,
        passage_id: str,
        *,
        radius: int = 0,
        locale: str = "ar",
    ) -> HostedPassageDetail:
        safe_id = quote(str(passage_id or ""), safe="")
        clamped_radius = max(0, min(5, int(radius or 0)))
        payload = await self._request(
            "GET",
            f"/passages/{safe_id}",
            params={
                "radius": clamped_radius,
                "locale": "en" if str(locale).lower() == "en" else "ar",
            },
        )
        return HostedPassageDetail.from_api(payload)

    async def lookup(
        self,
        kind: str,
        query: str,
        *,
        locale: str = "ar",
    ) -> List[Dict[str, Any]]:
        lookup_type = str(kind or "").strip().lower()
        if lookup_type not in ("author", "book"):
            raise HostedCorpusRequestError("Unsupported lookup type")
        payload = await self._request(
            "GET",
            "/catalog/lookup",
            params={
                "type": lookup_type,
                "query": str(query or "")[:200],
                "locale": "en" if str(locale).lower() == "en" else "ar",
            },
        )
        candidates = payload.get("candidates") or []
        if not isinstance(candidates, list):
            return []
        return [item for item in candidates if isinstance(item, dict)]

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None
