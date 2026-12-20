"""Request-scoped, privacy-safe observability for the RAG API."""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)

_SENSITIVE_PATTERNS = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(
        r"(?i)\b(authorization\s*[:=]\s*bearer|api[_-]?key|access[_-]?token|secret)"
        r"(\s*[:=]\s*['\"]?)[^\s,'\"}]+"
    ),
)


def _redact(value: str) -> str:
    value = _SENSITIVE_PATTERNS[0].sub("[REDACTED_API_KEY]", value)
    value = _SENSITIVE_PATTERNS[1].sub("[REDACTED_TOKEN]", value)
    return _SENSITIVE_PATTERNS[2].sub(r"\1\2[REDACTED]", value)


class JsonLogFormatter(logging.Formatter):
    """Emit one JSON object per log line so HF logs are searchable and parseable."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": _redact(record.getMessage()),
        }
        for key in (
            "event",
            "method",
            "path",
            "status_code",
            "duration_ms",
            "bytes_sent",
            "response_complete",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = _redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


class RequestAuditMiddleware:
    """Log request lifecycle, including when a streamed response really finishes."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self.logger = logging.getLogger("zad.observability.request")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._header(scope, b"x-request-id") or uuid.uuid4().hex
        request_id = request_id[:128]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500
        bytes_sent = 0
        response_complete = False
        path = scope.get("path", "")
        method = scope.get("method", "")

        self.logger.info(
            "request_started",
            extra={"event": "request_started", "method": method, "path": path},
        )

        async def audited_send(message: Message) -> None:
            nonlocal status_code, bytes_sent, response_complete
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("ascii", "ignore")))
                message["headers"] = headers
            elif message["type"] == "http.response.body":
                bytes_sent += len(message.get("body", b""))
                if not message.get("more_body", False):
                    response_complete = True
            await send(message)

        try:
            await self.app(scope, receive, audited_send)
        except Exception:
            self.logger.exception(
                "request_failed",
                extra={"event": "request_failed", "method": method, "path": path},
            )
            raise
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            self.logger.info(
                "request_completed",
                extra={
                    "event": "request_completed",
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                    "bytes_sent": bytes_sent,
                    "response_complete": response_complete,
                },
            )
            request_id_var.reset(token)

    @staticmethod
    def _header(scope: Scope, name: bytes) -> str | None:
        for key, value in scope.get("headers", []):
            if key.lower() == name:
                try:
                    return value.decode("ascii")
                except UnicodeDecodeError:
                    return None
        return None
