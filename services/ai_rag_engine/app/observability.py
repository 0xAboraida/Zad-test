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


FLOW_LOGGER_NAME = "zad.flow"
_flow_logger = logging.getLogger(FLOW_LOGGER_NAME)


class FlowTrace:
    """Readable, request-correlated trace of the full RAG request lifecycle.

    Every line is emitted through the dedicated ``zad.flow`` logger so the
    terminal formatter can print the trace without per-line prefixes while the
    JSON formatter still records it as a single request-scoped log record.
    """

    WIDTH = 96

    @staticmethod
    def _one_line(value: Any, limit: int = 600) -> str:
        text = " ".join(str(value if value is not None else "").split())
        if len(text) <= limit:
            return text
        return text[: limit - 1] + "…"

    def _emit(self, message: str, level: int = logging.INFO) -> None:
        _flow_logger.log(level, message)

    @staticmethod
    def _rid() -> str:
        rid = request_id_var.get()
        return (rid or "-")[:8]

    def begin(
        self,
        *,
        endpoint: str,
        query: str,
        session_id: Any = None,
        domain: Any = None,
        mode: Any = None,
        engine: Any = None,
        retrieval_mode: Any = None,
        book_id: Any = None,
        source_scope: Any = None,
    ) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "",
            "=" * self.WIDTH,
            f" ZAD RAG REQUEST  |  #{self._rid()}  |  {now}",
            "-" * self.WIDTH,
            f" endpoint      : {endpoint}",
            f" question      : {self._one_line(query, 700)}",
            f" session_id    : {session_id if session_id is not None else '-'}",
            f" domain        : {domain or 'auto'}",
            f" response_mode : {mode or '-'}",
            f" engine        : {engine or 'runtime default'}",
            f" retrieval_mode: {retrieval_mode or 'runtime default'}",
        ]
        if book_id is not None:
            lines.append(f" book_id       : {book_id}")
        if source_scope:
            lines.append(f" source_scope  : {source_scope}")
        lines.append("=" * self.WIDTH)
        self._emit("\n".join(lines))

    def stage(self, index: int, total: int, title: str) -> None:
        label = f"[{index}/{total}] {title}"
        remaining = max(8, self.WIDTH - len(label) - 2)
        left = remaining // 2
        right = remaining - left
        self._emit(f"\n{'-' * left} {label} {'-' * right}")

    def line(self, text: str) -> None:
        self._emit(f"  {text}")

    def kv(self, label: str, value: Any) -> None:
        self._emit(f"  {str(label).ljust(14)}: {value}")

    def note(self, text: str, level: int = logging.WARNING) -> None:
        self._emit(f"  ! {text}", level=level)

    def end(self, *, ok: bool, duration_s: float, summary: str = "") -> None:
        status = "COMPLETED" if ok else "FAILED"
        lines = ["", "-" * self.WIDTH]
        if summary:
            lines.append(f" summary : {self._one_line(summary, 900)}")
        lines.append(f" result  : {status} | total={duration_s:.2f}s | request=#{self._rid()}")
        lines.append("=" * self.WIDTH)
        lines.append("")
        self._emit("\n".join(lines), level=logging.INFO if ok else logging.ERROR)


flow = FlowTrace()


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


class PrettyLogFormatter(logging.Formatter):
    """Clean, readable single-line / structured terminal formatter for local debugging."""

    _LEVEL_COLORS = {
        "DEBUG": "\033[90m",
        "INFO": "\033[96m",
        "WARNING": "\033[93m",
        "ERROR": "\033[91m",
        "CRITICAL": "\033[1;91m",
    }
    _RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        # The flow trace is already fully formatted (banner, separators, indentation).
        if record.name == FLOW_LOGGER_NAME:
            return _redact(record.getMessage())

        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        rid = request_id_var.get()
        short_rid = rid[:8] if rid and rid != "-" else "--------"
        color = self._LEVEL_COLORS.get(record.levelname, "")
        level = f"{color}{record.levelname:<7}{self._RESET}"
        name = record.name.split(".")[-1]
        msg = _redact(record.getMessage())
        extras: list[str] = []
        for key in (
            "event",
            "method",
            "path",
            "status_code",
            "duration_ms",
            "bytes_sent",
            "response_complete",
        ):
            val = getattr(record, key, None)
            if val is not None:
                extras.append(f"{key}={val}")
        extra_str = f"  [{', '.join(extras)}]" if extras else ""
        line = f"{ts} | {level} | #{short_rid} | {name:<24} | {msg}{extra_str}"
        if record.exc_info:
            line += "\n" + _redact(self.formatException(record.exc_info))
        if "\n" in line:
            head, tail = line.split("\n", 1)
            line = head + "\n" + "\n".join(
                f"      {part}" if part.strip() else part for part in tail.splitlines()
            )
        return line


class RequestAuditMiddleware:
    """Log request lifecycle, including when a streamed response really finishes."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self.logger = logging.getLogger("zad.observability.request")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "")
        # CORS preflight requests stay untouched (they carry no app payload).
        if method == "OPTIONS":
            await self.app(scope, receive, send)
            return
        # Keep the terminal trace focused on real API traffic, not probes.
        audit_enabled = path not in ("/", "/health", "/favicon.ico")

        request_id = self._header(scope, b"x-request-id") or uuid.uuid4().hex
        request_id = request_id[:128]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500
        bytes_sent = 0
        response_complete = False

        if audit_enabled:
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
            if audit_enabled:
                self.logger.exception(
                    "request_failed",
                    extra={"event": "request_failed", "method": method, "path": path},
                )
            raise
        finally:
            if audit_enabled:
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
