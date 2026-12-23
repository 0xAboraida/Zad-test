"""
services/ai_rag_engine/app/infrastructure/telemetry.py
------------------------------------------------------
Deep Telemetry & Observability Engine for Zad-AI RAG.
Captures every single request metric, structured log, exception,
and provides live diagnostic probes for Gemini, Groq, MongoDB, and Qdrant.
"""

import sys
import os
import time
import asyncio
import logging
from collections import deque
from datetime import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from services.ai_rag_engine.app.config.settings import settings

logger = logging.getLogger(__name__)

# ── Structured Request Telemetry Model ────────────────────────────────────────
class RequestTelemetry(BaseModel):
    id: str
    timestamp: str
    query: str
    query_length: int
    execution_mode: str
    response_mode: str
    
    # Classification Phase
    intent: Optional[str] = None
    domain: Optional[str] = None
    reasoning: Optional[str] = None
    direct_response: Optional[str] = None
    classification_latency_ms: float = 0.0
    
    # Preprocessing / Catalog Phase
    sub_queries: List[str] = Field(default_factory=list)
    madhhab: Optional[str] = None
    source_books: List[str] = Field(default_factory=list)
    authors: List[str] = Field(default_factory=list)
    kitab: Optional[str] = None
    is_safe: bool = True
    is_ambiguous: bool = False
    preprocessing_latency_ms: float = 0.0
    
    # Retrieval Phase
    qdrant_chunks_count: int = 0
    qdrant_latency_ms: float = 0.0
    retrieved_books: List[str] = Field(default_factory=list)
    
    # MongoDB Parent Fetching Phase
    mongo_clusters_queried: List[str] = Field(default_factory=list)
    parent_docs_count: int = 0
    mongo_latency_ms: float = 0.0
    
    # Generation Phase
    primary_provider: str = ""
    actual_provider_used: str = ""
    model_name: str = ""
    fallback_triggered: bool = False
    fallback_reason: Optional[str] = None
    citations_count: int = 0
    citations_summary: List[Dict[str, Any]] = Field(default_factory=list)
    generation_latency_ms: float = 0.0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    
    # Final Outcome
    total_latency_ms: float = 0.0
    status: str = "SUCCESS"  # SUCCESS, FALLBACK, ERROR
    error_message: Optional[str] = None
    pipeline_step: str = ""
    raw_response: Optional[Dict[str, Any]] = None
    timeline_steps: List[Dict[str, Any]] = Field(default_factory=list)
    latency_breakdown: Dict[str, float] = Field(default_factory=dict)


# ── In-Memory Circular Log Handler ───────────────────────────────────────────
class BufferedLogHandler(logging.Handler):
    """Captures application logs into a fast in-memory circular buffer."""
    
    def __init__(self, buffer: deque):
        super().__init__()
        self.buffer = buffer

    def emit(self, record: logging.LogRecord):
        try:
            msg = self.format(record)
            log_entry = {
                "timestamp": datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "level": record.levelname,
                "logger": record.name,
                "module": record.module,
                "line": record.lineno,
                "message": msg,
            }
            self.buffer.append(log_entry)
        except Exception:
            self.handleError(record)


# ── Global Telemetry Manager ─────────────────────────────────────────────────
class TelemetryManager:
    """Singleton telemetry and observability controller."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TelemetryManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
            
        self.log_buffer: deque = deque(maxlen=3000)
        self.requests_buffer: deque = deque(maxlen=1000)
        self.start_time = time.time()
        
        # Attach log handler
        self._setup_logging()
        self._initialized = True

    def _setup_logging(self):
        root = logging.getLogger()
        handler = BufferedLogHandler(self.log_buffer)
        formatter = logging.Formatter("%(message)s")
        handler.setFormatter(formatter)
        root.addHandler(handler)

    def record_request(self, telemetry: RequestTelemetry):
        """Thread-safe recording of deep request telemetry."""
        self.requests_buffer.append(telemetry.model_dump())

    def get_logs(self, limit: int = 150, level: Optional[str] = None, search: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetch filtered real-time logs."""
        logs = list(self.log_buffer)
        if level and level.upper() != "ALL":
            logs = [l for l in logs if l["level"] == level.upper()]
        if search:
            q = search.lower()
            logs = [l for l in logs if q in l["message"].lower() or q in l["logger"].lower()]
        return logs[-limit:]

    def clear_logs(self):
        """Clears memory log buffer."""
        self.log_buffer.clear()

    def get_telemetry_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Returns deep telemetry history of past requests."""
        return list(self.requests_buffer)[-limit:]

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Calculates aggregated performance KPIs."""
        reqs = list(self.requests_buffer)
        total = len(reqs)
        uptime_seconds = round(time.time() - self.start_time, 1)
        
        if total == 0:
            return {
                "total_requests": 0,
                "uptime_seconds": uptime_seconds,
                "avg_latency_ms": 0.0,
                "success_rate_pct": 100.0,
                "gemini_usage_count": 0,
                "groq_usage_count": 0,
                "fallback_count": 0,
                "error_count": 0,
                "domains_breakdown": {},
                "intents_breakdown": {},
            }
            
        success_count = sum(1 for r in reqs if r["status"] == "SUCCESS")
        fallback_count = sum(1 for r in reqs if r["fallback_triggered"] or r["status"] == "FALLBACK")
        error_count = sum(1 for r in reqs if r["status"] == "ERROR")
        gemini_count = sum(1 for r in reqs if "gemini" in (r.get("actual_provider_used") or "").lower())
        groq_count = sum(1 for r in reqs if "groq" in (r.get("actual_provider_used") or "").lower())
        
        avg_latency = round(sum(r.get("total_latency_ms", 0.0) for r in reqs) / total, 1)
        success_rate = round((success_count / total) * 100, 1)
        
        # Breakdown by domain and intent
        domains: Dict[str, int] = {}
        intents: Dict[str, int] = {}
        for r in reqs:
            d = r.get("domain") or "غير محدد"
            i = r.get("intent") or "غير محدد"
            domains[d] = domains.get(d, 0) + 1
            intents[i] = intents.get(i, 0) + 1

        return {
            "total_requests": total,
            "uptime_seconds": uptime_seconds,
            "avg_latency_ms": avg_latency,
            "success_rate_pct": success_rate,
            "gemini_usage_count": gemini_count,
            "groq_usage_count": groq_count,
            "fallback_count": fallback_count,
            "error_count": error_count,
            "domains_breakdown": domains,
            "intents_breakdown": intents,
        }

    # ── Live Diagnostic Probes ───────────────────────────────────────────────
    async def probe_gemini_keys(self) -> List[Dict[str, Any]]:
        """Tests each Gemini API key independently to check rate limits and health."""
        raw_keys = [k.strip() for k in settings.GOOGLE_API_KEYS.split(",") if k.strip()]
        results = []
        
        for idx, key in enumerate(raw_keys, start=1):
            masked_key = f"{key[:6]}...{key[-4:]}" if len(key) > 10 else "KEY_MASKED"
            t0 = time.time()
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=10000))
                
                # Fast lightweight test call
                resp = await client.aio.models.generate_content(
                    model=settings.LLM_MODEL_NAME,
                    contents="ping",
                    config=types.GenerateContentConfig(max_output_tokens=5, temperature=0.0)
                )
                latency = round((time.time() - t0) * 1000, 1)
                results.append({
                    "key_index": idx,
                    "masked_key": masked_key,
                    "provider": "Google Gemini",
                    "model": settings.LLM_MODEL_NAME,
                    "status": "ACTIVE",
                    "status_code": 200,
                    "latency_ms": latency,
                    "message": "Key is healthy and responding immediately."
                })
            except Exception as e:
                latency = round((time.time() - t0) * 1000, 1)
                err_str = str(e)
                status = "RATE_LIMITED_429" if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str else "ERROR"
                results.append({
                    "key_index": idx,
                    "masked_key": masked_key,
                    "provider": "Google Gemini",
                    "model": settings.LLM_MODEL_NAME,
                    "status": status,
                    "status_code": 429 if "429" in err_str else 500,
                    "latency_ms": latency,
                    "message": err_str[:120]
                })
        return results

    async def probe_groq(self) -> Dict[str, Any]:
        """Tests Groq fallback model availability and latency."""
        t0 = time.time()
        masked_key = f"{settings.GROQ_API_KEY[:6]}...{settings.GROQ_API_KEY[-4:]}" if len(settings.GROQ_API_KEY) > 10 else "KEY_MASKED"
        model_name = settings.FALLBACK_MODEL_NAME or settings.GROQ_MODEL_NAME
        
        if not settings.GROQ_API_KEY:
            return {
                "provider": "Groq (Fallback)",
                "model": model_name,
                "status": "NOT_CONFIGURED",
                "latency_ms": 0.0,
                "message": "GROQ_API_KEY is not set."
            }
            
        try:
            from groq import AsyncGroq
            client = AsyncGroq(api_key=settings.GROQ_API_KEY, timeout=10.0)
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
                temperature=0.0
            )
            latency = round((time.time() - t0) * 1000, 1)
            return {
                "provider": "Groq (Fallback)",
                "model": model_name,
                "masked_key": masked_key,
                "status": "ACTIVE",
                "latency_ms": latency,
                "message": "Groq fallback server is online and ready for zero-downtime routing."
            }
        except Exception as e:
            latency = round((time.time() - t0) * 1000, 1)
            return {
                "provider": "Groq (Fallback)",
                "model": model_name,
                "masked_key": masked_key,
                "status": "ERROR",
                "latency_ms": latency,
                "message": str(e)[:120]
            }

    async def warmup_mongo_clusters(self) -> List[Dict[str, Any]]:
        """Pings all 12 MongoDB clusters in parallel to warm-up connections and report latencies."""
        from motor.motor_asyncio import AsyncIOMotorClient
        
        clusters = [
            ("CLUSTER1", "Fiqh (Hanbali & Hanafi)", settings.MONGO_URI_FIQH_HANBALI_HANAFI_CLUSTER1),
            ("CLUSTER2", "Fiqh (Shafi'i & Maliki)", settings.MONGO_URI_FIQH_SHAFII_MALIKI_CLUSTER2),
            ("CLUSTER3", "Aqeedah (العقيدة)", settings.MONGO_URI_AQEEDAH_CLUSTER3),
            ("CLUSTER4", "Tafseer (التفسير)", settings.MONGO_URI_TAFSEER_CLUSTER4),
            ("CLUSTER5", "Seerah (السيرة)", settings.MONGO_URI_SEERAH_CLUSTER5),
            ("CLUSTER6", "Tarikh Part 1 (التاريخ 1)", settings.MONGO_URI_TARIKH_CLUSTER6),
            ("CLUSTER7", "Tarikh Part 2 (التاريخ 2)", settings.MONGO_URI_TARIKH_CLUSTER7),
            ("CLUSTER8", "Nahw & Sarf (علوم اللغة)", settings.MONGO_URI_TARIKH_CLUSTER8),
            ("CLUSTER9", "Hadith 1 (الحديث 1)", settings.MONGO_URI_HADITH_CLUSTER9),
            ("CLUSTER11", "Hadith 2 (الحديث 2)", settings.MONGO_URI_HADITH_CLUSTER11),
            ("CLUSTER12", "Hadith 3 (الحديث 3)", settings.MONGO_URI_HADITH_CLUSTER12),
        ]
        
        async def ping_cluster(cluster_id, title, uri):
            if not uri:
                return {
                    "cluster_id": cluster_id,
                    "title": title,
                    "status": "UNCONFIGURED",
                    "latency_ms": 0.0,
                    "message": "URI not set in .env"
                }
            t0 = time.time()
            client = None
            try:
                client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=5000)
                await client.admin.command('ping')
                latency = round((time.time() - t0) * 1000, 1)
                return {
                    "cluster_id": cluster_id,
                    "title": title,
                    "status": "CONNECTED",
                    "latency_ms": latency,
                    "message": "Ping acknowledged, connection pool active."
                }
            except Exception as e:
                latency = round((time.time() - t0) * 1000, 1)
                return {
                    "cluster_id": cluster_id,
                    "title": title,
                    "status": "FAILED",
                    "latency_ms": latency,
                    "message": str(e)[:100]
                }
            finally:
                if client:
                    client.close()

        tasks = [ping_cluster(cid, title, uri) for cid, title, uri in clusters]
        return await asyncio.gather(*tasks)

    async def probe_qdrant(self) -> List[Dict[str, Any]]:
        """Pings both Qdrant vector cloud instances."""
        from qdrant_client import AsyncQdrantClient
        
        instances = [
            ("QDRANT_PRIMARY", "Primary Vector Store", settings.QDRANT_URL, settings.QDRANT_API_KEY),
            ("QDRANT_SECONDARY", "Secondary Vector Store", settings.QDRANT_URL_2, settings.QDRANT_API_KEY_2),
        ]
        
        async def ping_qdrant(name, title, url, key):
            if not url:
                return {
                    "instance": name,
                    "title": title,
                    "status": "UNCONFIGURED",
                    "latency_ms": 0.0,
                    "collections_count": 0
                }
            t0 = time.time()
            try:
                client = AsyncQdrantClient(url=url, api_key=key or None, timeout=6.0, check_compatibility=False)
                cols = await client.get_collections()
                latency = round((time.time() - t0) * 1000, 1)
                await client.close()
                return {
                    "instance": name,
                    "title": title,
                    "status": "ONLINE",
                    "latency_ms": latency,
                    "collections_count": len(cols.collections),
                    "collections": [c.name for c in cols.collections]
                }
            except Exception as e:
                latency = round((time.time() - t0) * 1000, 1)
                return {
                    "instance": name,
                    "title": title,
                    "status": "ERROR",
                    "latency_ms": latency,
                    "collections_count": 0,
                    "message": str(e)[:100]
                }

        tasks = [ping_qdrant(name, title, url, key) for name, title, url, key in instances]
        return await asyncio.gather(*tasks)


telemetry_manager = TelemetryManager()
