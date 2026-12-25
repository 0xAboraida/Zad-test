"""
main.py
-------
The Entry Point for the Zad-AI FastApi Application.

Flow:
    1. Initialization: Configures logging and creates the FastAPI application instance.
    2. Lifespan Events: Eagerly connects to MongoDB clusters on startup to avoid cold-start delays.
    3. Middleware: Injects CORS middleware to allow the external C# backend or Frontend to communicate with this API.
    4. Routing: Mounts all API endpoints from `api/routes.py`.

Why this file?
    This is the standard execution point for uvicorn. It centralizes all application-level 
    configurations, middleware, and lifecycle management without cluttering the business logic.
"""

import logging
import re
import os
import sys
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from services.ai_rag_engine.app.api.routes import api_router
from services.ai_rag_engine.app.observability import (
    JsonLogFormatter,
    PrettyLogFormatter,
    RequestAuditMiddleware,
)
from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.pipeline.retrieval.retrieval_service import retrieval_service
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import mongo_pool

class TerminalColorsFormatter(logging.Formatter):
    COLORS = {
        "[Orchestrator]": "\033[96m",       # Cyan
        "[Voice-Orchestrator]": "\033[96m", # Cyan
        "[Timer]": "\033[93m",              # Yellow
        "[Preprocessor]": "\033[95m",       # Magenta
        "[Memory]": "\033[92m",             # Green
        "[RetrievalService]": "\033[96m",   # Cyan
        "[HybridSearch]": "\033[95m",       # Magenta
        "[ParentChild]": "\033[94m",        # Blue
        "[DenseRetriever]": "\033[94m",     # Blue
        "[SparseRetriever]": "\033[94m",    # Blue
        "[QdrantManager]": "\033[90m",      # Dark Gray
        "[MongoManager]": "\033[90m",       # Dark Gray
        "[LLMService]": "\033[95m",         # Magenta
        "[DYNAMIC SCHEMA]": "\033[92m",     # Green
        "[Guardrail]": "\033[91m",          # Red
    }
    RESET = "\033[0m"

    def format(self, record):
        msg = super().format(record)        
        # Strip leading spaces that were next to emojis
        msg = msg.strip()

        # Colorize and Smart Indent
        for tag, color in self.COLORS.items():
            if tag in msg:
                # Add 6 spaces indent for sub-services during chat flow
                if tag not in ("[Orchestrator]", "[Voice-Orchestrator]", "[MongoManager]"):
                    # Check if it doesn't already have indentation
                    if not msg.startswith(" ") and "warmed up" not in msg and "Warming up" not in msg and "Opening new" not in msg:
                        msg = "      " + msg.replace(tag, f"{color}{tag}{self.RESET}")
                    else:
                        msg = msg.replace(tag, f"{color}{tag}{self.RESET}")
                else:
                    msg = msg.replace(tag, f"{color}{tag}{self.RESET}")
                break
                
        return msg

# Never let an Arabic question/title crash logging on non-UTF-8 consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(errors="replace")
    except Exception:
        pass

# Default to the clean, readable terminal trace; set LOG_FORMAT=json when
# shipping logs to a JSON log aggregator.
handler = logging.StreamHandler()
if getattr(settings, "LOG_FORMAT", "pretty") == "pretty":
    handler.setFormatter(PrettyLogFormatter())
else:
    handler.setFormatter(JsonLogFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

# Silence noisy external libraries so the RAG request trace stays clear.
for noisy_name in (
    "httpx",
    "httpx2",
    "httpcore",
    "google_genai",
    "urllib3",
    "qdrant_client",
    "pymongo",
    "motor",
    "huggingface_hub",
):
    logging.getLogger(noisy_name).setLevel(logging.WARNING)

from services.ai_rag_engine.app.config.engine_runtime import engine_manager
from services.ai_rag_engine.app.turath_rag.api.routes import router as turath_rag_router

logger = logging.getLogger(__name__)
@asynccontextmanager
async def lifespan(app: FastAPI):
    active_mode = engine_manager.get_mode()
    active_retrieval = engine_manager.get_retrieval_mode()
    hosted_primary = (
        active_mode == "hosted_corpus"
        or (active_retrieval == "hosted_passages" and active_mode != "mongo")
    )
    # Eagerly initialize MongoDB connections in background ONLY when mongo path is actually active
    if hosted_primary:
        logger.info(
            "[Startup] Hosted corpus mode active (no MongoDB warmup) | engine=%s | retrieval=%s",
            active_mode.upper(),
            active_retrieval,
        )
    elif active_mode in ["mongo", "auto"]:
        logger.info(
            "[Startup] Warming up MongoDB clusters in background | engine=%s",
            active_mode.upper(),
        )
        asyncio.create_task(retrieval_service.warm_up_all())
    else:
        logger.info(
            "[Startup] Turath stateless mode active (no MongoDB warmup) | engine=%s",
            active_mode.upper(),
        )

    logger.info(
        "[Startup] Zad-AI RAG backend ready | engine=%s | log_format=%s",
        active_mode.upper(),
        getattr(settings, "LOG_FORMAT", "pretty"),
    )
    yield

    logger.info("[Shutdown] Zad-AI RAG backend stopping")
    mongo_pool.close_all()
    try:
        from services.ai_rag_engine.app.integrations.hosted_corpus import (
            close_hosted_corpus_client,
        )

        await close_hosted_corpus_client()
    except Exception:
        pass

app = FastAPI(title="Zad-AI RAG API", version="1.0.0", lifespan=lifespan)
app.add_middleware(RequestAuditMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)

# Mount all versioned routes from the central router registry
app.include_router(api_router, prefix="/api")

# Mount Turath Stateless Multi-Cluster RAG Router (available at /api/v1/turath-rag/...)
app.include_router(turath_rag_router)


@app.api_route("/", methods=["GET", "HEAD"], tags=["health"])
@app.api_route("/health", methods=["GET", "HEAD"], tags=["health"])
def health_check():
    return {
        "status": "healthy",
        "service": "Zad-AI RAG Engine",
        "mode": engine_manager.get_mode(),
    }

@app.get("/test", tags=["dev"], response_class=HTMLResponse)
def test_ui():
    """Serves the test_stream.html file directly to avoid CORS/file:// protocol issues."""
    html_path = os.path.join(os.path.dirname(__file__), "scripts", "test_stream.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"<h1>Error loading UI: {e}</h1>"
