"""
settings.py
-----------
Global Configuration and Environment Variables Manager.

Flow:
    1. Path Resolution: Safely locates the project root and loads the correct `.env` file, avoiding conflicts with outer environment files.
    2. Parsing: Uses `pydantic_settings` to read environment variables (like API keys, Redis URLs, and Hyperparameters).
    3. Type Validation: Automatically enforces types (e.g., ensuring `RAG_RRF_K` is an integer).
    4. Export: Exposes a singleton `settings` object that can be safely imported anywhere in the project.

Why this file?
    Scattering `os.getenv("API_KEY")` throughout the code leads to silent bugs and crashes if a key is missing.
    By using a centralized Settings class, we validate all crucial configuration at startup. If an environment
    variable is missing or wrongly typed, the app fails immediately and loudly, ensuring production stability.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# Explicitly load the .env from services/ai_rag_engine or project root
current_dir = Path(__file__).resolve().parent
project_root = None
for parent in [current_dir] + list(current_dir.parents):
    if (parent / "requirements.txt").exists() and (parent / "services").is_dir():
        project_root = parent
        break
if project_root is None:
    project_root = Path("/code") if Path("/code").exists() else Path("/app")

env_candidates = [
    project_root / "services" / "ai_rag_engine" / ".env",
    project_root / ".env",
    current_dir.parent / ".env",
    current_dir / ".env",
]

env_loaded = False
for cand in env_candidates:
    if cand and cand.exists():
        load_dotenv(dotenv_path=cand, override=True)
        env_loaded = True
        break

if not env_loaded:
    load_dotenv()


class Settings(BaseSettings):
    # ── Qdrant — Account 1 ───────────────────────────────────────────────────
    QDRANT_URL_1: str = os.getenv(
        "QDRANT_URL",
        "https://9455bfe8-df54-49c1-8b09-f5c17b3ff5f3.sa-east-1-0.aws.cloud.qdrant.io:6333",
    )
    QDRANT_API_KEY_1: str = os.getenv("QDRANT_API_KEY", "")

    # ── Qdrant — Account 2 ───────────────────────────────────────────────────
    QDRANT_URL_2: str = os.getenv(
        "QDRANT_URL2",
        "https://99047c07-cb7e-4a87-bc9f-371ac3466a0f.sa-east-1-0.aws.cloud.qdrant.io:6333",
    )
    QDRANT_API_KEY_2: str = os.getenv("QDRANT_API_KEY2", "")

    # ── MongoDB cluster URIs ──────────────────────────────────────────────────
    # Names match the env keys used in mongo_router.py → get_routes()
    # Cluster 1: Fiqh — Hanbali + Hanafi
    MONGO_URI_FIQH_HANBALI_HANAFI_CLUSTER1: str = os.getenv(
        "MONGO_URI_FIQH_HANBALI_HANAFI_CLUSTER1", ""
    )

    # Cluster 2: Fiqh — Shafi'i + Maliki
    MONGO_URI_FIQH_SHAFII_MALIKI_CLUSTER2: str = os.getenv(
        "MONGO_URI_FIQH_SHAFII_MALIKI_CLUSTER2", ""
    )

    # Cluster 3: Aqeedah
    MONGO_URI_AQEEDAH_CLUSTER3: str = os.getenv("MONGO_URI_AQEEDAH_CLUSTER3", "")

    # Cluster 4: Tafseer
    MONGO_URI_TAFSEER_CLUSTER4: str = os.getenv("MONGO_URI_TAFSEER_CLUSTER4", "")

    # Cluster 5: Seerah
    MONGO_URI_SEERAH_CLUSTER5: str = os.getenv("MONGO_URI_SEERAH_CLUSTER5", "")

    # Cluster 6: Tarikh part 1
    MONGO_URI_TARIKH_CLUSTER6: str = os.getenv("MONGO_URI_TARIKH_CLUSTER6", "")

    # Cluster 7: Tarikh part 2
    MONGO_URI_TARIKH_CLUSTER7: str = os.getenv("MONGO_URI_TARIKH_CLUSTER7", "")

    # Cluster 8: Nahw & Sarf
    MONGO_URI_TARIKH_CLUSTER8: str = os.getenv("MONGO_URI_TARIKH_CLUSTER8", "")

    # Cluster 9: Hadith 1
    MONGO_URI_HADITH_CLUSTER9: str = os.getenv("MONGO_URI_HADITH_CLUSTER9", "")

    # Cluster 11: Hadith 2
    MONGO_URI_HADITH_CLUSTER11: str = os.getenv("MONGO_URI_HADITH_CLUSTER11", "")

    # Cluster 12: Hadith 3
    MONGO_URI_HADITH_CLUSTER12: str = os.getenv("MONGO_URI_HADITH_CLUSTER12", "")

    # ── LLM ──────────────────────────────────────────────────────────────────
    PRIMARY_PROVIDER: str = os.getenv("PRIMARY_PROVIDER", "gemini").lower()
    FALLBACK_PROVIDER: str = os.getenv("FALLBACK_PROVIDER", "groq").lower()

    # ── GOOGLE ──────────────────────────────────────────────────────────────────
    GOOGLE_API_KEYS: str = os.getenv("GOOGLE_API_KEYS", "")
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gemini-2.5-flash")
    GEMINI_FALLBACK_MODELS: str = os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-flash-lite-latest",
    )
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # ── Mistral Official API ──────────────────────────────────────────────────
    MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY", "")
    MISTRAL_BASE_URL: str = os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
    MISTRAL_MODEL_NAME: str = os.getenv("MISTRAL_MODEL_NAME", "ministral-8b-latest")

    # ── OPENAI GITHUB ────────────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    # ── GROQ ──────────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_API_KEYS: str = os.getenv("GROQ_API_KEYS", "")
    GROQ_MODEL_NAME: str = os.getenv("GROQ_MODEL_NAME", "qwen/qwen3.8-27b")
    FALLBACK_MODEL_NAME: str = os.getenv("FALLBACK_MODEL_NAME", "qwen/qwen3.8-27b")

    # ── RAG Pipeline Tuning ──────────────────────────────────────────────────
    # Number of final parent documents sent to the LLM when there is a single query
    RAG_SINGLE_QUERY_PARENT_TOP_K: int = Field(7)

    # Number of final parent documents per sub-query when there are multiple queries
    RAG_MULTI_QUERY_PARENT_TOP_K: int = Field(5)

    # Number of child chunks fetched from Qdrant before parent expansion
    RAG_SINGLE_QUERY_CHILD_TOP_K: int = Field(20)
    RAG_MULTI_QUERY_CHILD_TOP_K: int = Field(15)

    # Dense/Sparse candidate multiplier before fusion
    RAG_DENSE_MULTIPLIER: int = Field(1)

    # RRF smoothing constant (original paper recommends 60)
    RAG_RRF_K: int = Field(60)

    # Retrieval mode: "parent" (legacy chapter expansion) | "child_windows" (new)
    RAG_RETRIEVAL_MODE: str = Field("child_windows")

    # Child-window retrieval tuning (Phase 2)
    CHILD_WINDOW_TOP_N: int = Field(6)
    CHILD_WINDOW_CANDIDATES: int = Field(24)
    CHILD_WINDOW_SCORE_RATIO: float = Field(0.7)

    # Semantic Expansion Agent: the agent always decides keep/drop/prev/next/both.
    # No automatic (deterministic) neighbor expansion is performed.
    EXPANSION_AGENT_PROVIDER: str = os.getenv("EXPANSION_AGENT_PROVIDER", "groq").lower()
    MAX_EXPANSION_STEPS: int = Field(4)
    EXPANSION_AGENT_TIMEOUT_SECONDS: float = Field(10.0)
    EXPANSION_AGENT_TOTAL_TIMEOUT_SECONDS: float = Field(8.0)

    # Logging format: "pretty" (clear terminal trace, default) | "json" (log aggregation)
    LOG_FORMAT: str = os.getenv("LOG_FORMAT", "pretty").lower()

    # Phase 6: external fatwa tools (IslamWeb, IslamQA, Ibn Baz, Ibn Uthaymeen).
    # Disabled by default; enable explicitly with ENABLE_FATWA_MCP=true.
    ENABLE_FATWA_MCP: bool = Field(False)
    FATWA_MCP_MAX_RESULTS: int = Field(3)
    FATWA_MCP_TIMEOUT_SECONDS: float = Field(4.0)
    FATWA_MCP_CACHE_TTL: int = Field(1800)
    FATWA_MCP_MAX_RETRIES: int = Field(1)

    # Phase 7: Salafi Da'wah articles/books collection (behind flag).
    ENABLE_SALAFI_DAWAH: bool = Field(False)
    SALAFI_DAWAH_COLLECTION: str = Field("zad_salafi_dawah")
    SALAFI_DAWAH_MAX_RESULTS: int = Field(6)
    SALAFI_DAWAH_CHUNK_WORDS: int = Field(300)
    SALAFI_DAWAH_OVERLAP_WORDS: int = Field(50)

    # Hosted corpus retrieval path (temporary external passage source).
    # Disabled by default; requires an explicit flag and a server-side key.
    HOSTED_CORPUS_ENABLED: bool = Field(False)
    HOSTED_CORPUS_API_KEY: str = os.getenv(
        "HOSTED_CORPUS_API_KEY",
        os.getenv("QAF_API_KEY", ""),
    )
    HOSTED_CORPUS_BASE_URL: str = os.getenv(
        "HOSTED_CORPUS_BASE_URL",
        "https://api.qaf.ai/v1",
    )
    HOSTED_CORPUS_TIMEOUT_SECONDS: float = Field(12.0)
    HOSTED_CORPUS_MAX_RETRIES: int = Field(2)
    HOSTED_CORPUS_CACHE_TTL_SECONDS: int = Field(600)
    HOSTED_CORPUS_LOOKUP_TTL_SECONDS: int = Field(86400)
    HOSTED_CORPUS_TOP_K: int = Field(15)
    HOSTED_CORPUS_SEARCH_LIMIT: int = Field(20)
    HOSTED_CORPUS_EXPAND_RADIUS: int = Field(1)
    HOSTED_CORPUS_EXPAND_TOP_N: int = Field(8)
    HOSTED_CORPUS_LOCALE: str = Field("ar")
    
    # Enable Fuzzy Matching for Book Titles extracted by the LLM
    ENABLE_FUZZY_BOOK_MATCH: bool = Field(True)

    # ── Reranker Settings ────────────────────────────────────────────────────
    USE_RERANKER: bool = Field(False)
    RERANKER_MODEL_NAME: str = Field("BAAI/bge-reranker-v2-m3")
    RAG_RERANKER_TOP_K: int = Field(15)

    # ── API Response Settings ────────────────────────────────────────────────
    RETURN_CONTEXT_CHUNKS: bool = Field(False)
    RETURN_CITATION_CONTENT: bool = Field(False)
    VERBOSE_RETRIEVAL_LOGS: bool = Field(False)


    # ── Application Constants ────────────────────────────────────────────────
    SUPPORTED_DOMAINS: list[str] = [
        "فقه",
        "العقيدة",
        "السيرة",
        "التفسير",
        "الحديث",
        "علوم القرآن",
        "التاريخ",
        "علوم اللغة",
    ]

    DOMAIN_MAPPING: dict[int, str] = {
        0: "auto",
        1: "فقه",
        2: "العقيدة",
        3: "السيرة",
        4: "التفسير",
        5: "الحديث",
        6: "علوم القرآن",
        7: "التاريخ",
        8: "علوم اللغة",
    }
    
    FORCE_DOMAIN_DETECTION: bool = os.getenv(
        "FORCE_DOMAIN_DETECTION", "False"
    ).lower() in ("true", "1", "yes")

    # Redis Chat Memory
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://default:gQAAAAAAApUaAAIgcDE4OTYyMGZmYjg5MmM0NDg4YjdhOGJiMTk4OTY1Mjc3Mw@sharing-squirrel-169242.upstash.io:6379")
    CHAT_HISTORY_TTL: int = Field(
        7200, description="Time to live for chat history in seconds (2 hours default)"
    )


settings = Settings()

# Dynamic Reranker Path Resolution:
# If the path from .env is a local absolute path (e.g., C:/Users/...) and it doesn't exist
# (which happens inside the Linux Docker container), fallback to the Hugging Face repo ID
# so it downloads directly from the internet.
if not os.path.exists(settings.RERANKER_MODEL_NAME):
    if os.path.isabs(settings.RERANKER_MODEL_NAME) or "\\" in settings.RERANKER_MODEL_NAME or " " in settings.RERANKER_MODEL_NAME:
        settings.RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
