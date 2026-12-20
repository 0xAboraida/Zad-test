"""
config.py
---------
Configuration management for Turath Stateless Multi-Collection RAG.
Reads environment variables with production defaults and fallback safety.
"""

import os
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class TurathRAGConfig:
    """Encapsulates all runtime configuration parameters for Turath RAG."""
    # Qdrant Cloud settings
    qdrant_url: str = os.getenv("TURATH_QDRANT_URL", os.getenv("QDRANT_URL2", os.getenv("QDRANT_URL", "")))
    qdrant_api_key: str = os.getenv("TURATH_QDRANT_API_KEY", os.getenv("QDRANT_API_KEY2", os.getenv("QDRANT_API_KEY", "")))
    
    # Embedding specs (BAAI/bge-m3)
    dense_vector_size: int = 1024
    embedding_model_name: str = "BAAI/bge-m3"
    
    # Turath Public CDN & API
    cdn_base_url: str = "https://files.turath.io"
    api_base_url: str = "https://api.turath.io"
    api_version: str = "ver=3"
    
    # Ingestion & Batching
    batch_size: int = 64
    max_concurrent_page_fetches: int = 10
    
    # In-memory RAM LRU cache for live pages
    ram_cache_max_pages: int = 2500  # ~25 MB RAM footprint
    
    # Retrieval defaults
    default_child_top_k: int = 15
    default_parent_top_k: int = 5
    rrf_k: int = 60
    use_sparse: bool = os.getenv("TURATH_USE_SPARSE", "true").strip().lower() in ("1", "true", "yes", "on")
    
    # Quantization & Memory Efficiency
    enable_scalar_quantization: bool = True
    on_disk_payload: bool = True


# Global singleton instance
turath_config = TurathRAGConfig()
