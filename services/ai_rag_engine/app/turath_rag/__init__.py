"""
turath_rag package
------------------
Modular, isolated, and stateless RAG architecture for Turath Islamic Library.
Features multi-collection partitioning, atomic book ingestion, and dynamic live parent retrieval.
"""

from .config import turath_config, TurathRAGConfig
from .models import (
    IslamicScience,
    TurathBookMeta,
    TurathNodeBoundary,
    TurathChildChunk,
    RetrievedParentLive,
    ClusterQuotaStatus
)
from .storage.collection_registry import TurathCollectionRegistry
from .storage.qdrant_client_manager import TurathQdrantManager
from .ingestion.cdn_fetcher import TurathCDNFetcher
from .ingestion.toc_parser import TurathTOCParser
from .ingestion.hierarchy_injector import TurathHierarchyInjector
from .ingestion.chunk_batcher import TurathChunkBatcher
from .retrieval.stateless_parent_fetcher import TurathStatelessParentFetcher
from .retrieval.result_fusion import ResultFusion
from .retrieval.fanout_retriever import TurathFanoutRetriever

__all__ = [
    "turath_config",
    "TurathRAGConfig",
    "IslamicScience",
    "TurathBookMeta",
    "TurathNodeBoundary",
    "TurathChildChunk",
    "RetrievedParentLive",
    "ClusterQuotaStatus",
    "TurathCollectionRegistry",
    "TurathQdrantManager",
    "TurathCDNFetcher",
    "TurathTOCParser",
    "TurathHierarchyInjector",
    "TurathChunkBatcher",
    "TurathStatelessParentFetcher",
    "ResultFusion",
    "TurathFanoutRetriever"
]
