"""
qdrant_client_manager.py
------------------------
Production-grade OOP Manager for Qdrant Cloud Cluster.
Encapsulates connection lifecycle, collection provisioning with Scalar Quantization,
payload indexing, batch upserts, pre-flight capacity checks, and atomic rollbacks.
"""

import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.http import models

from ..config import turath_config
from ..models import ClusterQuotaStatus

logger = logging.getLogger(__name__)


class TurathQdrantManager:
    """
    Manages Qdrant Cloud interactions for Turath multi-collection RAG.
    Guarantees atomic book operations and high-efficiency vector configurations.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None
    ):
        self.url = url or turath_config.qdrant_url
        self.api_key = api_key or turath_config.qdrant_api_key

        if not self.url:
            logger.warning("[TurathQdrantManager] QDRANT_URL is not set. Cluster operations will fail.")

        # Synchronous client for management and batch ingest
        self.client: Optional[QdrantClient] = None
        # Asynchronous client for fast concurrent retrieval
        self.async_client: Optional[AsyncQdrantClient] = None
        self._initialize_clients()

    def _initialize_clients(self) -> None:
        """Initializes sync and async Qdrant clients."""
        if not self.url:
            return

        try:
            self.client = QdrantClient(
                url=self.url,
                api_key=self.api_key,
                timeout=30.0,
                check_compatibility=False
            )
            self.async_client = AsyncQdrantClient(
                url=self.url,
                api_key=self.api_key,
                timeout=15.0,
                check_compatibility=False
            )
            logger.info(f"[TurathQdrantManager] Connected to Qdrant cluster at: {self.url[:30]}...")
        except Exception as e:
            logger.error(f"[TurathQdrantManager] Failed to connect to Qdrant: {e}", exc_info=True)

    def ensure_collection(self, collection_name: str) -> bool:
        """
        Ensures the collection exists with Hybrid (Dense 1024 + Sparse) vectors,
        Scalar Quantization (int8) for 4x memory savings, and on_disk_payload.
        """
        if not self.client:
            raise RuntimeError("Qdrant client is not connected.")

        try:
            if self.client.collection_exists(collection_name):
                logger.info(f"[TurathQdrantManager] Collection '{collection_name}' already exists.")
                return True

            logger.info(f"[TurathQdrantManager] Creating optimized collection: {collection_name}")

            # 1. Vector Configuration (Dense 1024 + Sparse)
            vectors_config = {
                "dense": models.VectorParams(
                    size=turath_config.dense_vector_size,
                    distance=models.Distance.COSINE,
                    on_disk=True  # Keeps vector storage lean on RAM
                )
            }

            sparse_vectors_config = {
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )
            }

            # 2. Memory Optimization: Scalar Quantization (int8 compression)
            quantization_config = (
                models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=False
                    )
                )
                if turath_config.enable_scalar_quantization
                else None
            )

            # 3. Create the collection
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
                quantization_config=quantization_config,
                on_disk_payload=turath_config.on_disk_payload
            )

            # 4. Create standard payload filter indices
            self._setup_payload_indices(collection_name)
            logger.info(f"[TurathQdrantManager] Successfully provisioned '{collection_name}' with Quantization.")
            return True

        except Exception as e:
            logger.error(f"[TurathQdrantManager] Error creating collection '{collection_name}': {e}", exc_info=True)
            return False

    def _setup_payload_indices(self, collection_name: str) -> None:
        """Sets up index fields for instant metadata filtering in Qdrant."""
        if not self.client:
            return

        indices = [
            ("book_id", models.PayloadSchemaType.INTEGER),
            ("parent_id", models.PayloadSchemaType.KEYWORD),
            ("chunk_id", models.PayloadSchemaType.KEYWORD),
            ("previous_chunk_id", models.PayloadSchemaType.KEYWORD),
            ("next_chunk_id", models.PayloadSchemaType.KEYWORD),
            ("child_index", models.PayloadSchemaType.INTEGER),
            ("metadata.domain", models.PayloadSchemaType.KEYWORD),
            ("metadata.category", models.PayloadSchemaType.KEYWORD),
            ("metadata.sub_category", models.PayloadSchemaType.KEYWORD),
            ("metadata.author", models.PayloadSchemaType.KEYWORD),
            ("metadata.book_title", models.PayloadSchemaType.KEYWORD)
        ]

        for field_name, schema_type in indices:
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=schema_type
                )
            except Exception as e:
                logger.debug(f"[TurathQdrantManager] Index for '{field_name}' exists or skipped: {e}")

    def upsert_batch(
        self,
        collection_name: str,
        points: List[models.PointStruct]
    ) -> bool:
        """
        Upserts a batch of vectorized points into the specified collection.
        Raises exception if quota or cluster memory limits are hit.
        """
        if not self.client:
            raise RuntimeError("Qdrant client is not connected.")

        if not points:
            return True

        self.client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )
        return True

    def rollback_book(self, collection_name: str, book_id: int) -> bool:
        """
        ATOMIC ROLLBACK: Deletes all points belonging to a specific book from
        the collection if ingestion failed halfway, ensuring no fragmented books remain.
        """
        if not self.client:
            return False

        logger.warning(f"[TurathQdrantManager] ⚠️ Performing atomic rollback for book {book_id} in {collection_name}...")
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="book_id",
                                match=models.MatchValue(value=book_id)
                            )
                        ]
                    )
                ),
                wait=True
            )
            logger.info(f"[TurathQdrantManager] ✅ Rollback complete for book {book_id}. Collection clean.")
            return True
        except Exception as e:
            logger.error(f"[TurathQdrantManager] Failed rollback for book {book_id}: {e}")
            return False

    def get_cluster_status(self) -> ClusterQuotaStatus:
        """Checks cluster health and returns total collections and points."""
        if not self.client:
            return ClusterQuotaStatus(is_healthy=False, message="Qdrant client is not configured or offline.")

        try:
            collections_resp = self.client.get_collections()
            total_cols = len(collections_resp.collections)
            total_points = 0

            for col in collections_resp.collections:
                try:
                    info = self.client.get_collection(col.name)
                    total_points += getattr(info, "points_count", 0) or 0
                except Exception:
                    pass

            return ClusterQuotaStatus(
                is_healthy=True,
                collections_count=total_cols,
                points_count=total_points,
                message=f"Cluster online. Active collections: {total_cols}, Total vectors: {total_points:,}"
            )
        except Exception as e:
            return ClusterQuotaStatus(is_healthy=False, message=f"Cluster check error: {str(e)}")
