import uuid
import logging
from typing import List, Dict, Any
from qdrant_client.http import models

from ..core.base import BaseStorage
from ....infrastructure.qdrant_db.qdrant_manager import QdrantManager

logger = logging.getLogger(__name__)

class QdrantRouterV2(BaseStorage):
    """
    V2 Storage Router for the new RAG Pipeline.
    Strictly responsible for storing child chunks in Qdrant.
    Parent chunks are no longer sent to Mongo; they are safely stored in SQLite during extraction.
    """
    def __init__(
        self,
        qdrant_manager: QdrantManager,
        qdrant_collection: str
    ):
        self.qdrant_manager = qdrant_manager
        self.qdrant_collection = qdrant_collection

    def store(self, chunks: List[Dict[str, Any]]) -> None:
        child_chunks = []

        for chunk in chunks:
            if chunk.get("chunk_type") == "child":
                child_chunks.append(chunk)

        if child_chunks:
            self._store_in_qdrant(child_chunks)

    def _store_in_qdrant(self, chunks: List[Dict[str, Any]]):
        points = []

        for chunk in chunks:
            payload = {
                k: v
                for k, v in chunk.items()
                if k != "embeddings"
            }

            embeddings = chunk.get("embeddings", {})
            dense_vector = embeddings.get("dense")
            sparse_vector = embeddings.get("sparse")

            point = models.PointStruct(
                id=str(
                    uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        chunk["chunk_id"]
                    )
                ),
                payload=payload,
                vector={
                    "dense": dense_vector,
                    "sparse": (
                        models.SparseVector(
                            indices=[
                                int(k)
                                for k in sparse_vector.keys()
                            ],
                            values=list(
                                sparse_vector.values()
                            )
                        )
                        if sparse_vector else None
                    )
                }
            )
            points.append(point)

        try:
            self.qdrant_manager.upsert_points(
                collection_name=self.qdrant_collection,
                points=points
            )
            logger.info(f"Successfully stored {len(points)} child chunks in Qdrant (V2).")
        except Exception as e:
            logger.error(f"Qdrant upload failed (V2): {e}")
