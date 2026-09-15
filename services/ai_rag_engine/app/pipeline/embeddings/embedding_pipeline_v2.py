import logging
from typing import List, Dict, Any

from .core.base import BaseStorage
from ...models.embedding_models.base import EmbeddingModel

logger = logging.getLogger(__name__)

class EmbeddingPipelineV2:
    """
    V2 Embedding Pipeline.
    Strictly responsible for embedding already cleaned and chunked data.
    Separates the concern of Data Preprocessing from Vectorization.
    """
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        storage_router: BaseStorage
    ):
        self.embedding_model = embedding_model
        self.storage_router = storage_router

    def run(self, child_chunks: List[Dict[str, Any]]) -> None:
        """
        Assumes `child_chunks` are already chunked by ParentChildChunker
        and cleaned by ArabicTextCleaner via the Orchestrator.
        """
        if not child_chunks:
            logger.warning("No child chunks provided to EmbeddingPipelineV2.")
            return

        child_texts = [chunk.get("content", "") for chunk in child_chunks if chunk.get("content")]

        # =================================================
        # ================ BATCH EMBEDDING =================
        # =================================================
        if child_texts:
            logger.info(
                f"➡️ Generating embeddings for "
                f"💠 {len(child_texts)} child chunks (V2)..."
            )

            embedding_results = self.embedding_model.embed_documents(child_texts)

            for chunk, result in zip(child_chunks, embedding_results):
                chunk["embeddings"] = {
                    "dense": result.dense,
                    "sparse": result.sparse
                }

        # =================================================
        # ===================== STORAGE ====================
        # =================================================
        self.storage_router.store(child_chunks)
