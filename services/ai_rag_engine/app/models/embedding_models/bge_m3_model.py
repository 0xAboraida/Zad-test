import os
import json
import time
import hashlib
import logging
import asyncio
import threading
from collections import OrderedDict
from typing import List, Optional, Dict
from .base import EmbeddingModel, EmbeddingResult

logger = logging.getLogger(__name__)


class BGEM3EmbeddingModel(EmbeddingModel):
    _L1_MAX_SIZE = 512
    _REDIS_TTL_SECONDS = 86400

    def __init__(self, model_name="BAAI/bge-m3"):
        self._l1_cache: "OrderedDict[str, EmbeddingResult]" = OrderedDict()
        self._l1_lock = threading.Lock()
        max_conc = max(1, int(os.getenv("BGE_MAX_CONCURRENT", "2")))
        self._encode_semaphore = threading.Semaphore(max_conc)
        self._redis = None
        self._redis_loop = None
        self._redis_retry_after = 0.0

        try:
            import torch
            num_threads = int(os.getenv("TORCH_NUM_THREADS", "2"))
            torch.set_num_threads(num_threads)
            logger.info(f"Configured PyTorch CPU threads to {num_threads} for optimal throughput.")

            from FlagEmbedding import BGEM3FlagModel
            logger.info("Loading local BGE-M3 model...")
            self.model = BGEM3FlagModel(model_name, use_fp16=False)
            logger.info("Local BGE-M3 model loaded successfully.")
        except ImportError:
            logger.error("FlagEmbedding is not installed. Please install using 'pip install FlagEmbedding'")
            raise

    @staticmethod
    def _normalize_query(query: str) -> str:
        return " ".join((query or "").strip().split())

    @staticmethod
    def _redis_cache_key(norm_query: str) -> str:
        digest = hashlib.sha256(norm_query.encode("utf-8")).hexdigest()
        return f"emb:bge_m3:v1:{digest}"

    @staticmethod
    def _clone_result(res: EmbeddingResult) -> EmbeddingResult:
        return EmbeddingResult(
            dense=list(res.dense),
            sparse=dict(res.sparse) if res.sparse is not None else None,
        )

    def _get_l1(self, norm_query: str) -> Optional[EmbeddingResult]:
        if not norm_query:
            return None
        with self._l1_lock:
            cached = self._l1_cache.get(norm_query)
            if cached is not None:
                self._l1_cache.move_to_end(norm_query)
                return self._clone_result(cached)
        return None

    def _set_l1(self, norm_query: str, result: EmbeddingResult) -> None:
        if not norm_query:
            return
        with self._l1_lock:
            self._l1_cache[norm_query] = self._clone_result(result)
            self._l1_cache.move_to_end(norm_query)
            while len(self._l1_cache) > self._L1_MAX_SIZE:
                self._l1_cache.popitem(last=False)

    async def _get_redis_client(self):
        current_loop = asyncio.get_running_loop()
        if self._redis is not None and self._redis_loop is not current_loop:
            self._redis = None
            self._redis_loop = None

        if time.time() < self._redis_retry_after:
            return None
        if self._redis is not None:
            return self._redis

        try:
            import redis.asyncio as aioredis
            from services.ai_rag_engine.app.config.settings import settings

            redis_url = os.getenv("REDIS_URL", getattr(settings, "REDIS_URL", ""))
            if not redis_url:
                self._redis_retry_after = time.time() + 300
                return None

            client = aioredis.from_url(
                redis_url,
                decode_responses=True,
                socket_timeout=1.5,
                socket_connect_timeout=1.5,
            )
            await client.ping()
            self._redis = client
            self._redis_loop = current_loop
            return self._redis
        except Exception as exc:
            logger.debug(f"[BGE-M3 Cache] Redis unavailable: {str(exc)[:100]}")
            self._redis = None
            self._redis_loop = None
            self._redis_retry_after = time.time() + 60
            return None

    def _encode_query_uncached(self, query: str) -> EmbeddingResult:
        import torch
        with self._encode_semaphore:
            with torch.inference_mode():
                output = self.model.encode(
                    [query],
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False,
                )
        raw_sparse = output["lexical_weights"][0]
        clean_sparse: Dict[str, float] = {
            str(k): float(v) for k, v in raw_sparse.items()
        }
        return EmbeddingResult(
            dense=[float(x) for x in output["dense_vecs"][0].tolist()],
            sparse=clean_sparse,
        )

    def embed_documents(
        self,
        texts: List[str]
    ) -> List[EmbeddingResult]:
        import torch
        with self._encode_semaphore:
            with torch.inference_mode():
                output = self.model.encode(
                    texts,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False,
                    batch_size=len(texts)
                )
        results = []
        for dense, sparse in zip(
            output['dense_vecs'].tolist(),
            output['lexical_weights']
        ):
            results.append(
                EmbeddingResult(
                    dense=[float(x) for x in dense],
                    sparse={str(k): float(v) for k, v in sparse.items()}
                )
            )
        return results

    def embed_query(self, query: str) -> EmbeddingResult:
        norm_q = self._normalize_query(query)
        cached = self._get_l1(norm_q)
        if cached is not None:
            return cached

        res = self._encode_query_uncached(query)
        self._set_l1(norm_q, res)
        return res

    async def aembed_documents(self, texts: List[str]) -> List[EmbeddingResult]:
        start_t = time.time()
        results = await asyncio.to_thread(self.embed_documents, texts)
        logger.debug(f"[Timer] Local BGE-M3 (aembed_documents) took: {time.time() - start_t:.2f} seconds")
        return results

    async def aembed_query(self, query: str) -> EmbeddingResult:
        start_t = time.time()
        norm_q = self._normalize_query(query)

        # 1. Instant L1 in-memory LRU check
        l1_hit = self._get_l1(norm_q)
        if l1_hit is not None:
            logger.info(f"[BGE-M3 Cache] L1 Memory HIT ({time.time() - start_t:.4f}s)")
            return l1_hit

        # 2. L2 Redis check
        rclient = await self._get_redis_client()
        cache_key = self._redis_cache_key(norm_q) if norm_q else ""
        if rclient is not None and cache_key:
            try:
                raw_json = await rclient.get(cache_key)
                if raw_json:
                    parsed = json.loads(raw_json)
                    res = EmbeddingResult(
                        dense=parsed["d"],
                        sparse=parsed.get("s"),
                    )
                    self._set_l1(norm_q, res)
                    logger.info(f"[BGE-M3 Cache] Redis L2 HIT ({time.time() - start_t:.3f}s)")
                    return self._clone_result(res)
            except Exception as exc:
                logger.debug(f"[BGE-M3 Cache] Redis get error: {str(exc)[:100]}")
                self._redis = None
                self._redis_loop = None
                self._redis_retry_after = time.time() + 60

        # 3. Cache miss: encode on CPU (throttled via semaphore) & populate L1 + L2
        result = await asyncio.to_thread(self._encode_query_uncached, query)
        self._set_l1(norm_q, result)

        if rclient is not None and cache_key:
            try:
                payload = json.dumps({"d": result.dense, "s": result.sparse})
                await rclient.setex(cache_key, self._REDIS_TTL_SECONDS, payload)
            except Exception as exc:
                logger.debug(f"[BGE-M3 Cache] Redis set error: {str(exc)[:100]}")

        logger.debug(f"[Timer] Local BGE-M3 (aembed_query) took: {time.time() - start_t:.2f} seconds")
        return self._clone_result(result)
