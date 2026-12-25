"""
orchestrator.py
---------------
The Central Brain of the Zad-AI RAG Pipeline.

Flow:
    1. Preprocessing & Memory: 
       - Fetch conversation history.
       - Use LLM to analyze user query, extract metadata (domain/madhhab/source_book/author), detect ambiguity, and evaluate safety.
    
    2. Guardrail Checks: 
       - Reject unsafe questions.
       - Ask for clarification on ambiguous questions.

    3. Concurrent Retrieval: 
       - Route the extracted search queries to the multi-layered retrieval pipeline (Hybrid Search -> Parent-Child -> Reranking).

    4. Generation & Memory Update: 
       - Pass retrieved context to the LLM to generate the final answer.
       - Save the interaction to memory.

Why an Orchestrator?
    It separates the workflow logic from the individual services. 
    By centrally managing the pipeline, we ensure robust error handling, 
    precise timer logging, and a clean, step-by-step execution model.
"""

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.config.key_manager import UserApiKeyError, redact_api_keys
from services.ai_rag_engine.app.observability import flow
import time
import logging
from typing import AsyncGenerator, Optional
import os
import warnings

# Suppress HuggingFace Tokenizer warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

CYAN = "\033[96m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
RED = "\033[91m"
MAGENTA = "\033[95m"
RESET = "\033[0m"

ORCH_TAG = f"{CYAN}[Orchestrator]{RESET}"
TIMER_TAG = f"{YELLOW}[Timer]{RESET}"
PREP_TAG = f"{MAGENTA}[Preprocessor]{RESET}"
MEM_TAG = f"{GREEN}[Memory]{RESET}"
RET_TAG = f"{CYAN}[RetrievalService]{RESET}"
HYB_TAG = f"{MAGENTA}[HybridSearch]{RESET}"
EMB_TAG = f"{CYAN}[Embedding]{RESET}"

from typing import AsyncGenerator, Optional, List, Dict, Any, Tuple, Union
import asyncio
import datetime

from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.query_preprocessor import (
    QueryPreprocessor,
)
from services.ai_rag_engine.app.pipeline.preprocessing.domain_classifier import (
    DomainClassifier,
    ZadClassifier,
)
from services.ai_rag_engine.app.pipeline.retrieval.retrieval_service import (
    retrieval_service,
)
from services.ai_rag_engine.app.pipeline.generation.llm_service import llm_service
from services.ai_rag_engine.app.pipeline.memory_service import memory_service
from services.ai_rag_engine.app.config.engine_runtime import (
    engine_manager,
    VALID_RETRIEVAL_MODES,
)

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(self):
        self.classifier = ZadClassifier()
        self.preprocessor = QueryPreprocessor()
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service

    @staticmethod
    def _flow_log_sources(parents: List[Any]) -> None:
        """Prints a compact, readable summary of every retrieved source window."""
        for index, parent in enumerate(parents or [], start=1):
            meta = getattr(parent, "metadata", None) or {}
            book = str(meta.get("book_title") or meta.get("source") or "?")[:48]
            chapter = str(meta.get("chapter_title") or "").strip()
            hierarchy = meta.get("hierarchy")
            if isinstance(hierarchy, list):
                hierarchy_txt = " > ".join(str(item) for item in hierarchy if item)
            elif isinstance(hierarchy, dict):
                hierarchy_txt = " > ".join(str(item) for item in hierarchy.values() if item)
            else:
                hierarchy_txt = str(hierarchy or "")
            label = (chapter or hierarchy_txt or "-")[:56]

            pages = meta.get("citation_pages")
            if isinstance(pages, list) and pages:
                pages_txt = ", ".join(str(p) for p in pages)
            else:
                start_page = meta.get("start_page") or meta.get("page_id")
                end_page = meta.get("end_page") or start_page
                if start_page and end_page and str(start_page) != str(end_page):
                    pages_txt = f"{start_page}-{end_page}"
                else:
                    pages_txt = str(start_page or "-")

            direction = meta.get("expansion_direction") or "-"
            steps = meta.get("expansion_steps")
            expand_txt = f"{direction}:{steps}" if steps not in (None, 0) else str(direction)
            reason = " ".join(str(meta.get("expansion_reason") or "").split())[:140]
            source_type = meta.get("source_type") or "book"
            flow.line(
                f"source #{index:<2} : [{source_type}] {book} | {label} | pages={pages_txt} | expand={expand_txt}"
                + (f" | سبب التوسيع: {reason}" if reason else "")
            )

    @staticmethod
    def _flow_log_citations(response_data: Dict[str, Any]) -> None:
        """Shows how model markers resolved into verified, chapter-groupable citations."""
        citations = response_data.get("citations") or {}
        paragraphs = response_data.get("paragraphs") or []
        citation_items = list(citations.values()) if isinstance(citations, dict) else list(citations or [])
        flow.line(
            f"citation schema : {response_data.get('citation_schema_version', '-')} | "
            f"paragraphs={len(paragraphs)} | verified citation refs={len(citation_items)}"
        )
        for paragraph in paragraphs:
            ids = paragraph.get("citation_ids") or []
            if ids:
                shown = ", ".join(str(cid) for cid in ids[:8])
                suffix = f" (+{len(ids) - 8} more)" if len(ids) > 8 else ""
                flow.line(f"paragraph #{paragraph.get('index', '?')} : citations=[{shown}]{suffix}")

        chapter_groups: Dict[str, set] = {}
        for citation in citation_items:
            if not isinstance(citation, dict):
                continue
            key = " | ".join(
                str(part)
                for part in (
                    citation.get("book_title") or "?",
                    citation.get("chapter_title")
                    or citation.get("hierarchy")
                    or citation.get("section_title")
                    or "-",
                )
                if part
            )
            page = citation.get("page_id") or citation.get("start_page")
            chapter_groups.setdefault(key, set())
            if page is not None:
                chapter_groups[key].add(str(page))
        for key, pages in chapter_groups.items():
            pages_txt = ", ".join(sorted(pages, key=lambda x: (len(x), x))) or "-"
            flow.line(f"chapter group   : {key} | pages=[{pages_txt}]")

    async def _retrieve_via_turath_child_windows(
        self,
        queries: List[str],
        domain: str,
        madhhab: Optional[str] = None,
        author: Optional[Any] = None,
        source_book: Optional[Any] = None,
        multi_filters: Optional[List[Dict[str, Any]]] = None,
        custom_filters: Optional[Dict[str, Any]] = None,
        target_collection: Optional[str] = None,
    ) -> List[Any]:
        """Retrieves focused child+neighbour windows from Turath (Phase 2 path)."""
        try:
            from services.ai_rag_engine.app.turath_rag.api.routes import fanout_retriever, cluster_reg
            from services.ai_rag_engine.app.models.embedding_models.factory import get_embedding_model
            from services.ai_rag_engine.app.turath_rag.config import turath_config
            from services.ai_rag_engine.app.turath_rag.retrieval.child_window_retriever import (
                TurathChildWindowRetriever,
            )

            fanout_retriever.cluster_managers = cluster_reg.get_all_managers()
            retriever = TurathChildWindowRetriever(
                cluster_managers=fanout_retriever.cluster_managers,
                parent_fetcher=fanout_retriever.parent_fetcher,
            )
            embedder = get_embedding_model()

            all_windows: List[Any] = []
            seen_chunk_ids: set = set()

            for i, q in enumerate(queries):
                q_filters = (multi_filters[i] if multi_filters and i < len(multi_filters) else {}) or {}
                if custom_filters:
                    q_filters.update(custom_filters)

                cur_author = q_filters.get("metadata.author") or q_filters.get("author") or author
                cur_book = (
                    q_filters.get("metadata.book_title")
                    or q_filters.get("book_title")
                    or q_filters.get("source_book")
                    or source_book
                )
                cur_madhhab = q_filters.get("metadata.madhhab") or q_filters.get("madhhab") or madhhab
                cur_book_id = q_filters.get("book_id")
                if cur_book_id is not None and not isinstance(cur_book_id, int):
                    try:
                        cur_book_id = int(cur_book_id)
                    except (TypeError, ValueError):
                        pass

                try:
                    if hasattr(embedder, "aembed_query"):
                        emb_res = await embedder.aembed_query(q)
                    else:
                        emb_res = await asyncio.to_thread(embedder.embed_query, q)
                    dense_vec = emb_res.dense
                    sparse_vec = getattr(emb_res, "sparse", None)
                except Exception as ee:
                    logger.warning(f"[Orchestrator-Turath] Embedding error: {ee}. Using zero-vector.")
                    dense_vec = [0.0] * turath_config.dense_vector_size
                    sparse_vec = None

                windows = await retriever.retrieve(
                    query=q,
                    dense_query=dense_vec,
                    sparse_query=sparse_vec,
                    domain=domain,
                    madhhab=cur_madhhab,
                    author=cur_author,
                    book_title=cur_book,
                    book_id=cur_book_id,
                    target_collection=target_collection,
                )
                flow.line(
                    f"query #{i + 1}       : {' '.join(str(q).split())[:76]} -> {len(windows)} window(s)"
                )
                for window in windows:
                    key = getattr(window, "chunk_id", "") or getattr(window, "parent_id", "")
                    if key and key in seen_chunk_ids:
                        continue
                    if key:
                        seen_chunk_ids.add(key)
                    all_windows.append(window)

            return all_windows
        except Exception as e:
            logger.error(f"[Orchestrator] Turath child-window retrieval error: {e}", exc_info=True)
            raise

    async def _retrieve_via_turath(
        self,
        queries: List[str],
        domain: str,
        madhhab: Optional[str] = None,
        author: Optional[Any] = None,
        source_book: Optional[Any] = None,
        multi_filters: Optional[List[Dict[str, Any]]] = None,
        custom_filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        retrieval_mode: str = "parent",
        target_collection: Optional[str] = None,
    ) -> List[Any]:
        """
        Retrieves live parent chapters from Turath Stateless Multi-Cluster RAG (0% Mongo footprint).
        Converts RetrievedParentLive into RetrievedParent so downstream LLM generation works seamlessly.
        When ``retrieval_mode='child_windows'`` it delegates to the focused window path.
        """
        if (retrieval_mode or "parent").strip().lower() == "child_windows":
            return await self._retrieve_via_turath_child_windows(
                queries=queries,
                domain=domain,
                madhhab=madhhab,
                author=author,
                source_book=source_book,
                multi_filters=multi_filters,
                custom_filters=custom_filters,
                target_collection=target_collection,
            )

        try:
            from services.ai_rag_engine.app.turath_rag.api.routes import fanout_retriever, cluster_reg
            from services.ai_rag_engine.app.models.embedding_models.factory import get_embedding_model
            from services.ai_rag_engine.app.turath_rag.config import turath_config
            from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent

            fanout_retriever.cluster_managers = cluster_reg.get_all_managers()
            embedder = get_embedding_model()

            all_parents: List[RetrievedParent] = []
            seen_parent_ids = set()

            for i, q in enumerate(queries):
                # Extract filters specific to this query if provided
                q_filters = (multi_filters[i] if multi_filters and i < len(multi_filters) else {}) or {}
                if custom_filters:
                    q_filters.update(custom_filters)

                cur_author = q_filters.get("metadata.author") or q_filters.get("author") or author
                cur_book = q_filters.get("metadata.book_title") or q_filters.get("book_title") or q_filters.get("source_book") or source_book
                cur_madhhab = q_filters.get("metadata.madhhab") or q_filters.get("madhhab") or madhhab
                cur_book_id = q_filters.get("book_id")

                try:
                    if hasattr(embedder, "aembed_query"):
                        emb_res = await embedder.aembed_query(q)
                    else:
                        emb_res = await asyncio.to_thread(embedder.embed_query, q)
                    dense_vec = emb_res.dense
                    sparse_vec = getattr(emb_res, "sparse", None)
                except Exception as ee:
                    logger.warning(f"[Orchestrator-Turath] Embedding error: {ee}. Using zero-vector.")
                    dense_vec = [0.0] * turath_config.dense_vector_size
                    sparse_vec = None

                live_parents, children, logs = await fanout_retriever.retrieve(
                    query=q,
                    dense_query=dense_vec,
                    sparse_query=sparse_vec,
                    domain=domain,
                    madhhab=cur_madhhab,
                    author=cur_author,
                    book_title=cur_book,
                    book_id=cur_book_id,
                    parent_top_k=top_k,
                    target_collection=target_collection,
                )

                for lp in live_parents:
                    p_id = str(lp.parent_id)
                    if p_id in seen_parent_ids:
                        continue
                    seen_parent_ids.add(p_id)

                    source_type = getattr(lp, "source_type", "book") or "book"
                    is_external = source_type in ("article", "fatwa") or bool(getattr(lp, "source", ""))
                    external_source_url = (
                        getattr(lp, "source_url", "")
                        or getattr(lp, "url", "")
                        or ""
                    )
                    live_metadata: Dict[str, Any] = {
                        "book_title": lp.book_title,
                        "author": lp.author,
                        "chapter_title": lp.chapter_title,
                        "hierarchy": lp.hierarchy,
                        "source_url": external_source_url if is_external else lp.source_url,
                        "domain": lp.domain or domain,
                        "madhhab": lp.madhhab or madhhab,
                        "source_type": source_type,
                        "engine": "turath_article" if source_type == "article" else "turath_stateless",
                    }
                    if source_type == "article":
                        # Salafi Da'wah articles: preserve unified external metadata.
                        from services.ai_rag_engine.app.turath_rag.storage.collection_registry import (
                            TurathCollectionRegistry,
                        )

                        live_metadata.update(
                            {
                                "source": getattr(lp, "source", "") or "",
                                "url": external_source_url,
                                "date": getattr(lp, "date", "") or "",
                                "tags": getattr(lp, "tags", None) or [],
                                "collection": getattr(lp, "collection", "") or TurathCollectionRegistry.get_salafi_dawah_collection(),
                            }
                        )
                    if not is_external:
                        live_metadata.update(
                            {
                                "start_page": lp.start_page,
                                "end_page": lp.end_page,
                                "page_id": lp.matched_page or lp.start_page,
                                "book_id": lp.book_id,
                            }
                        )
                    if lp.snippet:
                        live_metadata["snippet"] = lp.snippet

                    all_parents.append(
                        RetrievedParent(
                            parent_id=p_id,
                            content=lp.content,
                            original_content=lp.content,
                            metadata=live_metadata,
                            best_child_score=float(lp.best_child_score),
                            triggered_by=lp.triggered_by_chunk_ids,
                        )
                    )

            return all_parents
        except Exception as e:
            logger.error(f"[Orchestrator] Turath retrieval error: {e}", exc_info=True)
            raise

    @staticmethod
    def _build_direct_intent_message(classification: Any) -> str:
        direct_msg = getattr(classification, "direct_response", None)
        if direct_msg:
            return direct_msg
        if classification.intent == "GREETING":
            return "أهلاً بك وسهلاً في منصة زاد للعلوم الشرعية. كيف يمكنني مساعدتك في مسائلك وبحوثك العلمية اليوم؟"
        if classification.intent == "APP_CAPABILITIES":
            return "أنا 'زاد'، مساعد ذكي متخصص في العلوم الشرعية الإسلامية، أعتمد على أمهات كتب التراث المعتمدة في الفقه، والعقيدة، والتفسير، والحديث، والسيرة، وتاريخ المسلمين وعلوم العربية، وأوثق إجاباتي من مصادرها الأصلية."
        if classification.intent == "OUT_OF_SCOPE":
            return "أعتذر منك، أنا مساعد متخصص حصراً في العلوم الشرعية والتراث الإسلامي، ولا أستطيع الإجابة عن الموضوعات العامة أو التقنية والدنيوية الخارجة عن هذا التخصص."
        return "سؤالك غير واضح أو تنقصه بعض التفاصيل. أرجو منك توضيح مسألتك أو ذكر مزيد من التفاصيل لأتمكن من إفادتك بدقة."

    @staticmethod
    def _apply_forced_book_filter(
        multi_filters: Optional[List[Dict[str, Any]]],
        book_id: Optional[int],
    ) -> List[Dict[str, Any]]:
        """Injects a forced Turath ``book_id`` filter into every query filter map."""
        if book_id is None:
            return multi_filters or [{}]
        try:
            forced_book_id = int(book_id)
        except (TypeError, ValueError):
            return multi_filters or [{}]
        filters = [dict(f or {}) for f in (multi_filters or [])] or [{}]
        for f in filters:
            f["book_id"] = forced_book_id
        return filters

    @staticmethod
    def _extract_book_titles(parents: List[Any]) -> List[str]:
        seen: set[str] = set()
        titles: List[str] = []
        for p in parents or []:
            meta = getattr(p, "metadata", None) or {}
            title = (meta.get("book_title") or "").strip()
            if title and title != "N/A" and title not in seen:
                seen.add(title)
                titles.append(title)
        return titles

    @staticmethod
    def _build_context_items(parents: List[Any], engine_used: str) -> List[Dict[str, Any]]:
        return [
            {
                "parent_id": getattr(p, "parent_id", ""),
                "book_title": (getattr(p, "metadata", None) or {}).get("book_title", "غير محدد"),
                "author": (getattr(p, "metadata", None) or {}).get("author", "غير محدد"),
                "chapter_title": (getattr(p, "metadata", None) or {}).get("chapter_title", ""),
                "hierarchy": (getattr(p, "metadata", None) or {}).get("hierarchy", []),
                "start_page": (getattr(p, "metadata", None) or {}).get("start_page", 1),
                "end_page": (getattr(p, "metadata", None) or {}).get("end_page", 1),
                "page_id": (getattr(p, "metadata", None) or {}).get("page_id"),
                "snippet": (getattr(p, "metadata", None) or {}).get("snippet"),
                "chunk_id": getattr(p, "chunk_id", "") or (getattr(p, "metadata", None) or {}).get("chunk_id"),
                "source_url": (getattr(p, "metadata", None) or {}).get("source_url", ""),
                "source_type": (getattr(p, "metadata", None) or {}).get("source_type", "book"),
                "source": (getattr(p, "metadata", None) or {}).get("source"),
                "date": (getattr(p, "metadata", None) or {}).get("date"),
                "tags": (getattr(p, "metadata", None) or {}).get("tags"),
                "score": round(float(getattr(p, "best_child_score", 0.0)), 4),
                "engine": (getattr(p, "metadata", None) or {}).get("engine", engine_used),
                "content": getattr(p, "content", ""),
            }
            for p in (parents or [])
        ]

    def _resolve_retrieval_mode(self, requested: Optional[str]) -> str:
        """Normalizes request/runtime retrieval mode; defaults to legacy 'parent'."""
        if requested is not None and str(requested).strip():
            candidate = str(requested).strip().lower()
            if candidate in VALID_RETRIEVAL_MODES:
                return candidate
            logger.warning(
                f"{ORCH_TAG} Invalid retrieval_mode '{requested}'. Falling back to runtime mode."
            )
        runtime_mode = str(engine_manager.get_retrieval_mode() or "child_windows").strip().lower()
        return runtime_mode if runtime_mode in VALID_RETRIEVAL_MODES else "child_windows"

    @staticmethod
    def _hosted_corpus_ready() -> bool:
        from services.ai_rag_engine.app.integrations.hosted_corpus import (
            is_hosted_corpus_available,
        )

        return is_hosted_corpus_available()

    async def _retrieve_via_hosted_corpus(
        self,
        queries: List[str],
        domain: str,
        madhhab: Optional[str] = None,
        author: Optional[Any] = None,
        source_book: Optional[Any] = None,
        multi_filters: Optional[List[Dict[str, Any]]] = None,
        custom_filters: Optional[Dict[str, Any]] = None,
        genres: Optional[Any] = None,
        top_k: Optional[int] = None,
    ) -> List[Any]:
        """Retrieves provider-neutral hosted passages (read-through, no local store)."""
        try:
            from services.ai_rag_engine.app.integrations.hosted_corpus import (
                get_hosted_corpus_retriever,
            )

            retriever = get_hosted_corpus_retriever()
            return await retriever.retrieve(
                queries=queries,
                domain=domain,
                madhhab=madhhab,
                author=author,
                source_book=source_book,
                multi_filters=multi_filters,
                custom_filters=custom_filters,
                genres=genres,
                top_k=top_k,
            )
        except Exception as e:
            logger.error(f"[Orchestrator] Hosted corpus retrieval error: {e}", exc_info=True)
            raise

    @staticmethod
    def _resolve_source_scope_collection(source_scope: Optional[str]) -> Optional[str]:
        """Maps an explicit retrieval ``source_scope`` to its Qdrant collection.

        Phase 7: ``source_scope='salafi_dawah'`` restricts retrieval to the Salafi
        Da'wah collection, only while ``ENABLE_SALAFI_DAWAH`` is enabled. Any other
        value (or the default ``None``) leaves normal routing untouched.
        """
        scope = (source_scope or "").strip().lower()
        if scope not in ("salafi_dawah", "salafi", "دعوي", "الدعوة السلفية"):
            return None
        if not getattr(settings, "ENABLE_SALAFI_DAWAH", False):
            logger.info(
                f"{ORCH_TAG} source_scope='{source_scope}' ignored because ENABLE_SALAFI_DAWAH is disabled."
            )
            return None
        from services.ai_rag_engine.app.turath_rag.storage.collection_registry import (
            TurathCollectionRegistry,
        )

        return TurathCollectionRegistry.get_salafi_dawah_collection()

    async def _retrieve_fatwa_parents(
        self,
        query: str,
        *,
        book_id: Optional[int] = None,
        source_scope: Optional[str] = None,
    ) -> List[Any]:
        """Fetches external fatwa results when ``ENABLE_FATWA_MCP`` is enabled.

        Phase 6: runs after classification alongside the main retrieval and fails
        quietly per site so the core RAG pipeline never breaks. Disabled for
        book-scoped requests and explicit external source scopes.
        """
        if book_id is not None or source_scope:
            return []
        if not getattr(settings, "ENABLE_FATWA_MCP", False):
            return []
        try:
            from services.ai_rag_engine.app.integrations.fatwa_mcp import fatwa_service

            if not fatwa_service.enabled:
                return []
            results = await fatwa_service.search(query)
            if results:
                logger.info(f"{ORCH_TAG} Fatwa MCP merged {len(results)} external source(s).")
            return results or []
        except Exception as exc:  # noqa: BLE001 - external tools fail quietly
            logger.warning(f"{ORCH_TAG} Fatwa MCP skipped quietly: {exc}")
            return []

    async def _run_retrieval_by_mode(
        self,
        search_queries: List[str],
        domain: str,
        global_madhhab: Optional[str],
        multi_filters: List[Dict[str, Any]],
        preferred_engine: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        source_scope: Optional[str] = None,
        genres: Optional[Any] = None,
    ) -> Tuple[List[Any], str, str]:
        active_mode = (preferred_engine or engine_manager.get_mode()).lower().strip()
        resolved_retrieval_mode = self._resolve_retrieval_mode(retrieval_mode)
        scoped_collection = self._resolve_source_scope_collection(source_scope)

        if scoped_collection:
            scoped_mode = (
                resolved_retrieval_mode
                if resolved_retrieval_mode in ("parent", "child_windows")
                else "child_windows"
            )
            flow.line(
                f"route          : SCOPED TURATH | collection={scoped_collection} | mode={scoped_mode}"
            )
            parents = await self._retrieve_via_turath(
                queries=search_queries,
                domain=domain,
                madhhab=global_madhhab,
                multi_filters=multi_filters,
                retrieval_mode=scoped_mode,
                target_collection=scoped_collection,
            )
            return parents, "turath", scoped_mode

        hosted_requested = (
            active_mode == "hosted_corpus"
            or (
                resolved_retrieval_mode == "hosted_passages"
                and active_mode != "mongo"
            )
        )
        if hosted_requested:
            if self._hosted_corpus_ready():
                flow.line(
                    f"route          : HOSTED CORPUS (passages) | engine={active_mode} | mode=hosted_passages"
                )
                try:
                    parents = await self._retrieve_via_hosted_corpus(
                        queries=search_queries,
                        domain=domain,
                        madhhab=global_madhhab,
                        multi_filters=multi_filters,
                        genres=genres,
                    )
                    if parents:
                        return parents, "hosted_corpus", "hosted_passages"
                    flow.note("Hosted corpus returned 0 results -> automatic fallback")
                except Exception as err:
                    flow.note(
                        f"Hosted corpus error ({type(err).__name__}: {redact_api_keys(err)}) -> automatic fallback"
                    )
            else:
                flow.note("Hosted corpus is disabled or not configured -> automatic fallback")

            runtime_mode = str(engine_manager.get_retrieval_mode() or "").strip().lower()
            fallback_mode = (
                runtime_mode if runtime_mode in ("parent", "child_windows") else "child_windows"
            )
            fallback_engine = "mongo" if active_mode == "mongo" else "auto"
            return await self._run_retrieval_by_mode(
                search_queries=search_queries,
                domain=domain,
                global_madhhab=global_madhhab,
                multi_filters=multi_filters,
                preferred_engine=fallback_engine,
                retrieval_mode=fallback_mode,
                source_scope=source_scope,
            )

        if active_mode == "turath":
            flow.line(f"route          : TURATH STATELESS (0% Mongo) | mode={resolved_retrieval_mode}")
            parents = await self._retrieve_via_turath(
                queries=search_queries,
                domain=domain,
                madhhab=global_madhhab,
                multi_filters=multi_filters,
                retrieval_mode=resolved_retrieval_mode,
            )
            return parents, "turath", resolved_retrieval_mode

        if active_mode == "mongo":
            flow.line("route          : MONGO HYBRID")
            parents = await self.retrieval_service.retrieve_multi(
                queries=search_queries,
                domain=domain,
                madhhab=global_madhhab,
                custom_filters=None,
                multi_filters=multi_filters,
            )
            return parents, "mongo", "parent"

        if active_mode == "auto" and resolved_retrieval_mode == "parent":
            # Old system: Mongo child search + parent fetch (no Turath legacy
            # collections). Explicit preferred_engine='turath' still reaches the
            # legacy Turath parent path when requested for comparison.
            flow.line("route          : LEGACY SYSTEM (Mongo + parent)")
            parents = await self.retrieval_service.retrieve_multi(
                queries=search_queries,
                domain=domain,
                madhhab=global_madhhab,
                custom_filters=None,
                multi_filters=multi_filters,
            )
            return parents, "mongo", "parent"

        flow.line(
            f"route          : AUTO-ROUTER (primary=Turath, fallback=Mongo) | mode={resolved_retrieval_mode}"
        )
        try:
            parents = await self._retrieve_via_turath(
                queries=search_queries,
                domain=domain,
                madhhab=global_madhhab,
                multi_filters=multi_filters,
                retrieval_mode=resolved_retrieval_mode,
            )
            if not parents:
                flow.note("Turath returned 0 results -> automatic fallback to Mongo")
                parents = await self.retrieval_service.retrieve_multi(
                    queries=search_queries,
                    domain=domain,
                    madhhab=global_madhhab,
                    custom_filters=None,
                    multi_filters=multi_filters,
                )
                return parents, "mongo (fallback)", "parent"
            return parents, "turath", resolved_retrieval_mode
        except Exception as err:
            flow.note(f"Turath error ({err}) -> automatic fallback to Mongo")
            parents = await self.retrieval_service.retrieve_multi(
                queries=search_queries,
                domain=domain,
                madhhab=global_madhhab,
                custom_filters=None,
                multi_filters=multi_filters,
            )
            return parents, "mongo (fallback)", "parent"

    async def _build_search_plan(
        self,
        query: str,
        domain: str,
        chat_history: Optional[str],
        classification: Any,
        session_id: Optional[Union[int, str]],
        response_mode: str,
    ) -> Tuple[Optional[dict], List[str], List[Dict[str, Any]], Optional[str]]:
        has_explicit_filters = getattr(classification, "has_filters", False)
        normalized_q = " ".join(str(query or "").split())
        asks_four_madhhabs = any(
            kw in normalized_q
            for kw in (
                "المذاهب الأربعة",
                "المذاهب الاربعة",
                "المذاهب الاربعه",
                "الأئمة الأربعة",
                "الائمة الاربعة",
                "الائمه الاربعه",
            )
        )
        if asks_four_madhhabs and domain == "فقه":
            base_sq = classification.search_query if classification.search_query else normalized_q
            madhhab_specs = [
                ("الحنفي", "عند الحنفية"),
                ("المالكي", "عند المالكية"),
                ("الشافعي", "عند الشافعية"),
                ("الحنبلي", "عند الحنابلة"),
            ]
            search_queries = [f"{base_sq} {suffix}".strip() for _, suffix in madhhab_specs]
            multi_filters = [{"madhhab": m_name} for m_name, _ in madhhab_specs]
            flow.line("plan           : MULTI-MADHHAB FAN-OUT (4 balanced madhhab queries)")
            flow.line(f"search queries : {len(search_queries)} | base={' '.join(str(base_sq).split())[:160]}")
            return None, search_queries, multi_filters, None

        is_comparative = any(
            kw in normalized_q
            for kw in ("الفرق بين", "مقارنة", "قارن بين", "أوجه الشبه", "الخلاف بين", "آراء الفقهاء")
        )
        if not has_explicit_filters and not is_comparative:
            rewritten_sq = classification.search_query if classification.search_query else query
            flow.line("plan           : FAST PATH (no explicit filters; LLM-2 preprocessing bypassed)")
            flow.line(f"search query   : {' '.join(str(rewritten_sq).split())[:220]}")
            return None, [rewritten_sq], [{}], getattr(classification, "raw_madhhab_mention", None)

        flow.line("plan           : QUERY REWRITING & METADATA EXTRACTION (LLM-2)")
        prep_start_time = time.time()
        flow.line(f"analyzing      : {' '.join(str(query).split())[:220]}")
        preprocessing_result = await self.preprocessor.process_query(
            user_input=query, chat_history=chat_history, domain=domain
        )
        prep_time = time.time() - prep_start_time
        flow.line(
            f"llm-2 result   : questions={preprocessing_result.total_questions} | took={prep_time:.2f}s"
        )

        unsafe_questions = [q for q in preprocessing_result.questions if not q.is_safe]
        if unsafe_questions:
            flow.note("guardrail rejected query: flagged as unsafe or out-of-domain")
            dynamic_rejection = getattr(unsafe_questions[0], "rejection_message", None)
            apology_msg = dynamic_rejection or (
                "أعتذر، أنا زاد، مساعد متخصص في العلوم الشرعية والعلوم المرتبطة بها، ولذلك لا أستطيع الإجابة عن الأسئلة الخارجة عن نطاق تخصصي.\n\n"
                "يمكنني مساعدتك في المجالات التالية:\n\n"
                "• الفقه\n"
                "• العقيدة\n"
                "• السيرة النبوية\n"
                "• الحديث وعلومه\n"
                "• التفسير\n"
                "• علوم القرآن\n"
                "• علوم اللغة العربية\n"
                "• التاريخ الإسلامي\n\n"
                "إذا كان لديك سؤال في أحد هذه المجالات، فسأسعى إلى تقديم إجابة دقيقة مستنداً إلي أمهات الكتب."
            )
            if session_id:
                await memory_service.add_interaction(session_id, query, apology_msg)
            return {"answer": apology_msg, "citations": {}, "domain": domain, "response_mode": response_mode}, [], [], None

        ambiguous_questions = [q for q in preprocessing_result.questions if q.is_ambiguous]
        if ambiguous_questions:
            flow.note("guardrail rejected query: flagged as ambiguous")
            clarification_msg = ambiguous_questions[0].clarification_message or "عذراً، سؤالك غير واضح. هل يمكنك تحديد ما تقصده بدقة؟"
            if session_id:
                await memory_service.add_interaction(session_id, query, clarification_msg)
            return {"answer": clarification_msg, "citations": {}, "domain": domain, "response_mode": response_mode}, [], [], None

        search_queries: List[str] = []
        multi_filters: List[Dict[str, Any]] = []
        global_madhhab: Optional[str] = None
        for q in preprocessing_result.questions:
            sq = q.search_query if q.search_query else query
            search_queries.append(sq)
            q_filters: Dict[str, Any] = {}
            if q.metadata:
                if q.metadata.madhhab and not global_madhhab:
                    global_madhhab = q.metadata.madhhab
                if q.metadata.author:
                    q_filters["metadata.author"] = q.metadata.author
                if q.metadata.source_book:
                    q_filters["metadata.book_title"] = q.metadata.source_book
            multi_filters.append(q_filters)

        if not search_queries:
            search_queries = [query]
            multi_filters = [{}]

        return None, search_queries, multi_filters, global_madhhab

    async def generate_chat_stream(
        self,
        query: str,
        domain: str,
        session_id: Optional[Union[int, str]] = None,
        response_mode: str = "student",
        preferred_engine: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        book_id: Optional[int] = None,
        source_scope: Optional[str] = None,
        genres: Optional[Any] = None,
    ) -> AsyncGenerator[dict, None]:
        """Streams real-time pipeline stages, retrieved source book titles, and LLM tokens."""
        global_start_time = time.time()
        flow.stage(1, 8, "QUESTION INTAKE & MEMORY (STREAM)")
        flow.line(f"question       : {' '.join(str(query).split())[:420]}")
        flow.line(f"session        : {session_id if session_id is not None else '-'}")
        try:
            yield {"event": "stage", "step": "classify", "label": "جاري فهم السؤال وتحديد المجال الشرعي…"}
            mem_start = time.time()
            chat_history = await memory_service.get_history(session_id)
            history_lines = len(chat_history.splitlines()) if chat_history else 0
            flow.line(
                f"history        : {f'loaded {history_lines} line(s)' if chat_history else 'none (new session)'} "
                f"| took={time.time() - mem_start:.2f}s"
            )

            flow.stage(2, 8, "INTENT & DOMAIN CLASSIFICATION")
            clf_start = time.time()
            classification = await self.classifier.classify_query(query=query, chat_history=chat_history)
            clf_time = time.time() - clf_start
            flow.line(f"intent         : {classification.intent}")
            flow.line(f"domain         : {classification.domain or '(keep requested domain)'} | requested={domain}")
            flow.line(
                f"explicit filter: {'yes' if getattr(classification, 'has_filters', False) else 'no'} "
                f"| madhhab hint={getattr(classification, 'raw_madhhab_mention', None) or '-'}"
                f" | search_query={getattr(classification, 'search_query', None) or '-'}"
            )
            flow.line(f"classifier time: {clf_time:.2f}s")

            if classification.intent in ["GREETING", "APP_CAPABILITIES", "CATALOG_INQUIRY", "OUT_OF_SCOPE", "AMBIGUOUS"]:
                flow.line(f"route          : DIRECT RESPONSE ({classification.intent}) — retrieval skipped")
                yield {"event": "stage", "step": "direct", "label": "جاري إعداد الرد المباشر…"}
                if classification.intent == "CATALOG_INQUIRY":
                    from services.ai_rag_engine.app.pipeline.preprocessing.catalog_manager import catalog_manager
                    direct_msg = await catalog_manager.answer_inquiry(query=query, chat_history=chat_history)
                else:
                    direct_msg = self._build_direct_intent_message(classification)
                if session_id:
                    await memory_service.add_interaction(session_id, query, direct_msg)
                flow.stage(8, 8, "RESPONSE READY")
                flow.line(f"answer         : direct | chars={len(direct_msg)} | citations=0")
                yield {
                    "event": "complete",
                    "data": {
                        "answer": direct_msg,
                        "citations": {},
                        "domain": classification.domain or domain,
                        "response_mode": response_mode,
                        "intent": classification.intent,
                    },
                }
                return

            if classification.domain:
                domain = classification.domain
            elif domain == "auto":
                domain = "الحديث"
            flow.line(f"active domain  : {domain}")

            if getattr(classification, "has_filters", False):
                yield {
                    "event": "stage",
                    "step": "preprocess",
                    "domain": domain,
                    "label": f"المجال: {domain} — جاري تحليل الكتب والمصادر المحددة…",
                }

            flow.stage(3, 8, "QUERY PLANNING")
            early_resp, search_queries, multi_filters, global_madhhab = await self._build_search_plan(
                query=query,
                domain=domain,
                chat_history=chat_history,
                classification=classification,
                session_id=session_id,
                response_mode=response_mode,
            )
            if early_resp is not None:
                flow.line(f"short-circuit  : handled before retrieval | chars={len(str(early_resp.get('answer') or ''))}")
                flow.stage(8, 8, "RESPONSE READY")
                yield {"event": "complete", "data": early_resp}
                return

            multi_filters = self._apply_forced_book_filter(multi_filters, book_id)
            flow.line(
                f"queries        : {len(search_queries)} | madhhab={global_madhhab or '-'} "
                f"| filters={[list(f.keys()) for f in multi_filters if f] or 'none'}"
            )

            flow.stage(4, 8, "RETRIEVAL")
            yield {
                "event": "stage",
                "step": "retrieve",
                "domain": domain,
                "label": f"المجال: {domain} — جاري البحث في أمهات كتب التراث…",
            }

            retrieval_start_time = time.time()
            parents, engine_used, retrieval_mode_used = await self._run_retrieval_by_mode(
                search_queries=search_queries,
                domain=domain,
                global_madhhab=global_madhhab,
                multi_filters=multi_filters,
                preferred_engine=preferred_engine,
                retrieval_mode=retrieval_mode,
                source_scope=source_scope,
                genres=genres,
            )

            fatwa_parents = await self._retrieve_fatwa_parents(
                query,
                book_id=book_id,
                source_scope=source_scope,
            )
            if fatwa_parents:
                parents = list(parents or []) + fatwa_parents

            flow.line(f"engine used    : {engine_used} | retrieval_mode={retrieval_mode_used}")
            if fatwa_parents:
                flow.line(f"fatwa extra    : {len(fatwa_parents)} source(s) appended")
            flow.line(
                f"result         : {len(parents) if parents else 0} source window(s) "
                f"| took={time.time() - retrieval_start_time:.2f}s"
            )

            if not parents:
                flow.note("no related texts found in the approved sources")
                apology_msg = "عذراً، لم أتمكن من العثور على معلومات دقيقة في المصادر والكتب المعتمدة لدي للإجابة على هذا السؤال."
                if session_id:
                    await memory_service.add_interaction(session_id, query, apology_msg)
                flow.stage(8, 8, "RESPONSE READY")
                flow.line(f"answer         : retrieval apology | chars={len(apology_msg)} | citations=0")
                yield {
                    "event": "complete",
                    "data": {
                        "answer": apology_msg,
                        "citations": {},
                        "domain": domain,
                        "response_mode": response_mode,
                        "context": [],
                        "retrieval_mode_used": retrieval_mode_used,
                    },
                }
                return

            flow.stage(5, 8, "CONTEXT & SOURCES")
            self._flow_log_sources(parents)

            books = self._extract_book_titles(parents)
            yield {
                "event": "sources",
                "domain": domain,
                "count": len(parents),
                "books": books[:6],
                "label": f"تم استرجاع {len(parents)} مراجع — جاري صياغة الإجابة وتوثيق الأدلة…",
            }

            flow.stage(6, 8, "LLM GENERATION (STREAMING)")
            yield {"event": "stage", "step": "generate", "label": "جاري صياغة الإجابة وتوثيق الأدلة…"}
            gen_start_time = time.time()
            explicit_queries_for_llm = "\n".join([f"- {q}" for q in search_queries])
            combined_query = (
                f"سؤال المستخدم الأصلي:\n{query}\n\n"
                f"محاور البحث التي تم استخراجها:\n{explicit_queries_for_llm}"
            )

            async for llm_ev in self.llm_service.astream_response(
                query=combined_query,
                domain=domain,
                parents=parents,
                chat_history=chat_history,
                response_mode=response_mode,
            ):
                if llm_ev.get("event") == "complete":
                    response_data = llm_ev["data"]
                    flow.line(f"generation time: {time.time() - gen_start_time:.2f}s")
                    if session_id:
                        await memory_service.add_interaction(session_id, query, response_data.get("answer", ""))

                    flow.stage(7, 8, "CITATION VERIFICATION")
                    self._flow_log_citations(response_data)

                    flow.stage(8, 8, "RESPONSE READY")
                    answer_text = str(response_data.get("answer") or "")
                    flow.line(
                        f"answer         : chars={len(answer_text)} | citations={len(response_data.get('citations') or {})} "
                        f"| total={time.time() - global_start_time:.2f}s"
                    )

                    if isinstance(response_data, dict):
                        response_data["engine_used"] = engine_used
                        response_data["retrieval_mode_used"] = retrieval_mode_used
                        if settings.RETURN_CONTEXT_CHUNKS:
                            response_data["context"] = self._build_context_items(parents, engine_used)
                    yield {"event": "complete", "data": response_data}
                else:
                    yield llm_ev

        except UserApiKeyError:
            raise
        except Exception as e:
            flow.note(f"pipeline error: {type(e).__name__}: {redact_api_keys(e)}", level=logging.ERROR)
            logger.error(f"[Orchestrator] Stream error: {redact_api_keys(e)}", exc_info=True)
            yield {
                "event": "error",
                "status_code": 500,
                "message": "حدث خطأ غير متوقع في معالجة طلبك.",
            }

    async def generate_chat_response(
        self,
        query: str,
        domain: str,
        session_id: Optional[Union[int, str]] = None,
        response_mode: str = "student",
        preferred_engine: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        book_id: Optional[int] = None,
        source_scope: Optional[str] = None,
        genres: Optional[Any] = None,
    ) -> dict:
        global_start_time = time.time()
        flow.stage(1, 8, "QUESTION INTAKE & MEMORY")
        flow.line(f"question       : {' '.join(str(query).split())[:420]}")
        flow.line(f"session        : {session_id if session_id is not None else '-'}")
        try:
            # Stage 1: Memory
            mem_start = time.time()
            # pyrefly: ignore [bad-argument-type]
            chat_history = await memory_service.get_history(session_id)
            history_lines = len(chat_history.splitlines()) if chat_history else 0
            flow.line(
                f"history        : {f'loaded {history_lines} line(s)' if chat_history else 'none (new session)'} "
                f"| took={time.time() - mem_start:.2f}s"
            )

            # Stage 2: Rapid Intent & Domain Classification (ZadClassifier)
            flow.stage(2, 8, "INTENT & DOMAIN CLASSIFICATION")
            clf_start = time.time()
            classification = await self.classifier.classify_query(query=query, chat_history=chat_history)
            clf_time = time.time() - clf_start
            flow.line(f"intent         : {classification.intent}")
            flow.line(f"domain         : {classification.domain or '(keep requested domain)'} | requested={domain}")
            flow.line(
                f"explicit filter: {'yes' if getattr(classification, 'has_filters', False) else 'no'} "
                f"| madhhab hint={getattr(classification, 'raw_madhhab_mention', None) or '-'}"
                f" | search_query={getattr(classification, 'search_query', None) or '-'}"
            )
            flow.line(f"classifier time: {clf_time:.2f}s")

            # Instant Short-Circuit Routing for Non-Scientific queries:
            if classification.intent in ["GREETING", "APP_CAPABILITIES", "CATALOG_INQUIRY", "OUT_OF_SCOPE", "AMBIGUOUS"]:
                flow.line(f"route          : DIRECT RESPONSE ({classification.intent}) — retrieval skipped")
                if classification.intent == "CATALOG_INQUIRY":
                    from services.ai_rag_engine.app.pipeline.preprocessing.catalog_manager import catalog_manager
                    direct_msg = await catalog_manager.answer_inquiry(query=query, chat_history=chat_history)
                else:
                    direct_msg = self._build_direct_intent_message(classification)

                if session_id:
                    await memory_service.add_interaction(session_id, query, direct_msg)

                flow.stage(8, 8, "RESPONSE READY")
                flow.line(f"answer         : direct | chars={len(direct_msg)} | citations=0")
                return {
                    "answer": direct_msg,
                    "citations": {},
                    "domain": classification.domain or domain,
                    "response_mode": response_mode,
                    "intent": classification.intent,
                }

            # If Islamic science, update domain
            if classification.domain:
                domain = classification.domain
            elif domain == "auto":
                domain = "الحديث"
            flow.line(f"active domain  : {domain}")

            # Stage 3: Search planning
            flow.stage(3, 8, "QUERY PLANNING")
            early_resp, search_queries, multi_filters, global_madhhab = await self._build_search_plan(
                query=query,
                domain=domain,
                chat_history=chat_history,
                classification=classification,
                session_id=session_id,
                response_mode=response_mode,
            )
            if early_resp is not None:
                flow.line(f"short-circuit  : handled before retrieval | chars={len(str(early_resp.get('answer') or ''))}")
                flow.stage(8, 8, "RESPONSE READY")
                return early_resp

            multi_filters = self._apply_forced_book_filter(multi_filters, book_id)
            flow.line(
                f"queries        : {len(search_queries)} | madhhab={global_madhhab or '-'} "
                f"| filters={[list(f.keys()) for f in multi_filters if f] or 'none'}"
            )

            # Stage 4: Retrieval (Dynamic routing based on runtime engine mode)
            flow.stage(4, 8, "RETRIEVAL")
            retrieval_start_time = time.time()
            parents, engine_used, retrieval_mode_used = await self._run_retrieval_by_mode(
                search_queries=search_queries,
                domain=domain,
                global_madhhab=global_madhhab,
                multi_filters=multi_filters,
                preferred_engine=preferred_engine,
                retrieval_mode=retrieval_mode,
                source_scope=source_scope,
                genres=genres,
            )

            fatwa_parents = await self._retrieve_fatwa_parents(
                query,
                book_id=book_id,
                source_scope=source_scope,
            )
            if fatwa_parents:
                parents = list(parents or []) + fatwa_parents

            flow.line(f"engine used    : {engine_used} | retrieval_mode={retrieval_mode_used}")
            if fatwa_parents:
                flow.line(f"fatwa extra    : {len(fatwa_parents)} source(s) appended")
            flow.line(
                f"result         : {len(parents) if parents else 0} source window(s) "
                f"| took={time.time() - retrieval_start_time:.2f}s"
            )

            if not parents:
                flow.note("no related texts found in the approved sources")
                apology_msg = "عذراً، لم أتمكن من العثور على معلومات دقيقة في المصادر والكتب المعتمدة لدي للإجابة على هذا السؤال."
                if session_id:
                    await memory_service.add_interaction(session_id, query, apology_msg)
                flow.stage(8, 8, "RESPONSE READY")
                flow.line(f"answer         : retrieval apology | chars={len(apology_msg)} | citations=0")
                return {
                    "answer": apology_msg,
                    "citations": {},
                    "domain": domain,
                    "response_mode": response_mode,
                    "context": [],
                    "retrieval_mode_used": retrieval_mode_used,
                }

            # Stage 5: Context & sources
            flow.stage(5, 8, "CONTEXT & SOURCES")
            self._flow_log_sources(parents)

            # Stage 6: Generation
            flow.stage(6, 8, "LLM GENERATION")
            gen_start_time = time.time()
            explicit_queries_for_llm = "\n".join([f"- {q}" for q in search_queries])
            combined_query = (
                f"سؤال المستخدم الأصلي:\n{query}\n\n"
                f"محاور البحث التي تم استخراجها:\n{explicit_queries_for_llm}"
            )

            response_data = await self.llm_service.generate_response(
                query=combined_query, domain=domain, parents=parents, chat_history=chat_history, response_mode=response_mode
            )
            flow.line(f"generation time: {time.time() - gen_start_time:.2f}s")

            if session_id:
                await memory_service.add_interaction(session_id, query, response_data.get("answer", ""))

            # Stage 7: Citation verification
            flow.stage(7, 8, "CITATION VERIFICATION")
            self._flow_log_citations(response_data)

            # Stage 8: Response assembly
            flow.stage(8, 8, "RESPONSE READY")
            answer_text = str(response_data.get("answer") or "")
            flow.line(
                f"answer         : chars={len(answer_text)} | citations={len(response_data.get('citations') or {})} "
                f"| total={time.time() - global_start_time:.2f}s"
            )

            if isinstance(response_data, dict):
                response_data["engine_used"] = engine_used
                response_data["retrieval_mode_used"] = retrieval_mode_used
                response_data["context"] = self._build_context_items(parents, engine_used)
            return response_data

        except UserApiKeyError:
            raise
        except Exception as e:
            flow.note(f"pipeline error: {type(e).__name__}: {redact_api_keys(e)}", level=logging.ERROR)
            logger.error(f"[Orchestrator] Unexpected error during pipeline execution: {redact_api_keys(e)}", exc_info=True)
            return {
                "answer": "حدث خطأ غير متوقع في معالجة طلبك.",
                "citations": {}
            }

    async def retrieve_chunks_for_voice(
        self,
        query: str,
        domain: str,
        session_id: Optional[Union[int, str]] = None,
        preferred_engine: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        genres: Optional[Any] = None,
    ) -> dict:
        """
        Voice-optimized retrieval: runs Steps 1 & 2 only (no local LLM generation).
        Returns raw retrieved chunks + guardrail signals for the LiveKit LLM to handle.
        The LiveKit agent's LLM (GPT-4.1-mini / Gemini) will synthesize the final
        voice-optimized Arabic answer directly from the returned source chunks.
        """
        logger.info("\n" + "=" * 60)
        logger.info(
            f"[Voice-Orchestrator] New Voice Request | session_id={session_id} domain='{domain}' query='{query}'"
        )
        global_start = time.time()
        try:
            logger.info("-" * 50)
            # ── Step 0: Memory + Rapid Classification ─────────────────────
            logger.info("[Voice-Orchestrator] Step 0: Fetching memory and classifying intent")
            chat_history = await memory_service.get_history(session_id)
            
            classifier = ZadClassifier()
            classification = await classifier.classify_query(query=query, chat_history=chat_history)
            
            if classification.intent in ["GREETING", "APP_CAPABILITIES", "CATALOG_INQUIRY", "OUT_OF_SCOPE", "AMBIGUOUS"]:
                logger.info(f"[Voice-Orchestrator] Fast path triggered for intent: '{classification.intent}'")
                if classification.intent == "CATALOG_INQUIRY":
                    from services.ai_rag_engine.app.pipeline.preprocessing.catalog_manager import catalog_manager
                    direct_msg = await catalog_manager.answer_inquiry(query=query, chat_history=chat_history)
                else:
                    direct_msg = classification.direct_response or "أهلاً بك في تطبيق زاد للعلوم الشرعية."
                return {
                    "guardrail": classification.intent.lower(),
                    "message": direct_msg,
                    "chunks": [],
                }

            if classification.domain:
                domain = classification.domain

            # ── Step 1: Preprocessing & Fast Path Check ───────────────────
            has_explicit_filters = getattr(classification, "has_filters", False)
            if not has_explicit_filters:
                logger.info("[Voice-Orchestrator] FAST PATH ⚡: No explicit filters requested (has_filters=False). Bypassed LLM 2.")
                search_queries = [classification.search_query or query]
                madhhab_filter = getattr(classification, "raw_madhhab_mention", None)
                source_book_filter = None
                author_filter = None
                custom_filters = {}
            else:
                logger.info("[Voice-Orchestrator] Step 1: Query Preprocessing with Filters (Gemini)")
                prep_start = time.time()
                preprocessing_result = await self.preprocessor.process_query(
                    user_input=query, chat_history=chat_history, domain=domain
                )
                logger.info(f"[Timer] Preprocessing took {time.time() - prep_start:.2f}s")
                # ── Guardrail: Unsafe ───────────────────────────────────────────
                unsafe = [q for q in preprocessing_result.questions if not q.is_safe]
                if unsafe:
                    logger.warning("[Guardrail] Rejected voice query: flagged as unsafe.")
                    dynamic_rejection = getattr(unsafe[0], 'rejection_message', None)
                    apology = dynamic_rejection or (
                        "أعتذر، أنا زاد، مساعد متخصص في العلوم الشرعية والعلوم المرتبطة بها، "
                        "ولذلك لا أستطيع الإجابة عن الأسئلة الخارجة عن نطاق تخصصي."
                    )
                    return {"guardrail": "unsafe", "message": apology, "chunks": []}
                # ── Guardrail: Ambiguous ────────────────────────────────────────
                ambiguous = [q for q in preprocessing_result.questions if q.is_ambiguous]
                if ambiguous:
                    logger.warning("[Guardrail] Rejected voice query: ambiguous.")
                    clarification = (
                        ambiguous[0].clarification_message
                        or "عذراً، سؤالك غير واضح. هل يمكنك تحديد ما تقصده بدقة؟"
                    )
                    return {"guardrail": "ambiguous", "message": clarification, "chunks": []}
                logger.info("-" * 50)

                search_queries = [
                    q.search_query for q in preprocessing_result.questions if q.search_query
                ] or [query]
                madhhab_filter = next(
                    (
                        q.metadata.madhhab
                        for q in preprocessing_result.questions
                        if q.metadata and q.metadata.madhhab
                    ),
                    None,
                )
                source_book_filter = next(
                    (
                        q.metadata.source_book
                        for q in preprocessing_result.questions
                        if q.metadata and q.metadata.source_book
                    ),
                    None,
                )
                author_filter = next(
                    (
                        q.metadata.author
                        for q in preprocessing_result.questions
                        if q.metadata and q.metadata.author
                    ),
                    None,
                )
                custom_filters = {}
                if author_filter:
                    custom_filters["metadata.author"] = author_filter
                if source_book_filter:
                    logger.info(f"[Voice-Retrieval] Applying strict filter: book_title='{source_book_filter}'")
                    custom_filters["metadata.book_title"] = source_book_filter

            active_mode = (preferred_engine or engine_manager.get_mode()).lower().strip()
            runtime_retrieval_mode = str(engine_manager.get_retrieval_mode() or "").strip().lower()
            requested_retrieval_mode = str(retrieval_mode or "").strip().lower()
            effective_retrieval_mode = (
                requested_retrieval_mode
                if requested_retrieval_mode in VALID_RETRIEVAL_MODES
                else runtime_retrieval_mode
            )
            hosted_requested = (
                active_mode == "hosted_corpus"
                or (
                    effective_retrieval_mode == "hosted_passages"
                    and active_mode != "mongo"
                )
            )
            parents: List[Any] = []
            used_hosted = False
            if hosted_requested:
                if self._hosted_corpus_ready():
                    logger.info("[Voice-Retrieval] Using Hosted Corpus Engine")
                    try:
                        parents = await self._retrieve_via_hosted_corpus(
                            queries=search_queries,
                            domain=domain,
                            madhhab=madhhab_filter,
                            author=author_filter,
                            source_book=source_book_filter,
                            custom_filters=custom_filters if custom_filters else None,
                            genres=genres,
                        )
                        used_hosted = bool(parents)
                    except Exception as ve:
                        logger.warning(
                            "[Voice-Retrieval] Hosted corpus error (%s). Fallback to current path!",
                            type(ve).__name__,
                        )
                else:
                    logger.info(
                        "[Voice-Retrieval] Hosted corpus disabled/unconfigured. Fallback to current path!"
                    )
            if not used_hosted and active_mode == "turath":
                logger.info("[Voice-Retrieval] ⚡ Using Turath Stateless Engine")
                parents = await self._retrieve_via_turath(
                    queries=search_queries, domain=domain, madhhab=madhhab_filter, author=author_filter, source_book=source_book_filter
                )
            elif not used_hosted and active_mode == "mongo":
                logger.info("[Voice-Retrieval] 🍃 Using Mongo Hybrid Engine")
                parents = await self.retrieval_service.retrieve_multi(
                    queries=search_queries, 
                    domain=domain, 
                    madhhab=madhhab_filter,
                    custom_filters=custom_filters if custom_filters else None
                )
            elif not used_hosted:  # "auto" or hosted fallback
                logger.info("[Voice-Retrieval] 🛡️ Using Auto-Router (Turath primary, Mongo fallback)")
                try:
                    parents = await self._retrieve_via_turath(
                        queries=search_queries, domain=domain, madhhab=madhhab_filter, author=author_filter, source_book=source_book_filter
                    )
                    if not parents:
                        logger.warning("[Voice-Retrieval] Turath returned 0 chunks. Fallback to Mongo!")
                        parents = await self.retrieval_service.retrieve_multi(
                            queries=search_queries, 
                            domain=domain, 
                            madhhab=madhhab_filter,
                            custom_filters=custom_filters if custom_filters else None
                        )
                except Exception as ve:
                    logger.warning(f"[Voice-Retrieval] Turath error ({ve}). Fallback to Mongo!")
                    parents = await self.retrieval_service.retrieve_multi(
                        queries=search_queries, 
                        domain=domain, 
                        madhhab=madhhab_filter,
                        custom_filters=custom_filters if custom_filters else None
                    )
            logger.info(f"[Timer] Retrieval took {time.time() - retrieval_start:.2f}s")
            logger.info(f"[Retrieval] Found {len(parents) if parents else 0} parent chunks.")

            if parents:
                logger.info("[Retrieval] Voice Extracted Sources:")
                for p in parents:
                    meta = p.metadata
                    hierarchy = meta.get("hierarchy", "N/A")
                    book_title = meta.get("book_title", "N/A")
                    author = meta.get("author", "N/A")
                    madhhab = meta.get("madhhab", "N/A")
                    
                    if isinstance(hierarchy, list):
                        hierarchy_str = " > ".join([str(h) for h in hierarchy])
                    else:
                        hierarchy_str = str(hierarchy)
                    if len(hierarchy_str) > 60:
                        hierarchy_str = hierarchy_str[:57] + "..."
                        
                    logger.info(f"  -> madhhab='{madhhab}' author='{author}' book_title='{book_title}' hierarchy='{hierarchy_str}'")
            # ── Serialize RetrievedParent objects ───────────────────────────
            def _serialize(parent) -> dict:
                """Safely serialize a RetrievedParent regardless of its type."""
                # Pydantic v2
                if hasattr(parent, "model_dump"):
                    return parent.model_dump()
                # Pydantic v1
                if hasattr(parent, "dict"):
                    return parent.dict()
                # Dataclass
                try:
                    import dataclasses
                    if dataclasses.is_dataclass(parent):
                        return dataclasses.asdict(parent)
                except Exception:
                    pass
                # Plain object fallback
                return parent.__dict__
            serialized_chunks = [_serialize(p) for p in (parents or [])]
            logger.info(
                f"[Voice-Orchestrator] Request completed in {time.time() - global_start:.2f}s | "
                f"Returned {len(serialized_chunks)} chunks."
            )
            logger.info("=" * 60 + "\n")
            return {
                "guardrail": "ok",
                "search_queries": search_queries,
                "chunks": serialized_chunks,
            }
        except UserApiKeyError:
            raise
        except Exception as e:
            logger.error(f"[Voice-Orchestrator] Error during voice retrieval: {redact_api_keys(e)}", exc_info=True)
            return {
                "guardrail": "error",
                "message": "حدث خطأ في استرجاع المعلومات.",
                "chunks": [],
            }
            
orchestrator = PipelineOrchestrator()
