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
from services.ai_rag_engine.app.config.engine_runtime import engine_manager

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(self):
        self.classifier = ZadClassifier()
        self.preprocessor = QueryPreprocessor()
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service

    async def _retrieve_via_turath(
        self,
        queries: List[str],
        domain: str,
        madhhab: Optional[str] = None,
        author: Optional[Any] = None,
        source_book: Optional[Any] = None,
        multi_filters: Optional[List[Dict[str, Any]]] = None,
        custom_filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5
    ) -> List[Any]:
        """
        Retrieves live parent chapters from Turath Stateless Multi-Cluster RAG (0% Mongo footprint).
        Converts RetrievedParentLive into RetrievedParent so downstream LLM generation works seamlessly.
        """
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
                except Exception as ee:
                    logger.warning(f"[Orchestrator-Turath] Embedding error: {ee}. Using zero-vector.")
                    dense_vec = [0.0] * turath_config.dense_vector_size

                live_parents, children, logs = await fanout_retriever.retrieve(
                    query=q,
                    dense_query=dense_vec,
                    domain=domain,
                    madhhab=cur_madhhab,
                    author=cur_author,
                    book_title=cur_book,
                    book_id=cur_book_id,
                    parent_top_k=top_k
                )

                for lp in live_parents:
                    p_id = str(lp.parent_id)
                    if p_id in seen_parent_ids:
                        continue
                    seen_parent_ids.add(p_id)

                    all_parents.append(
                        RetrievedParent(
                            parent_id=p_id,
                            content=lp.content,
                            original_content=lp.content,
                            metadata={
                                "book_title": lp.book_title,
                                "author": lp.author,
                                "chapter_title": lp.chapter_title,
                                "hierarchy": lp.hierarchy,
                                "start_page": lp.start_page,
                                "end_page": lp.end_page,
                                "source_url": lp.source_url,
                                "domain": lp.domain or domain,
                                "madhhab": lp.madhhab or madhhab,
                                "book_id": lp.book_id,
                                "engine": "turath_stateless"
                            },
                            best_child_score=float(lp.best_child_score),
                            triggered_by=lp.triggered_by_chunk_ids
                        )
                    )

            return all_parents
        except Exception as e:
            logger.error(f"[Orchestrator] Turath retrieval error: {e}", exc_info=True)
            raise

    async def generate_chat_response(
        self, query: str, domain: str, session_id: Optional[Union[int, str]] = None, response_mode: str = "student", preferred_engine: Optional[str] = None
    ) -> dict:
        logger.info(f"\n{'=' * 70}")
        logger.info(f"{ORCH_TAG} NEW CHAT REQUEST")
        logger.info(f"      Session ID : {session_id}")
        logger.info(f"      Domain     : {domain}")
        logger.info(f"      Mode       : {response_mode}")
        logger.info(f"      Query      : {query}")
        logger.info("-" * 70)

        global_start_time = time.time()
        try:
            # Step 1: Memory
            logger.info(f"{ORCH_TAG} [STEP 1] MEMORY RETRIEVAL")
            mem_start = time.time()

            # Fetch previous conversation from memory
            # pyrefly: ignore [bad-argument-type]
            chat_history = await memory_service.get_history(session_id)
            if chat_history:
                logger.info(f"      {MEM_TAG} Fetched history for session_id={session_id}")
            else:
                logger.info(f"      {MEM_TAG} No prior history found.")
            
            logger.info(f"      {TIMER_TAG} Memory Retrieval took {time.time() - mem_start:.2f}s")
            logger.info("-" * 70)

            # Step 1.5: Rapid Intent & Domain Classification (ZadClassifier)
            logger.info(f"{ORCH_TAG} [STEP 1.5] RAPID INTENT & DOMAIN CLASSIFICATION")
            clf_start = time.time()
            classification = await self.classifier.classify_query(query=query, chat_history=chat_history)
            clf_time = time.time() - clf_start
            logger.info(f"      {PREP_TAG} Detected Intent: '{classification.intent}' | Domain: '{classification.domain}' (took {clf_time:.2f}s)")

            # Instant Short-Circuit Routing for Non-Scientific queries:
            if classification.intent in ["GREETING", "APP_CAPABILITIES", "CATALOG_INQUIRY", "OUT_OF_SCOPE", "AMBIGUOUS"]:
                logger.info(f"      {PREP_TAG} Fast Path Triggered for Intent='{classification.intent}'. Returning direct response without RAG.")
                
                if classification.intent == "CATALOG_INQUIRY":
                    from services.ai_rag_engine.app.pipeline.preprocessing.catalog_manager import catalog_manager
                    direct_msg = await catalog_manager.answer_inquiry(query=query, chat_history=chat_history)
                else:
                    direct_msg = classification.direct_response
                    if not direct_msg:
                        if classification.intent == "GREETING":
                            direct_msg = "أهلاً بك وسهلاً في منصة زاد للعلوم الشرعية. كيف يمكنني مساعدتك في مسائلك وبحوثك العلمية اليوم؟"
                        elif classification.intent == "APP_CAPABILITIES":
                            direct_msg = "أنا 'زاد'، مساعد ذكي متخصص في العلوم الشرعية الإسلامية، أعتمد على أمهات كتب التراث المعتمدة في الفقه، والعقيدة، والتفسير، والحديث، والسيرة، وتاريخ المسلمين وعلوم العربية، وأوثق إجاباتي من مصادرها الأصلية."
                        elif classification.intent == "OUT_OF_SCOPE":
                            direct_msg = "أعتذر منك، أنا مساعد متخصص حصراً في العلوم الشرعية والتراث الإسلامي، ولا أستطيع الإجابة عن الموضوعات العامة أو التقنية والدنيوية الخارجة عن هذا التخصص."
                        else:  # AMBIGUOUS
                            direct_msg = "سؤالك غير واضح أو تنقصه بعض التفاصيل. أرجو منك توضيح مسألتك أو ذكر مزيد من التفاصيل لأتمكن من إفادتك بدقة."

                if session_id:
                    await memory_service.add_interaction(session_id, query, direct_msg)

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
                logger.info(f"      {PREP_TAG} Proceeding with Scientific Domain: {domain}")
            elif domain == "auto":
                domain = "الحديث"
                logger.info(f"      {PREP_TAG} Auto-domain defaulted to: {domain}")

            logger.info("-" * 70)

            # Check if explicit filters (book/author/madhhab) were detected by LLM 1 (ZadIntentClassifier)
            has_explicit_filters = getattr(classification, "has_filters", False)

            if not has_explicit_filters:
                # Fast Path: No book/author filters requested. Bypass LLM 2 to save ~3.5s and LLM tokens!
                logger.info(f"{ORCH_TAG} [STEP 2] FAST PATH ⚡: No explicit filters requested (has_filters=False).")
                rewritten_sq = classification.search_query if classification.search_query else query
                logger.info(f"      {PREP_TAG} Classical Search Query: '{rewritten_sq}'")
                logger.info(f"      {PREP_TAG} Bypassed LLM 2 preprocessing (~3.5s saved).")
                search_queries = [rewritten_sq]
                multi_filters = [{}]
                global_madhhab = getattr(classification, "raw_madhhab_mention", None)
                logger.info("-" * 70)
            else:
                # Step 2: Query Preprocessing (Extraction & Canonical Filtering via Gemini)
                logger.info(f"{ORCH_TAG} [STEP 2] QUERY REWRITING & METADATA EXTRACTION (Gemini)")
                prep_start_time = time.time()
                logger.info(f"      {PREP_TAG} Explicit filters detected. Analyzing user query with Catalog Schema: '{query}'")
                
                preprocessing_result = await self.preprocessor.process_query(
                    user_input=query, chat_history=chat_history, domain=domain
                )

                prep_time = time.time() - prep_start_time
                logger.info(f"      {PREP_TAG} Total distinct questions detected: {preprocessing_result.total_questions}")
                for i, q in enumerate(preprocessing_result.questions, 1):
                    logger.info(f"      {PREP_TAG} Q{i} -> '{q.search_query}'")
                    logger.info(f"      {PREP_TAG}      -> Safe: {q.is_safe} | Ambiguous: {q.is_ambiguous}")
                    
                logger.info(f"      {TIMER_TAG} Query Classification Phase took {prep_time:.2f}s")
                logger.info("-" * 70)

                # Step 3: Guardrails
                logger.info(f"{ORCH_TAG} [STEP 3] GUARDRAILS & ROUTING")
                unsafe_questions = [q for q in preprocessing_result.questions if not q.is_safe]
                if unsafe_questions:
                    logger.warning(f"      [Guardrail] Rejected query: flagged as unsafe or out-of-domain.")
                    
                    # Fetch dynamic rejection message, fallback to default if missing
                    dynamic_rejection = getattr(unsafe_questions[0], 'rejection_message', None)
                    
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
                    
                    return {"answer": apology_msg, "citations": {}, "domain": domain, "response_mode": response_mode}

                ambiguous_questions = [q for q in preprocessing_result.questions if q.is_ambiguous]
                if ambiguous_questions:
                    logger.warning(f"      [Guardrail] Rejected query: flagged as ambiguous.")
                    clarification_msg = ambiguous_questions[0].clarification_message or "عذراً، سؤالك غير واضح. هل يمكنك تحديد ما تقصده بدقة؟"
                    
                    if session_id:
                        await memory_service.add_interaction(session_id, query, clarification_msg)
                    
                    return {"answer": clarification_msg, "citations": {}, "domain": domain, "response_mode": response_mode}
                
                logger.info(f"      [Guardrail] Passed. Query is safe and clear.")
                logger.info("-" * 70)

                # Step 4: Dynamic Filtering
                logger.info(f"{ORCH_TAG} [STEP 4] DYNAMIC SEARCH FILTERING")
                
                search_queries = []
                multi_filters = []
                global_madhhab = None
                
                for q in preprocessing_result.questions:
                    sq = q.search_query if q.search_query else query
                    search_queries.append(sq)
                    
                    q_filters = {}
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

                logger.info(f"      {RET_TAG} Applying distinct filters per query:")
                for idx, mf in enumerate(multi_filters):
                    if mf:
                        logger.info(f"      {RET_TAG}      -> Q{idx+1} Filters: {mf}")
                    else:
                        logger.info(f"      {RET_TAG}      -> Q{idx+1} Filters: None (Broad Search)")

                logger.info("-" * 70)

                # Step 5: Retrieval (Dynamic routing based on runtime engine mode)
                active_mode = (preferred_engine or engine_manager.get_mode()).lower().strip()
                engine_used = active_mode
                retrieval_start_time = time.time()

                if active_mode == "turath":
                    logger.info(f"{ORCH_TAG} [STEP 5] ⚡ TURATH STATELESS RETRIEVAL (0% Mongo)")
                    parents = await self._retrieve_via_turath(
                        queries=search_queries, domain=domain, madhhab=global_madhhab, multi_filters=multi_filters
                    )
                    engine_used = "turath"
                elif active_mode == "mongo":
                    logger.info(f"{ORCH_TAG} [STEP 5] 🍃 MONGO HYBRID RETRIEVAL")
                    parents = await self.retrieval_service.retrieve_multi(
                        queries=search_queries, 
                        domain=domain, 
                        madhhab=global_madhhab,
                        custom_filters=None,
                        multi_filters=multi_filters
                    )
                    engine_used = "mongo"
                else:  # "auto" -> Turath primary, Mongo automatic fallback
                    logger.info(f"{ORCH_TAG} [STEP 5] 🛡️ AUTO-ROUTER RETRIEVAL (Primary: Turath, Fallback: Mongo)")
                    try:
                        parents = await self._retrieve_via_turath(
                            queries=search_queries, domain=domain, madhhab=global_madhhab, multi_filters=multi_filters
                        )
                        if not parents:
                            logger.warning(f"{ORCH_TAG} [Auto-Router] Turath returned 0 results. Triggering automatic Fallback to Mongo!")
                            parents = await self.retrieval_service.retrieve_multi(
                                queries=search_queries, 
                                domain=domain, 
                                madhhab=global_madhhab,
                                custom_filters=None,
                                multi_filters=multi_filters
                            )
                            engine_used = "mongo (fallback)"
                        else:
                            engine_used = "turath"
                    except Exception as err:
                        logger.warning(f"{ORCH_TAG} [Auto-Router] Turath error ({err}). Triggering automatic Fallback to Mongo!")
                        parents = await self.retrieval_service.retrieve_multi(
                            queries=search_queries, 
                            domain=domain, 
                            madhhab=global_madhhab,
                            custom_filters=None,
                            multi_filters=multi_filters
                        )
                        engine_used = "mongo (fallback)"

                logger.info(f"      {TIMER_TAG} Total Retrieval Pipeline took {time.time() - retrieval_start_time:.2f}s")
                logger.info(f"      {RET_TAG} Found {len(parents) if parents else 0} parent context chunks.")
                
                if parents:
                    logger.info(f"      {RET_TAG} Extracted Sources:")
                    for i, p in enumerate(parents, 1):
                        meta = p.metadata
                        hierarchy = meta.get("hierarchy", "N/A")
                        book_title = meta.get("book_title", "N/A")
                        author = meta.get("author", "N/A")
                        
                        if isinstance(hierarchy, list):
                            hierarchy_str = " > ".join([str(h) for h in hierarchy])
                        else:
                            hierarchy_str = str(hierarchy)
                        if len(hierarchy_str) > 60:
                            hierarchy_str = hierarchy_str[:57] + "..."
                            
                        logger.info(f"      {RET_TAG}      {i}. {book_title} ({author}) | {hierarchy_str}")

                if not parents:
                    logger.warning(
                        f"      [Retrieval] No related texts found for query in domain='{domain}'."
                    )
                    apology_msg = "عذراً، لم أتمكن من العثور على معلومات دقيقة في المصادر والكتب المعتمدة لدي للإجابة على هذا السؤال."
                    
                    if session_id:
                        await memory_service.add_interaction(session_id, query, apology_msg)
                    
                    return {"answer": apology_msg, "citations": {}, "domain": domain, "response_mode": response_mode, "context": []}

                logger.info("-" * 70)
            
            # Step 6: Generation
            logger.info(f"{ORCH_TAG} [STEP 6] RESPONSE GENERATION")
            gen_start_time = time.time()
            
            # Join the rewritten, explicit search queries to send to the Generation LLM
            explicit_queries_for_llm = "\n".join([f"- {q}" for q in search_queries])
            
            combined_query = (
                f"سؤال المستخدم الأصلي:\n{query}\n\n"
                f"محاور البحث التي تم استخراجها:\n{explicit_queries_for_llm}"
            )

            response_data = await self.llm_service.generate_response(
                query=combined_query, domain=domain, parents=parents, chat_history=chat_history, response_mode=response_mode
            )
            logger.info(f"      {TIMER_TAG} Generation Phase took {time.time() - gen_start_time:.2f}s")

            # Step 5: Save Interaction to Memory
            if session_id:
                answer_text = response_data.get("answer", "")
                await memory_service.add_interaction(session_id, query, answer_text)

            logger.info("-" * 70)
            end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"{ORCH_TAG} [TOTAL TIME] Pipeline completed successfully in {time.time() - global_start_time:.2f}s at [{end_time}]")
            logger.info("=" * 70 + "\n")
            
            if isinstance(response_data, dict):
                response_data["engine_used"] = engine_used
                # Expose all context chunks that fed into the model
                response_data["context"] = [
                    {
                        "parent_id": getattr(p, "parent_id", ""),
                        "book_title": (getattr(p, "metadata", None) or {}).get("book_title", "غير محدد"),
                        "author": (getattr(p, "metadata", None) or {}).get("author", "غير محدد"),
                        "chapter_title": (getattr(p, "metadata", None) or {}).get("chapter_title", ""),
                        "hierarchy": (getattr(p, "metadata", None) or {}).get("hierarchy", []),
                        "start_page": (getattr(p, "metadata", None) or {}).get("start_page", 1),
                        "end_page": (getattr(p, "metadata", None) or {}).get("end_page", 1),
                        "source_url": (getattr(p, "metadata", None) or {}).get("source_url", ""),
                        "score": round(float(getattr(p, "best_child_score", 0.0)), 4),
                        "engine": (getattr(p, "metadata", None) or {}).get("engine", engine_used),
                        "content": getattr(p, "content", "")
                    }
                    for p in (parents or [])
                ]
            return response_data

        except UserApiKeyError:
            raise
        except Exception as e:
            logger.error(f"[Orchestrator] Unexpected error during pipeline execution: {redact_api_keys(e)}", exc_info=True)
            return {
                "answer": "حدث خطأ غير متوقع في معالجة طلبك.",
                "citations": {}
            }

    async def retrieve_chunks_for_voice(
        self, query: str, domain: str, session_id: Optional[Union[int, str]] = None, preferred_engine: Optional[str] = None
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
            if active_mode == "turath":
                logger.info("[Voice-Retrieval] ⚡ Using Turath Stateless Engine")
                parents = await self._retrieve_via_turath(
                    queries=search_queries, domain=domain, madhhab=madhhab_filter, author=author_filter, source_book=source_book_filter
                )
            elif active_mode == "mongo":
                logger.info("[Voice-Retrieval] 🍃 Using Mongo Hybrid Engine")
                parents = await self.retrieval_service.retrieve_multi(
                    queries=search_queries, 
                    domain=domain, 
                    madhhab=madhhab_filter,
                    custom_filters=custom_filters if custom_filters else None
                )
            else:  # "auto"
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
