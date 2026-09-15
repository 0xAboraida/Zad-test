"""
generator_node.py
-----------------
عقدة التوليد (Generator Node) - الخطوة الأخيرة في الـ Graph.

الوظيفة:
    تستدعي llm_service.generate_response() الموجود بالفعل
    وتُحوّل مخرجاته إلى الـ State Format.
"""

import time
import logging
from typing import List

from services.ai_rag_engine.app.agentic_pipeline.state import (
    ZadAgentState,
    Citation,
    AgentTrace,
    DomainType,
)
from services.ai_rag_engine.app.pipeline.generation.llm_service import llm_service
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent

logger = logging.getLogger(__name__)

_DOMAIN_STR_MAP = {
    DomainType.FIQH:              "فقه",
    DomainType.USOOL_AL_FIQH:     "فقه",
    DomainType.AQEEDAH:           "العقيدة",
    DomainType.TAFSEER:           "التفسير",
    DomainType.HADITH:            "الحديث",
    DomainType.SEERAH:            "السيرة",
    DomainType.LANGUAGE_SCIENCES: "علوم اللغة",
    DomainType.HISTORY:           "التاريخ",
    DomainType.QURAN_SCIENCES:    "علوم القرآن",
    DomainType.TAZKIYAH:          "فقه",
    DomainType.SIYASAH:           "فقه",
}


def _state_docs_to_retrieved_parents(state: ZadAgentState) -> List[RetrievedParent]:
    """
    يُحوّل RetrievedDocument (State format) إلى RetrievedParent
    الذي يتوقعه llm_service.
    """
    from dataclasses import field as dc_field

    # أخذ عينة متوازنة تغطي جميع المذاهب بدلاً من الاقتصاص العشوائي
    balanced_docs = []
    madhhab_count = {}
    
    # بناءً على طلبك: نأخذ 5 وثائق لكل مذهب (حتى 20 وثيقة كحد أقصى)
    for doc in state.retrieved_docs:
        m = doc.metadata.madhhab if doc.metadata else "عام"
        if madhhab_count.get(m, 0) < 5:
            balanced_docs.append(doc)
            madhhab_count[m] = madhhab_count.get(m, 0) + 1
            
    # إذا كان العدد لا يزال صغيراً (أقل من 20)، نضيف الباقي
    if len(balanced_docs) < 20:
        for doc in state.retrieved_docs:
            if doc not in balanced_docs and len(balanced_docs) < 20:
                balanced_docs.append(doc)
                
    docs_to_process = balanced_docs
    parents = []
    
    for doc in docs_to_process:
        meta_raw = doc.metadata.model_dump(exclude_none=True) if doc.metadata else {}
        if "hierarchy" in meta_raw and isinstance(meta_raw["hierarchy"], list):
            meta_raw["hierarchy"] = meta_raw["hierarchy"]

        # تقصير النص الأصلي إذا كان طويلاً جداً (مثلاً أقصى حد 5000 حرف للـ Parent الواحد)
        # للحفاظ على حد الـ Context لـ LLMs وتقليل الاستهلاك (Quota)
        max_chars = 4000
        content = doc.content[:max_chars] + "..." if len(doc.content) > max_chars else doc.content
        original_content = doc.original_content or doc.content
        original_content = original_content[:max_chars] + "..." if len(original_content) > max_chars else original_content

        parent = RetrievedParent(
            parent_id=doc.parent_id,
            content=content,
            original_content=original_content,
            metadata=meta_raw,
            best_child_score=doc.score,
            triggered_by=doc.triggered_by or [],
        )
        parents.append(parent)
    return parents


async def generator_node(state: ZadAgentState) -> dict:
    """
    عقدة التوليد (Generator Node).

    Input من الـ State:
        - query:          السؤال الأصلي
        - search_queries: الجمل التي بُحث بها (للـ context)
        - retrieved_docs: الوثائق التي اسُترجعت
        - domain:         المجال

    Output (تحديثات للـ State):
        - final_answer: الإجابة النهائية
        - citations:    المصادر المُستخدمة
        - trace:        سجل العملية
    """
    t_start = time.time()

    domain_str  = _DOMAIN_STR_MAP.get(state.domain, "فقه")

    # بناء الـ Combined Query كما يفعل الـ Orchestrator القديم
    explicit_queries = "\n".join([f"- {q}" for q in (state.search_queries or [state.query])])
    combined_query = (
        f"سؤال المستخدم الأصلي:\n{state.query}\n\n"
        f"محاور البحث التي تم استخراجها:\n{explicit_queries}"
    )

    # تحويل الوثائق للـ Format الذي يتوقعه llm_service
    parents = _state_docs_to_retrieved_parents(state)

    if not parents:
        logger.warning("[GeneratorNode] No documents to generate from. Returning fallback.")
        return {
            "final_answer": "عذراً، لم أتمكن من العثور على معلومات كافية في المصادر المعتمدة للإجابة على هذا السؤال.",
            "citations":    [],
            "trace": [AgentTrace(
                agent_name="Generator Node",
                decision="No docs available. Returned fallback message.",
                duration_seconds=round(time.time() - t_start, 3),
            )],
        }

    logger.info(
        f"[GeneratorNode] Generating response | "
        f"domain='{domain_str}' | parents={len(parents)}"
    )

    # استدعاء llm_service مباشرة
    response_data = await llm_service.generate_response(
        query=combined_query,
        domain=domain_str,
        parents=parents,
    )

    answer       = response_data.get("answer", "")
    raw_citations = response_data.get("citations", {})

    # تحويل citations dict → List[Citation] للـ State
    citations = []
    for idx, (key, cit_data) in enumerate(raw_citations.items(), start=1):
        citations.append(Citation(
            index=idx,
            book_title=cit_data.get("book_title", ""),
            author=cit_data.get("author", ""),
            madhhab=cit_data.get("madhhab"),
            part=cit_data.get("part"),
            page_id=cit_data.get("page_id"),
            hierarchy=cit_data.get("hierarchy"),
            source_url=cit_data.get("source_url"),
        ))

    duration = round(time.time() - t_start, 3)
    logger.info(f"[GeneratorNode] Done | citations={len(citations)} in {duration}s")

    return {
        "final_answer": answer,
        "citations":    citations,
        "trace": [AgentTrace(
            agent_name="Generator Node",
            decision=f"Generated response | {len(citations)} citations | {len(answer)} chars",
            duration_seconds=duration,
        )],
    }
