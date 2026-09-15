"""
retrieval_node.py
-----------------
عقدة الاسترجاع (Retrieval Node) - الخطوة الثالثة في الـ Graph.

الوظيفة:
    تستدعي retrieval_service.retrieve_multi() الموجود بالفعل
    دون تعديل أي كود خارج مجلد agentic_pipeline.
    تُحوّل مخرجات RetrievedParent إلى RetrievedDocument للـ State.
"""

import time
import logging
from typing import Optional

from services.ai_rag_engine.app.agentic_pipeline.state import (
    ZadAgentState,
    RetrievedDocument,
    DocumentMetadata,
    AgentTrace,
    DomainType,
)
from services.ai_rag_engine.app.pipeline.retrieval.retrieval_service import retrieval_service
from services.ai_rag_engine.app.infrastructure.mongo_db.mongo_router import _normalize_domain

logger = logging.getLogger(__name__)

# ── خريطة DomainType إلى String الذي يقبله retrieval_service ─────────────────
_DOMAIN_STR_MAP = {
    DomainType.FIQH:              "فقه",
    DomainType.USOOL_AL_FIQH:     "فقه",        # يبحث في نفس collection الفقه
    DomainType.AQEEDAH:           "العقيدة",
    DomainType.TAFSEER:           "التفسير",
    DomainType.HADITH:            "الحديث",
    DomainType.SEERAH:            "السيرة",
    DomainType.LANGUAGE_SCIENCES: "علوم اللغة",
    DomainType.HISTORY:           "التاريخ",
    DomainType.QURAN_SCIENCES:    "علوم القرآن",
    DomainType.TAZKIYAH:          "فقه",         # fallback مؤقت
    DomainType.SIYASAH:           "فقه",         # fallback مؤقت
}


async def retrieval_node(state: ZadAgentState) -> dict:
    """
    عقدة الاسترجاع (Retrieval Node).

    Input من الـ State:
        - search_queries: جمل البحث (أنتجها الـ Planner)
        - domain:         المجال (أنتجه الـ Router)
        - filters:        الفلاتر الدقيقة (أنتجها الـ Planner)

    Output (تحديثات للـ State):
        - retrieved_docs: الوثائق المسترجعة
        - is_sufficient:  False دائماً هنا (الـ Gap Analyzer هو من يقرر)
        - iteration_count: +1
        - trace:          سجل العملية
    """
    t_start = time.time()

    queries  = state.search_queries or [state.query]
    domain   = state.domain or DomainType.FIQH
    filters  = state.filters

    domain_str = _DOMAIN_STR_MAP.get(domain, "فقه")

    # بناء الفلاتر بالصيغة التي يتوقعها retrieval_service
    madhhab_filter = filters.madhhab if filters else None

    # بناء الفلاتر المخصصة لكل سؤال فرعي (Multi-Filters per Sub-Query)
    madhhab_keywords = {
        "شافعي": ["شافعية", "شافعي", "الشافعية", "الشافعي"],
        "مالكي": ["مالكية", "مالكي", "المالكية", "المالكي"],
        "حنفي": ["حنفية", "حنفي", "الحنفية", "الحنفي", "أبي حنيفة", "أبو حنيفة"],
        "حنبلي": ["حنابلة", "حنبلي", "الحنابلة", "الحنبلي", "أحمد بن حنبل"],
    }

    multi_filters = []
    for q in queries:
        q_filter = {}
        if filters:
            if filters.author:
                q_filter["metadata.author"] = filters.author
            if filters.book:
                q_filter["metadata.book_title"] = filters.book
        
        # استخراج المذهب الخاص بالجملة الفرعية إن وجد
        q_madhhab = None
        for m_name, m_keys in madhhab_keywords.items():
            if any(k in q for k in m_keys):
                q_madhhab = m_name
                break
        
        if q_madhhab:
            q_filter["metadata.madhhab"] = q_madhhab
        elif madhhab_filter:
            q_filter["metadata.madhhab"] = madhhab_filter

        multi_filters.append(q_filter)

    logger.info(
        f"[RetrievalNode] Starting retrieval | "
        f"queries={len(queries)} domain='{domain_str}' "
        f"multi_filters={multi_filters}"
    )

    # استدعاء retrieval_service وتمرير الفلاتر الخاصة بكل سؤال فرعي
    parents = await retrieval_service.retrieve_multi(
        queries=queries,
        domain=domain_str,
        madhhab=madhhab_filter,
        custom_filters=None,
        multi_filters=multi_filters,
    )

    # تحويل RetrievedParent → RetrievedDocument للـ State
    retrieved_docs = []
    for p in (parents or []):
        meta_raw = p.metadata or {}
        doc = RetrievedDocument(
            parent_id=p.parent_id,
            content=p.content,
            original_content=p.original_content,
            score=p.best_child_score,
            metadata=DocumentMetadata(
                domain=meta_raw.get("domain"),
                madhhab=meta_raw.get("madhhab"),
                book_title=meta_raw.get("book_title"),
                author=meta_raw.get("author"),
                part=meta_raw.get("part"),
                page_id=meta_raw.get("page_id"),
                hierarchy=meta_raw.get("hierarchy") or [],
            ),
            triggered_by=p.triggered_by or [],
        )
        retrieved_docs.append(doc)

    # دمج الوثائق الجديدة مع الوثائق القديمة (لأننا قد نكون في الدورة الثانية من الـ Gap Analyzer)
    all_docs = state.retrieved_docs.copy()
    all_docs.extend(retrieved_docs)

    duration = round(time.time() - t_start, 3)
    logger.info(f"[RetrievalNode] Done | found={len(retrieved_docs)} NEW docs (Total: {len(all_docs)}) in {duration}s")

    return {
        "retrieved_docs":  all_docs,
        "is_sufficient":   False,           # الـ Gap Analyzer سيُقرر
        "iteration_count": state.iteration_count + 1,
        "trace": [AgentTrace(
            agent_name="Retrieval Node",
            decision=f"Retrieved {len(retrieved_docs)} docs for {len(queries)} queries in domain='{domain_str}'",
            duration_seconds=duration,
        )],
    }
