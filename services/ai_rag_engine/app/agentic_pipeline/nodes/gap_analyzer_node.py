"""
gap_analyzer_node.py
--------------------
عقدة تحليل الثغرات (Gap Analyzer Node) - قلب النظام الـ Agentic.

الوظيفة:
    تقرأ وتحلل محتوى النصوص المسترجعة في أي مجال شرعي (فقه، عقيدة، تفسير، حديث، سيرة...).
    تستخرج النواحي الموجودة والنواحي المفقودة.
    إذا كانت النتائج كافية أو تجاوزنا الحد الأقصى → Generator.
    إذا كانت هناك ثغرة جوهرية → توليد جمل بحث دقيقة وموجهة حصراً للجانب الناقص.
"""

import time
import logging
from typing import List, Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from services.ai_rag_engine.app.agentic_pipeline.state import (
    ZadAgentState,
    AgentTrace,
)

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 2   # الحد الأقصى لمحاولات إعادة البحث


# ─── Structured Output للـ Gap Analyzer ─────────────────────────────────────
class GapAnalysis(BaseModel):
    """تحليل شامل ومفصل لمحتوى الوثائق المسترجعة مقارنة بسؤال المستخدم."""

    found_aspects: List[str] = Field(
        ...,
        description=(
            "قائمة بكل الجوانب والمسائل والنقاط الفرعية من سؤال المستخدم "
            "التي تتوفر لها إجابات وأدلة واضحة ومباشرة في النصوص المسترجعة. (مثال: '✓ رأي أهل السنة'، '✓ المذهب الشافعي')"
        )
    )
    missing_aspects: List[str] = Field(
        default_factory=list,
        description=(
            "قائمة بالجوانب والنقاط الفرعية المطلوبة في سؤال المستخدم ولكن لا توجد لها إجابات أو نصوص في الوثائق الحالية. "
            "(مثال: '✗ رأي الحنابلة'، '✗ وجه أسباب النزول في الآية'). فارغة إذا كان كل شيء مجاباً عنه."
        )
    )
    reasoning: str = Field(
        ...,
        description="قارن بين محتوى النصوص المسترجعة وسؤال المستخدم وبيّن سبب اعتبار النتائج كافية أو غير كافية."
    )
    is_sufficient: bool = Field(
        True,
        description=(
            "True إذا كانت النصوص المسترجعة تحتوي على إجابات شمولية وكافية للنقاط الأساسية في السؤال. "
            "False إذا كان هناك جانب جوهري في السؤال لم تتطرق له النصوص."
        )
    )
    refined_queries: List[str] = Field(
        default_factory=list,
        description=(
            "إذا كانت is_sufficient=False، اكتب 1-3 جمل بحث صريحة ومحددة حصرياً للجوانب المفقودة في missing_aspects. "
            "(⚠️ لا تطلب إطلاقاً أي نقطة تم العثور عليها وموجودة في found_aspects)."
        )
    )


_GAP_SYSTEM_PROMPT = """أنت محكّم وتدقيقي محتوى إسلامي متخصص في كافة العلوم الشرعية (فقه، عقيدة، تفسير، حديث، سيرة، تاريخ، لغة، علوم القرآن).

مهمتك قراءة محتوى المستندات المسترجعة بدقة ومقارنتها بسؤال المستخدم:

1. اقرأ نصوص المستندات واعرف ما المعلومات والأدلة الموجودة فيها.
2. استخرج النواحي الموجودة فعلياً في النصوص واكتبها في found_aspects مع بادئة ✓ (مثل: '✓ آراء الشافعية والمالكية').
3. استخرج النواحي المفقودة التي سأل عنها المستخدم ولم توجد في النصوص واكتبها في missing_aspects مع بادئة ✗ (مثل: '✗ رأي الحنابلة والحنفية').
4. احكم بكفاية النصوص (is_sufficient):
   - ضع is_sufficient = true إذا كانت النصوص تغطي الجوهر المطلوب في السؤال بشكل موثق وصحيح.
   - ضع is_sufficient = false فقط إذا كان هناك جزء جوهري وساسي سأل عنه المستخدم وغير موجود في النصوص إطلاقاً.
5. إذا كان هناك نقص (is_sufficient = false):
   - اكتب جمل بحث جديدة في refined_queries تستهدف **فقط وحصرياً** النواحي المفقودة في missing_aspects.
   - ⚠️ تحذير صارم: لا تطلب إطلاقاً في refined_queries أي نقطة موجودة ومغطاة في found_aspects.

⚠️ **تنبيه صارم جداً:** يجب عليك إرجاع كائن JSON كامل يحتوي على جميع الحقول الخمسة المطلوبة (found_aspects, missing_aspects, reasoning, is_sufficient, refined_queries) دون نسيان أي حقل!
"""


# ─── دالة عقدة الـ Gap Analyzer ──────────────────────────────────────────────
def gap_analyzer_node(state: ZadAgentState) -> dict:
    """
    عقدة تحليل الثغرات (Gap Analyzer Node).
    """
    t_start = time.time()

    # 1. إذا تجاوزنا الحد الأقصى للمحاولات → التوجيه للتوليد مباشرة
    if state.iteration_count >= MAX_ITERATIONS:
        logger.warning(
            f"[GapAnalyzer] Max iterations ({MAX_ITERATIONS}) reached. Proceeding with available docs."
        )
        duration = round(time.time() - t_start, 3)
        return {
            "is_sufficient": True,
            "trace": [AgentTrace(
                agent_name="Gap Analyzer Node",
                decision=f"Max iterations reached. Forcing generation with {len(state.retrieved_docs)} docs.",
                duration_seconds=duration,
            )],
        }

    # 2. إذا لم يُسترجع شيء على الإطلاق → إعادة البحث مباشرة
    if not state.retrieved_docs:
        logger.warning("[GapAnalyzer] No docs retrieved. Requesting re-search.")
        duration = round(time.time() - t_start, 3)
        return {
            "is_sufficient": False,
            "search_queries": [state.query],
            "trace": [AgentTrace(
                agent_name="Gap Analyzer Node",
                decision="No docs retrieved. Re-searching with original query.",
                duration_seconds=duration,
            )],
        }

    # 3. إرسال جميع النصوص المسترجعة بالكامل (حسب طلب المستخدم)
    docs_summary_header = f"إجمالي الوثائق المسترجعة: {len(state.retrieved_docs)} وثيقة.\n\nالمستندات المسترجعة (المحتوى الفعلي):\n"
    docs_summary_body = "\n\n".join([
        f"[{i+1}] {d.metadata.domain or 'عام'} | {d.metadata.madhhab or ''} | {d.metadata.book_title or ''}\n"
        f"النص: {d.content[:]}..."  # تمرير جزء كبير جداً من النص أو النص بالكامل
        for i, d in enumerate(state.retrieved_docs)
    ])
    
    docs_summary = docs_summary_header + docs_summary_body

    prompt = ChatPromptTemplate.from_messages([
        ("system", _GAP_SYSTEM_PROMPT),
        ("user", "السؤال الأصلي للمستخدم: {query}\n\n{docs_summary}"),
    ])

    from services.ai_rag_engine.app.models.LLM.factory import get_structured_llm
    llm_with_schema = get_structured_llm(GapAnalysis)
    chain = prompt | llm_with_schema
    
    try:
        analysis: GapAnalysis = chain.invoke({
            "query": state.query,
            "docs_summary": docs_summary
        })
    except Exception as e:
        logger.error(f"[Gap Analyzer] Error calling LLM: {e}")
        is_sufficient = len(state.retrieved_docs) >= 3
        analysis = GapAnalysis(
            found_aspects=["✓ تم العثور على مصادر عامة"],
            missing_aspects=[] if is_sufficient else ["✗ بحاجة لمزيد من التفصيل"],
            reasoning=f"Fallback analysis due to LLM error: {e}",
            is_sufficient=is_sufficient,
            refined_queries=[] if is_sufficient else [f"تفصيل أكثر عن: {state.query}"],
        )

    # 4. طباعة التقرير الشفاف والمنظم في الـ Terminal
    logger.info("🔍 [GapAnalyzer] Content Analysis Report:")
    logger.info(f"   ├── 🟢 Found Aspects:    {analysis.found_aspects}")
    logger.info(f"   ├── 🔴 Missing Aspects:  {analysis.missing_aspects}")
    logger.info(f"   ├── ⚖️ Reasoning:        {analysis.reasoning[:120]}...")

    duration = round(time.time() - t_start, 3)
    result = {
        "is_sufficient": analysis.is_sufficient,
        "trace": [AgentTrace(
            agent_name="Gap Analyzer Node",
            decision=(
                f"is_sufficient={analysis.is_sufficient} | "
                f"Found: {len(analysis.found_aspects)} | "
                f"Missing: {len(analysis.missing_aspects)} | "
                f"Reason: {analysis.reasoning[:80]}"
            ),
            duration_seconds=duration,
        )],
    }

    if not analysis.is_sufficient and analysis.refined_queries:
        result["search_queries"] = analysis.refined_queries
        logger.info(f"   └── 🎯 Decision: Insufficient -> New Targeted Queries: {analysis.refined_queries}")
    else:
        logger.info(f"   └── 🎯 Decision: Sufficient -> Proceeding to Generator.")

    return result


# ─── دالة التوجيه (Edge Function) ────────────────────────────────────────────
def decide_after_gap_analysis(state: ZadAgentState) -> Literal["generator", "retrieval"]:
    """
    دالة تُقرر مسار الـ Graph بعد الـ Gap Analyzer:
        - is_sufficient=True  → generator (توليد الإجابة)
        - is_sufficient=False → retrieval (البحث المباشر باستخدام الجمل الجديدة للـ GapAnalyzer)
    """
    if state.is_sufficient or state.iteration_count >= MAX_ITERATIONS:
        return "generator"
    return "retrieval"
