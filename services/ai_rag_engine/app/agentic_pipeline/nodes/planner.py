"""
planner.py
----------
عقدة التخطيط (Planner Node) - الخطوة الثانية في الـ Graph (بعد Router).

الوظيفة:
    يستلم سؤالاً شرعياً مصنفاً (route=scholarly) ومحدد الـ domain.
    يُنتج في LLM Call واحد (Structured Output):
        1. search_queries: جمل بحث محسّنة (1-3 جمل).
           - إذا كان السؤال بسيطاً → جملة واحدة مُعاد صياغتها.
           - إذا كان السؤال مقارنة أو متعدد → يُفكّكه إلى sub-queries.
        2. filters: فلاتر دقيقة (Exact Match من القوائم المُقيّدة).

قاعدة الفلترة الذهبية:
    - لا نضع author/book في الفلاتر إلا إذا طلب البحث INSIDE كتبه حصراً.
    - الأسماء تُضاف لـ search_queries لا للفلاتر.
    - القيم يجب أن تكون من القوائم المُعيّارية فقط (Exact Match).
"""

import time
import logging
from typing import List, Optional, Literal, get_args
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from services.ai_rag_engine.app.agentic_pipeline.state import (
    ZadAgentState,
    SearchFilters,
    DomainType,
    AgentTrace,
)
from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.models import (
    DOMAIN_BOOKS,
    DOMAIN_AUTHORS,
    KitabType,
)
from services.ai_rag_engine.app.infrastructure.mongo_db.mongo_router import (
    _normalize_madhhab,
)

logger = logging.getLogger(__name__)


# ─── أنواع الفلاتر الثابتة (Exact Match) ────────────────────────────────────
MadhhabhType = Literal["حنفي", "مالكي", "شافعي", "حنبلي", "مقارن"]


# ─── 1. بناء الـ Schema ديناميكياً حسب المجال ───────────────────────────────
def _build_planner_schema(domain: Optional[str]) -> type[BaseModel]:
    """
    يُولّد PlannerDecision مع قوائم الكتب والمؤلفين الخاصة بالمجال.
    هذا يضمن أن المودل لا يُرجع اسم كتاب أو مؤلف غير موجود في قاعدة البيانات.
    """
    _DOMAIN_KEY_MAP = {
        DomainType.FIQH:             "فقه",
        DomainType.AQEEDAH:          "العقيدة",
        DomainType.TAFSEER:          "التفسير",
        DomainType.HADITH:           "الحديث",
        DomainType.SEERAH:           "السيرة",
        DomainType.LANGUAGE_SCIENCES:"علوم اللغة",
        DomainType.HISTORY:          "التاريخ",
    }

    domain_key  = _DOMAIN_KEY_MAP.get(domain, "فقه")
    books_list  = DOMAIN_BOOKS.get(domain_key, [])
    authors_list = DOMAIN_AUTHORS.get(domain_key, [])

    logger.info(
        f"[Planner] Building schema for domain='{domain_key}' "
        f"| {len(books_list)} books, {len(authors_list)} authors available."
    )

    BooksEnum   = Literal[tuple(books_list)]   if books_list   else str
    AuthorsEnum = Literal[tuple(authors_list)] if authors_list else str

    class PlannerDecision(BaseModel):
        """
        المخرجات الكاملة التي يُنتجها الـ Planner في LLM Call واحد.
        المودل يفكر ثم يملأ هذه الحقول مرة واحدة.
        """

        # ── Chain of Thought ────────────────────────────────────────────────
        reasoning: str = Field(
            ...,
            description=(
                "فكّر بصوت عالٍ قبل الإجابة:\n"
                "- هل السؤال بسيط أم مركب (يحتاج تفكيك)?\n"
                "- هل ذُكر مذهب أو كتاب أو مؤلف بشكل صريح?\n"
                "- هل طُلب البحث داخل كتاب محدد أم مجرد ذكر اسم عالم?"
            )
        )

        # ── Search Queries (القلب الأساسي) ──────────────────────────────────
        search_queries: List[str] = Field(
            ...,
            min_length=1,
            max_length=4,
            description=(
                "جمل البحث المحسّنة بالعربية الفصحى.\n"
                "- سؤال بسيط → جملة واحدة مُعاد صياغتها للبحث الدلالي.\n"
                "- سؤال مقارنة بين مذاهب → جملة لكل مذهب من المذاهب الأربعة (الحنفية، المالكية، الشافعية، الحنابلة).\n"
                "- سؤال فيه عالم → أضف اسمه هنا وليس في author."
            )
        )

        # ── الفلاتر الدقيقة (Exact Match - تُضيّق نطاق البحث) ───────────────
        madhhab: Optional[MadhhabhType] = Field(
            None,
            description=(
                "المذهب - فقط إذا طلب المستخدم صراحة البحث في مذهب بعينه. "
                "لو سأل عن مقارنة بين كل المذاهب → اتركه فارغاً."
            )
        )
        kitab: Optional[KitabType] = Field(
            None,
            description=(
                "باب الفقه الكبير (كتاب الصلاة، كتاب الزكاة...) - للفقه فقط. "
                "ساعد في تضييق نطاق البحث داخل المجال."
            )
        )
        author: Optional[List[AuthorsEnum]] = Field(
            None,
            description=(
                "⚠️ STRICT: ضع المؤلف هنا فقط إذا طلب المستخدم البحث "
                "داخل كتبه/مؤلفاته حصراً. "
                "مثال صحيح: 'ابحث في كتب ابن تيمية عن X'. "
                "مثال خاطئ: 'ما رأي ابن تيمية في X' → ضع اسمه في search_queries."
            )
        )
        source_book: Optional[List[BooksEnum]] = Field(
            None,
            description=(
                "⚠️ STRICT: ضع الكتاب هنا فقط إذا طلب البحث داخل هذا الكتاب حصراً. "
                "مثال: 'في صحيح البخاري' أو 'من المغني'. "
                "MUST be from the allowed list for this domain."
            )
        )

    return PlannerDecision


# ─── 2. الـ System Prompt ────────────────────────────────────────────────────
_SYSTEM_PROMPT = """أنت خبير استراتيجي في مكتبة (زاد) الإسلامية.
مهمتك الوحيدة: وضع خطة بحث مثالية للسؤال الشرعي المُحوَّل إليك.

تعليمات ذهبية (مستوحاة من النظام القديم):
1. **تقسيم الأسئلة المركبة (MULTI-QUERY SPLITTING):** إذا طلب المستخدم معلومات من عدة مذاهب أو عدة كتب (مثل: "حكم الصلاة عند المالكية والشافعية")، قسّمها إلى جمل بحث منفصلة لكل مذهب أو كتاب. 
2. **استخراج المؤلف (AUTHOR):** استخرج المؤلف فقط إذا ذُكر صراحة في السؤال (مثال: "في كتب ابن تيمية"). لا تخمن اسم المؤلف بناءً على اسم الكتاب. 
3. **المذاهب الأربعة:** إذا سأل عن "المذاهب الأربعة" أو فقه مقارن عام، اترك فلتر المذهب فارغاً `null` ولا تختر مذهباً بعينه.
4. **منع التكرار والشرح:** ⚠️ اكتب جمل البحث لتكون قصيرة، مباشرة، وموجزة جداً. يُمنع كتابة أي شروحات أو أسماء علماء داخل الجملة إذا لم يطلبها المستخدم نصاً. (مثال صحيح: "شروط الصلاة عند الحنفية"). لا تضع أي أقواس أو إضافات.
"""


# ─── 3. دالة عقدة التخطيط ────────────────────────────────────────────────────
def planner_node(state: ZadAgentState) -> dict:
    """
    عقدة التخطيط (Planner Node).

    Input من الـ State:
        - query:        السؤال الأصلي
        - domain:       المجال (حدده الـ Router)
        - chat_history: لفهم السياق (أسئلة follow-up)

    Output (تحديثات للـ State):
        - search_queries: جمل البحث المحسّنة
        - filters:        الفلاتر الدقيقة بعد التطبيع
        - trace:          سجل قرار الـ Planner
    """
    t_start = time.time()
    domain  = state.domain or DomainType.FIQH

    # 1. بناء الـ Schema ديناميكياً حسب المجال
    PlannerDecision = _build_planner_schema(domain)

    # 2. إعداد الـ Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        ("placeholder", "{chat_history}"),
        ("user", "المجال: {domain}\nالسؤال: {query}"),
    ])

    # 3. استدعاء المودل بـ Structured Output مع Fallback أوتوماتيكي لـ Groq
    from services.ai_rag_engine.app.models.LLM.factory import get_structured_llm
    llm_with_schema = get_structured_llm(PlannerDecision)
    chain = prompt | llm_with_schema
    
    try:
        decision = chain.invoke({
            "domain":      domain,
            "query":       state.query,
            "chat_history": state.chat_history,
        })
    except Exception as e:
        logger.error(f"[Planner] Error calling LLM: {e}")
        # Fallback decision
        decision = PlannerDecision(
            reasoning=f"Fallback due to error: {e}",
            search_queries=[state.query],
            madhhab=None,
            kitab=None,
            author=None,
            source_book=None,
        )

    # 4. تطبيع قيم الفلاتر (Normalize) لتتطابق مع ما هو مُخزّن في Qdrant
    # القيم في Qdrant: madhhab="hanafi" وليس "حنفي"
    filters = SearchFilters(
        madhhab=_normalize_madhhab(decision.madhhab),
        author=", ".join(decision.author) if decision.author else None,
        book=", ".join(decision.source_book) if decision.source_book else None,
        kitab=decision.kitab,
    )

    duration = round(time.time() - t_start, 3)

    logger.info(
        f"[Planner] queries={decision.search_queries} | "
        f"filters=madhhab={filters.madhhab}, author={filters.author}, book={filters.book}"
    )

    return {
        "search_queries": decision.search_queries,
        "filters":        filters,
        "trace": [AgentTrace(
            agent_name="Planner Node",
            decision=(
                f"Queries: {decision.search_queries} | "
                f"Filters: {filters.model_dump(exclude_none=True)} | "
                f"Reason: {decision.reasoning[:80]}..."
            ),
            duration_seconds=duration,
        )],
    }
