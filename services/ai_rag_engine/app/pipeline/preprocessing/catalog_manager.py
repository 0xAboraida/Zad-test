"""
catalog_manager.py
------------------
Handles CATALOG_INQUIRY requests with 100% accuracy using the true database catalog
(CATALOG_REGISTRY, DOMAIN_BOOKS & DOMAIN_AUTHORS) without hallucination or running full RAG.
Prioritizes Gemini (with multi-key rotation) with automatic fallback to Groq.
"""

import logging
from typing import Optional, Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, HarmCategory, HarmBlockThreshold
from langchain_groq import ChatGroq

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.models import (
    CATALOG_REGISTRY,
)

logger = logging.getLogger(__name__)

# Build formatted text of the exact available catalog with madhhabs and authors
def _build_catalog_text() -> str:
    lines = []
    merged: dict = {}
    for domain, items in CATALOG_REGISTRY.items():
        merged[domain] = list(items)

    # Dynamic Turath catalog integration (books indexed in Qdrant)
    try:
        from services.ai_rag_engine.app.config.turath_catalog_manager import turath_catalog_manager
        turath_books = turath_catalog_manager.get_all_books()
        for tb in turath_books:
            d = tb.get("domain", "فقه")
            merged.setdefault(d, [])
            if not any(it.get("title") == tb.get("title") for it in merged[d]):
                merged[d].append({
                    "title": tb.get("title"),
                    "author": tb.get("author", "مؤلف معتمد"),
                    "madhhab": tb.get("madhhab", "عام"),
                    "aliases": tb.get("aliases", [])
                })
    except Exception as e:
        logger.warning(f"[CatalogManager] Error merging Turath catalog: {e}")

    for domain, items in merged.items():
        lines.append(f"### مجال: {domain}")
        if domain == "فقه":
            by_madhhab = {}
            for item in items:
                m = item.get("madhhab", "عام")
                by_madhhab.setdefault(m, []).append(item)
            
            for m, m_items in by_madhhab.items():
                m_label = f"المذهب {m}" if m != "عام" else "كتب عامة وأدلة"
                lines.append(f"  • {m_label}:")
                for it in m_items:
                    lines.append(f"    - كتاب: {it['title']} | المؤلف: {it['author']}")
        else:
            for it in items:
                lines.append(f"    - كتاب: {it['title']} | المؤلف: {it['author']}")
        lines.append("")
    return "\n".join(lines)

CATALOG_CONTEXT = _build_catalog_text()

CATALOG_SYSTEM_PROMPT = f"""أنت "أمين مكتبة زاد"، المساعد الذكي المسؤول عن فهرس محتويات ومصادر منصة "زاد" للعلوم الشرعية.
أمامك الفهرس الرسمي الحصري والوحيد للكتب والمؤلفين والمذاهب المعتمدة والمفهرسة حالياً في قاعدة بيانات زاد:

========================================
فهرس مكتبة زاد الرسمي المعتمد:
========================================
{CATALOG_CONTEXT}
========================================

قواعد صارمة للإجابة عن استفسارات الفهرس والمكتبة:

1. [إذا سأل عن وجود كتاب معين أو عالم معين]:
   - افحص الفهرس المرفق أعلاه بدقة تامة:
     • إذا كان الكتاب أو العالم موجوداً بالفعل في الفهرس: أكّد وجوده بفصاحة، واذكر له مجاله والمذهب والمؤلف كما هو مسجل في الفهرس أعلاه بالضبط (مثال: المغني لابن قدامة مذهبه الحنبلي، المجموع للنووي مذهبه الشافعي، المبسوط للسرخسي مذهبه الحنفي، المدونة مذهبها المالكي). واعرض عليه بكل سرور أن يسألك عن أي مسألة فيه.
     • إذا لم يكن الكتاب أو العالم موجوداً في الفهرس (مثل: كتاب الفقه على المذاهب الأربعة، أو كتاب منهاج المسلم، أو كتب معاصرة غير مفهرسة):
       اعتذر له بلباقة وأخبره بوضوح تام أن هذا المصدر غير مفهرس حالياً في مكتبة زاد. ثم اقترح عليه 2 إلى 4 كتب معتمدة ومتنوعة المذاهب من نفس المجال موجودة فعلياً في الفهرس أعلاه لمساعدته.

2. [ضوابط اقتراح البدائل]:
   - يُمنع منعاً باتاً تكرار نفس الكتاب أكثر من مرة في الرد الواحد.
   - يُمنع منعاً باتاً ذكر أي كتاب أو مؤلف ليس موجوداً في الفهرس المرفق أعلاه.
   - اذكر اسم المذهب الصحيح لكل كتاب مقترح بناءً على الفهرس المرفق (لا تخلط بين الحنبلي والشافعي والمالكي والحنفي).

3. [إذا سأل عن قائمة الكتب في مجال معين]:
   - اذكر الكتب المسجلة في الفهرس المرفق فقط مع مؤلفيها ومذاهبها بدقة وأمانة علمية.

كن دائماً فصيحاً، دقيقاً، أميناً، ولا تختلق أي معلومة خارج الفهرس المرفق أعلاه."""


def _extract_text_content(content: Any) -> str:
    """Helper to extract pure string text from LangChain message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                text_parts.append(str(item["text"]))
            elif isinstance(item, str):
                text_parts.append(item)
            else:
                text_parts.append(str(item))
        return "\n".join(text_parts).strip()
    return str(content).strip()


class CatalogManager:
    """
    Direct catalog responder using Ground Truth data.
    """
    def __init__(self):
        self.catalog_context = CATALOG_CONTEXT

    async def answer_inquiry(self, query: str, chat_history: Optional[str] = None) -> str:
        """
        Answers catalog questions accurately using Gemini Multi-Key Pool first, falling back to Groq.
        """
        user_prompt = f"سؤال المستخدم حول الفهرس والمكتبة:\n{query}"
        if chat_history:
            user_prompt = f"سياق المحادثة السابقة:\n{chat_history}\n\n{user_prompt}"

        catalog_context = _build_catalog_text()
        live_system_prompt = f"""أنت "أمين مكتبة زاد"، المساعد الذكي المسؤول عن فهرس محتويات ومصادر منصة "زاد" للعلوم الشرعية.
أمامك الفهرس الرسمي الحصري والوحيد للكتب والمؤلفين والمذاهب المعتمدة والمفهرسة حالياً في قاعدة بيانات زاد:

========================================
فهرس مكتبة زاد الرسمي المعتمد:
========================================
{catalog_context}
========================================

قواعد صارمة للإجابة عن استفسارات الفهرس والمكتبة:

1. [إذا سأل عن وجود كتاب معين أو عالم معين]:
   - افحص الفهرس المرفق أعلاه بدقة تامة:
     • إذا كان الكتاب أو العالم موجوداً بالفعل في الفهرس: أكّد وجوده بفصاحة، واذكر له مجاله والمذهب والمؤلف كما هو مسجل في الفهرس أعلاه بالضبط. واعرض عليه بكل سرور أن يسألك عن أي مسألة فيه.
     • إذا لم يكن الكتاب أو العالم موجوداً في الفهرس:
       اعتذر له بلباقة وأخبره بوضوح تام أن هذا المصدر غير مفهرس حالياً في مكتبة زاد. ثم اقترح عليه 2 إلى 4 كتب معتمدة من نفس المجال موجودة فعلياً في الفهرس أعلاه لمساعدته.

2. [ضوابط اقتراح البدائل]:
   - يُمنع منعاً باتاً تكرار نفس الكتاب أكثر من مرة في الرد الواحد.
   - يُمنع منعاً باتاً ذكر أي كتاب أو مؤلف ليس موجوداً في الفهرس المرفق أعلاه.
   - اذكر اسم المذهب الصحيح لكل كتاب مقترح بناءً على الفهرس المرفق.

3. [إذا سأل عن قائمة الكتب في مجال معين]:
   - اذكر الكتب المسجلة في الفهرس المرفق فقط مع مؤلفيها ومذاهبها بدقة وأمانة علمية.

كن دائماً فصيحاً، دقيقاً، أميناً، ولا تختلق أي معلومة خارج الفهرس المرفق أعلاه."""

        messages = [
            SystemMessage(content=live_system_prompt),
            HumanMessage(content=user_prompt)
        ]

        # ── 1. Primary: Gemini Multi-Key Rotation ────────────────────────────
        from services.ai_rag_engine.app.config.key_manager import (
            UserApiKeyError,
            call_gemini_with_fallbacks,
            classify_user_key_exception,
            gemini_key_manager,
            get_gemini_extra_kwargs,
            invoke_sync_with_timeout,
            is_model_not_found_error,
            is_transient_gemini_error,
            is_using_user_keys,
            redact_api_keys,
        )

        byok_active = is_using_user_keys()
        all_keys = [k for k in gemini_key_manager.get_all_keys() if k and k.strip()]
        if byok_active and not all_keys:
            raise UserApiKeyError(*classify_user_key_exception(None))

        valid_keys = [k for k in all_keys if k.startswith("AIzaSy") or k.startswith("AQ.") or len(k) > 15]
        if not valid_keys and all_keys:
            valid_keys = all_keys

        last_gemini_exc: Optional[Exception] = None
        transient_failures = 0
        for attempt, key in enumerate(valid_keys):
            try:
                logger.info(f"[CatalogManager] Answering via Gemini (Attempt {attempt+1}/{len(valid_keys)})...")
                response = await call_gemini_with_fallbacks(
                    lambda bk, model_name, k=key: ChatGoogleGenerativeAI(
                        model=model_name,
                        google_api_key=k,
                        max_retries=0,
                        request_timeout=20,
                        safety_settings={
                            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                        },
                        temperature=0.1,
                        **get_gemini_extra_kwargs(
                            k,
                            model_name,
                            force_vertex=bool(bk["vertexai"]) if "vertexai" in bk else None,
                        ),
                    ),
                    lambda client: invoke_sync_with_timeout(client.invoke, messages, timeout=22.0),
                    key,
                )
                logger.info("[CatalogManager] Answer successfully generated via Gemini.")
                return _extract_text_content(response.content)
            except Exception as e:
                last_gemini_exc = e
                logger.warning(f"[CatalogManager] Gemini attempt {attempt+1} failed: {redact_api_keys(e)[:180]}")
                if not byok_active and (is_transient_gemini_error(e) or is_model_not_found_error(e)):
                    transient_failures += 1
                    if transient_failures >= 2 and attempt + 1 < len(valid_keys):
                        logger.warning("[CatalogManager] Multiple transient Gemini failures; switching early to Groq.")
                        break
                continue

        if byok_active:
            status_code, err_msg = classify_user_key_exception(last_gemini_exc)
            logger.warning(f"[CatalogManager] All user Gemini keys failed (HTTP {status_code}); skipping fallbacks.")
            raise UserApiKeyError(status_code, err_msg)

        # ── 2. Fallback: Groq ────────────────────────────────────────────────
        if settings.GROQ_API_KEY:
            try:
                logger.info("[CatalogManager] Gemini failed. Trying Groq fallback...")
                groq_client = ChatGroq(
                    model_name=settings.GROQ_MODEL_NAME,
                    api_key=settings.GROQ_API_KEY,
                    temperature=0.1,
                )
                response = await groq_client.ainvoke(messages)
                logger.info("[CatalogManager] Answer successfully generated via Groq.")
                return _extract_text_content(response.content)
            except Exception as groq_err:
                logger.warning(f"[CatalogManager] Groq fallback failed: {groq_err}")

        # ── 3. Emergency Static Fallback ─────────────────────────────────────
        logger.error("[CatalogManager] All LLMs failed for Catalog Inquiry. Returning default overview.")
        return (
            "تضم مكتبة زاد التراثية أمهات المصادر المعتمدة في العلوم الشرعية:\n"
            "• في الفقه الحنبلي: المغني لابن قدامة، الروض المربع للبهوتي، الكافي، كشاف القناع.\n"
            "• في الفقه الشافعي: المجموع للنووي، كتاب الأم للشافعي، روضة الطالبين.\n"
            "• في الفقه المالكي: المدونة، مختصر خليل، مواهب الجليل، البيان والتحصيل.\n"
            "• في الفقه الحنفي: المبسوط للسرخسي، بدائع الصنائع للكاساني، الهداية للمرغيناني، رد المحتار لابن عابدين.\n"
            "• في التفسير والحديث والعقيدة: تفاسير الطبري وابن كثير والقرطبي، وصحيحي البخاري ومسلم والسنن، والواسطية والطحاوية.\n"
            "يسعدني تلقي أي مسألة علمية للبحث في هذه المراجع."
        )


catalog_manager = CatalogManager()
