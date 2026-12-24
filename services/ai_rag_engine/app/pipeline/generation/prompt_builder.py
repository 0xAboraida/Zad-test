"""
prompt_builder.py
-----------------
Constructs the final text payload injected into the LLM context window.

Flow:
    1. Context Building: Iterates over the `RetrievedParent` documents and formats them into a structured text block.
    2. Prompt Selection: Fetches the hardcoded Arabic Prompt Template specific to the requested domain (e.g., Fiqh vs. Seerah).
    3. Injection: Injects the formatted context string and the user's query into the template.

Why a Prompt Builder?
    It keeps the `llm_service` clean from massive strings and formatting logic.
    It also ensures that we only inject the `content` (normalized text without diacritics)
    into the LLM context for faster generation, rather than sending the heavy `original_content`.
"""

from typing import List
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent
from services.ai_rag_engine.app.pipeline.generation.prompts import get_prompt_for_domain


def build_context_string(parents: List[RetrievedParent]) -> str:
    """
    Builds the formatted context string injected into the LLM system prompt.

    Uses `parent.content` (normalized, no diacritics) for faster LLM comprehension.
    The diacritized `original_content` is sent separately to the UI via citations.py.
    """
    context_parts = []

    for i, parent in enumerate(parents, start=1):
        metadata = parent.metadata or {}
        book_title = str(metadata.get("book_title") or "غير معروف")
        author = str(metadata.get("author") or "غير معروف")
        part = str(metadata.get("part") or "")
        page_id = str(
            metadata.get("page_id")
            or metadata.get("start_page")
            or metadata.get("page")
            or ""
        )
        start_page = metadata.get("start_page")
        end_page = metadata.get("end_page")
        page_range = ""
        if start_page and end_page and str(end_page) != str(start_page):
            page_range = f" (من {start_page} إلى {end_page})"
        citation_pages = metadata.get("citation_pages") or []
        citation_page_line = ""
        if citation_pages:
            page_values = ", ".join(str(page) for page in citation_pages)
            citation_page_line = (
                f"صفحات الدليل المتاحة للاستشهاد بهذا المصدر: {page_values}\n"
            )
        domain_name = str(metadata.get("domain") or "")
        madhhab = str(metadata.get("madhhab") or "")

        raw_hierarchy = metadata.get("hierarchy", "")
        if isinstance(raw_hierarchy, list):
            hierarchy_str = " > ".join(str(h) for h in raw_hierarchy if h)
        elif isinstance(raw_hierarchy, dict):
            hierarchy_str = " > ".join(str(v) for v in raw_hierarchy.values() if v)
        else:
            hierarchy_str = str(raw_hierarchy or "")

        source_type = str(metadata.get("source_type") or "book").strip().lower()
        source_block = ""
        if source_type in ("fatwa", "article"):
            type_label = "فتوى خارجية موثقة" if source_type == "fatwa" else "مقال دعوي موثق"
            source_name = (
                metadata.get("source_label")
                or metadata.get("source")
                or metadata.get("author")
                or ""
            )
            source_date = metadata.get("date") or ""
            source_url = metadata.get("source_url") or metadata.get("url") or ""
            tags = metadata.get("tags") or []
            source_block = f"نوع المصدر: {type_label}"
            if source_name:
                source_block += f" | الجهة/الموقع: {source_name}"
            if source_date:
                source_block += f" | التاريخ: {source_date}"
            if tags:
                source_block += f" | الوسوم: {', '.join(str(t) for t in tags if t)}"
            source_block += "\n"
            if source_url:
                source_block += f"الرابط: {source_url}\n"

        context_parts.append(
            f"--- المصدر {i} ---\n"
            f"القسم: {domain_name} | المذهب: {madhhab}"
            + (f" | التوثيق/الباب: {hierarchy_str}" if hierarchy_str else "")
            + "\n"
            + source_block
            + f"الكتاب: {book_title} | المؤلف: {author}\n"
            f"الجزء: {part} | الصفحة: {page_id}{page_range}\n"
            + citation_page_line
            + f"النص:\n{parent.content}\n"
        )

    return "\n".join(context_parts)


MODE_INSTRUCTIONS = {
    # 1. طالب العلم (الموسّع / الأصلي) - يترك فارغاً لأنه يستند إلى prompt المجال الأصلي المصمم للتأصيل والمقارنة بين المذاهب
    "student": "",
    # 2. طالب العلم (الموجز)
    "student_concise": (
        "\n\n[تعليمات صارمة لأسلوب الإجابة: طالب علم - موجز]\n"
        "• التزم بالصياغة العلمية الشرعية الرصينة والدقيقة واستخدام المصطلحات الشرعية المعتمدة مع توثيق المصادر.\n"
        "• اذكر تحرير المسألة مباشرة والقول الراجح والدليل الأساسي فقط.\n"
        "• يُمنع تماماً الاسترسال في استعراض المذاهب المختلفة أو الآراء الضعيفة أو الهوامش الفقهية الجانبية.\n"
        "• احرص على أن تكون الإجابة مركزة ومحررة علمياً دون إيجاز مخل."
    ),
    # 3. الشرح العامي الميسّر (لعموم الناس)
    "simple": (
        "\n\n[تعليمات صارمة لأسلوب الإجابة: الشرح العامي الميسّر]\n"
        "• أجب بلغة عربية ميسرة وواضحة ومباشرة يفهمها عموم الناس وغير المتخصصين في العلوم الشرعية.\n"
        "• اشرح الحكم أو الجواب الشرعي بأسلوب سلس وممتع مع بيان السبب والحكمة بشكل مبسط واستعمل الأمثلة للتوضيح إذا أردت.\n"
        "• تجنّب كلياً ذكر خلافات المذاهب أو استخدام المصطلحات الفقهية المعقدة دون توضيحها."
    ),
    # 4. الإجابة المتوازنة الكافية (الرد السريع المباشر - Default)
    "summary": (
        "\n\n[تعليمات صارمة لأسلوب الإجابة: الإجابة الكافية المباشرة]\n"
        "• قدّم إجابة متوازنة، وافية، وكافية تجيب عن سؤال السائل بشكل مباشر ومستوفٍ دون تفصيل مذهبي مطول.\n"
        "• اذكر الحكم الشرعي والسبب الأساسي بالقول الراجح كفقرة متماسكة وطبيعية (كإجابة عالم شرعي شفاهية مباشرة للسائل).\n"
        "• لا تجعل الإجابة نقاطاً تلخيصية جافة، ولا تدخل في تفاصيل المذاهب والاستطرادات الجانبية."
    ),
}


def build_prompt(
    query: str,
    domain: str,
    parents: List[RetrievedParent],
    response_mode: str = "student",
) -> str:
    """
    Retrieves the system prompt template and injects context, query, and response_mode instructions.

    - For 'student' mode: loads domain-specific prompt template (e.g. Fiqh madhhab comparison).
    - For other modes ('student_concise', 'simple', 'summary'): uses BASE_PROMPT_INSTRUCTION
      directly with the mode directive to prevent domain-prompt conflicts.

    Args:
        query: The user's question.
        domain: The domain (e.g., 'فقه', 'السيرة') to load the correct prompt template (for 'student' mode).
        parents: The retrieved documents to be formatted as context.
        response_mode: 'student', 'student_concise', 'simple', or 'summary'.

    Returns:
        The final formatted prompt string ready to be sent to the LLM.
    """
    # 1. Format the retrieved parents into a string
    if not parents:
        # If there are no parents, this is likely a meta-query that bypassed retrieval.
        from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.models import (
            DOMAIN_BOOKS,
            DOMAIN_AUTHORS,
        )

        meta_context = (
            "أنت مساعد ذكي ومتخصص في العلوم الشرعية اسمك (زاد). "
            "معلومات عن المشروع:\n"
            "- تم تطوير زاد ضمن مشروع تخرج بواسطة أربعة مهندسين:\n"
            "  • أحمد أحمد أبوريدة (AI Engineer)\n"
            "  • عبدالرحمن صلاح (AI Engineer)\n"
            "  • محمود عبدالمقصود (Backend Engineer)\n"
            "  • محمد مصطفى قنديل (Flutter Engineer)\n\n"
            "منهجية العمل وطريقة الرد (كيفية الإجابة على الأسئلة):\n"
            "- يعتمد (زاد) على تقنية البحث المعزز بالتوليد (RAG) للوصول إلى أدق النصوص الشرعية والفقهية من أمهات الكتب.\n"
            "- لا يفتي زاد من تلقاء نفسه ولا يعتمد على التوليد العشوائي (Hallucination)، بل يقوم أولاً بالبحث في قاعدة بيانات ضخمة وموثوقة، ثم يصيغ الإجابة بناءً على النصوص المستخرجة فقط.\n"
            "- يتم توثيق كل معلومة يذكرها زاد بالمصادر الدقيقة (اسم الكتاب، المؤلف، والمجلد) لضمان الموثوقية التامة للمستخدم.\n\n"
            "مهمتك هي مساعدة المستخدمين في الوصول للمعلومات الشرعية الموثوقة، والإجابة عن أسئلتهم حول كيفية عملك بناءً على المنهجية المذكورة أعلاه. "
            "هذا هو فهرس المكتبة المتاحة لديك حالياً في قاعدة البيانات:\n\n"
        )
        for dom, books in DOMAIN_BOOKS.items():
            meta_context += f"### {dom}:\n"
            meta_context += f"- الكتب: {', '.join(books)}\n"
            if dom in DOMAIN_AUTHORS:
                meta_context += f"- المؤلفون: {', '.join(DOMAIN_AUTHORS[dom])}\n"
            meta_context += "\n"

        full_context = meta_context
    else:
        full_context = build_context_string(parents)

    # 2. Select prompt template based on response_mode
    if response_mode == "student":
        system_prompt_template = get_prompt_for_domain(domain)
    else:
        from services.ai_rag_engine.app.pipeline.generation.prompts.base import (
            CONCISE_BASE_PROMPT_INSTRUCTION,
        )

        system_prompt_template = CONCISE_BASE_PROMPT_INSTRUCTION

    # 3. Add response mode directive
    mode_directive = MODE_INSTRUCTIONS.get(response_mode, MODE_INSTRUCTIONS["student"])
    full_prompt_template = system_prompt_template + mode_directive
    full_prompt_template += (
        "\n\n[تعليمات ربط الفقرات بمصادرها — صيغة داخلية]\n"
        "اكتب الإجابة بفقرات طبيعية كما يقتضي السؤال. لا تضع أرقام استشهاد ظاهرة "
        "مثل [1] أو [1:17] داخل النص، ولا تكتب قائمة مصادر من عندك.\n"
        "بعد كل فقرة علمية، أضف علامة داخلية واحدة بهذا الشكل:\n"
        "[[cite:رقم_المصدر@صفحة,صفحة;رقم_مصدر_آخر@صفحة]]\n"
        "مثال: [[cite:1@17,18;3@42]]. هذه العلامة metadata للواجهة وسيحذفها النظام "
        "قبل عرض النص. اجمع فيها كل chunks والصفحات التي تسند الفقرة، ولا تكرر "
        "المصدر/الصفحة داخل العلامة. استخدم أرقام المصادر المعروضة في السياق فقط، "
        "واختر الصفحات من «صفحات الدليل المتاحة للاستشهاد» لذلك المصدر فقط. "
        "لا تخمّن صفحة ولا تنشئ مصدرًا أو رابطًا. إذا لم تتوفر صفحات للمصدر، "
        "اكتب رقمه دون @صفحة داخل العلامة. افصل الفقرات بسطر فارغ، وضع العلامة "
        "في نهاية الفقرة نفسها. اجعل كل عنوان Markdown في سطر مستقل، ولا تكرر نص "
        "العنوان الرئيسي داخل العنوان الفرعي التالي له. لا تعرض أي شرح أو JSON "
        "إضافي خارج الإجابة."
    )

    # Window-style context compatibility: the same base/domain prompt is kept,
    # with a small addendum explaining that one source may contain multiple
    # pages and that each cited page must be one of the source's allowed pages.
    is_window_context = any(
        str(((getattr(p, "metadata", None) or {}).get("retrieval_mode") or "")).strip().lower()
        in ("child_windows", "hosted_passages")
        or str(((getattr(p, "metadata", None) or {}).get("engine") or "")).strip().lower()
        in ("turath_child_windows", "hosted_corpus")
        for p in (parents or [])
    )
    if is_window_context:
        full_prompt_template += (
            "\n\n[تعليمات توافق مسار النوافذ النصية — windows]\n"
            "- قد يحتوي المصدر الواحد على نص من عدة صفحات متجاورة من الباب نفسه، "
            "وأرقام الصفحات قد تظهر داخل النص بعلامات مثل [ص: 245] أو تكون مدرجة "
            "في قائمة الصفحات المتاحة للاستشهاد.\n"
            "- عند الاستشهاد، اختر الصفحة أو الصفحات التي ورد فيها النص المقتبس فعلًا "
            "من «صفحات الدليل المتاحة للاستشهاد بهذا المصدر» فقط، ويمكن الجمع بين أكثر "
            "من صفحة لنفس المصدر في العلامة الداخلية نفسها مثل [[cite:1@245,246]].\n"
            "- لا تعتبر تعدد الصفحات داخل المصدر الواحد مصادر جديدة، ولا تستشهد بصفحة "
            "غير مدرجة في قائمة الصفحات المتاحة لذلك المصدر.\n"
        )

    # 4. Inject context and query into the template
    return full_prompt_template.format(context=full_context, query=query)
