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
        book_title  = str(metadata.get("book_title") or "غير معروف")
        author      = str(metadata.get("author") or "غير معروف")
        part        = str(metadata.get("part") or "")
        page_id     = str(metadata.get("page_id") or "")
        domain_name = str(metadata.get("domain") or "")
        madhhab     = str(metadata.get("madhhab") or "")
        
        raw_hierarchy = metadata.get("hierarchy", "")
        if isinstance(raw_hierarchy, list):
            hierarchy_str = " > ".join(str(h) for h in raw_hierarchy if h)
        elif isinstance(raw_hierarchy, dict):
            hierarchy_str = " > ".join(str(v) for v in raw_hierarchy.values() if v)
        else:
            hierarchy_str = str(raw_hierarchy or "")

        context_parts.append(
            f"--- المصدر {i} ---\n"
            f"القسم: {domain_name} | المذهب: {madhhab}"
            + (f" | التوثيق/الباب: {hierarchy_str}" if hierarchy_str else "") + "\n"
            f"الكتاب: {book_title} | المؤلف: {author}\n"
            f"الجزء: {part} | الصفحة: {page_id}\n"
            f"النص:\n{parent.content}\n"
        )

    return "\n".join(context_parts)


MODE_INSTRUCTIONS = {
    "simple": (
        "\n\n[أسلوب الإجابة: مبسط وواضح]\n"
        "أجب بلغة عربية سهلة ومباشرة تناسب غير المتخصص في العلوم الشرعية. "
        "ابدأ بالحكم أو الجواب الذي يطلبه السائل بوضوح، ثم وضّح السبب أو الدليل باختصار إذا كان ذلك مفيدًا لفهم الإجابة. "
        "بسّط المصطلحات الشرعية والفقهية عند الحاجة، ولا تستخدم المصطلحات المتخصصة أو التفصيلات والخلافات إلا إذا كانت ضرورية للإجابة عن السؤال."
    ),
    "summary": (
        "\n\n[أسلوب الإجابة: مختصر ومباشر]\n"
        "قدّم خلاصة الجواب بأقل قدر من الكلام دون الإخلال بالمعنى. "
        "ابدأ بالنقطة الأساسية مباشرة، واحذف المقدمات والتفصيلات التي لا يحتاجها السائل. "
        "استخدم نقاطًا مختصرة فقط عندما تساعد على تنظيم الإجابة، ولا تجعل عدد النقاط أو شكلها ثابتًا إذا لم يكن ذلك مناسبًا للسؤال."
    ),
    "student": "",  # الـ Prompt الأصلي لكل مجال (فقه، سيرة، تفسير...) مصمم بطبعه لطالب العلم (موسع وتأصيلي)
    "student_concise": (
        "\n\n[أسلوب الإجابة: تأصيلي موجز لطالب العلم]\n"
        "أجب بأسلوب علمي شرعي رصين ومحرر محتفظاً بالدقة والمصطلحات الشرعية ومصادر التوثيق، "
        "ولكن اقتصر على تحرير المسألة مباشرة وإيراد القول الراجح والدليل الأساسي باختصار، ودون استرسال في الخلافات الاستطرادية."
    )
}


def build_prompt(
    query: str,
    domain: str,
    parents: List[RetrievedParent],
    response_mode: str = "student",
) -> str:
    """
    Retrieves the domain-specific prompt template and injects context, query, and response_mode instructions.

    Args:
        query: The user's question.
        domain: The domain (e.g., 'فقه', 'السيرة') to load the correct prompt template.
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

    # 2. Get the prompt template for the specific domain
    system_prompt_template = get_prompt_for_domain(domain)

    # 3. Add response mode directive
    mode_directive = MODE_INSTRUCTIONS.get(response_mode, MODE_INSTRUCTIONS["student"])
    full_prompt_template = system_prompt_template + mode_directive

    # 4. Inject context and query into the template
    return full_prompt_template.format(context=full_context, query=query)
