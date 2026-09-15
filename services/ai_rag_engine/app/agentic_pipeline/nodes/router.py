from typing import Optional, List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
# TODO: سنقوم باستيراد الـ LLM الفعلي الخاص بك هنا لاحقاً

from services.ai_rag_engine.app.agentic_pipeline.state import ZadAgentState, RouteType, DomainType, AgentTrace

# ─── 1. تعريف مخرجات المودل (Structured Output) ────────────────
class RouterDecision(BaseModel):
    """القرار الذي سيتخذه موظف التوجيه (LLM)."""
    
    reason: str = Field(
        ..., 
        description="اشرح خطوة بخطوة لماذا اخترت هذا المسار. هل السؤال غامض؟ هل يعتمد على ما قبله؟"
    )
    confidence: float = Field(..., description="نسبة ثقتك من 0.0 إلى 1.0 في هذا الإختيار")
    
    route: RouteType = Field(..., description="المسار الذي يجب أن يسلكه السؤال")
    domain: Optional[DomainType] = Field(None, description="مجال السؤال الشرعي (مطلوب فقط في حالة scholarly)")
    
    early_response: Optional[str] = Field(
        None, 
        description="رسالة جاهزة نرسلها للمستخدم إذا كان المسار (ambiguous, unsafe, chit_chat, out_of_domain, system_info). اتركها فارغة إذا كان scholarly."
    )
    search_queries: List[str] = Field(
        default_factory=list,
        description="إذا كان المسار scholarly، اكتب هنا الجمل المثالية للبحث في قاعدة البيانات. (قم بدمج السياق القديم إذا كان السؤال يعتمد على رسالة سابقة)."
    )

# ─── 2. دالة العقدة (Node Function) ───────────────────────────
def router_node(state: ZadAgentState) -> dict:
    """
    عقدة التوجيه (Router Node).
    تأخذ الـ State الحالي وتُرجع التحديثات التي ستُضاف إليه.
    """
    
    # 1. إعداد الـ Prompt الاحترافي
    system_prompt = """أنت موظف التوجيه الذكي في نظام "زاد" للعلوم الشرعية.
    مهمتك هي قراءة سؤال المستخدم (ومراجعة تاريخ المحادثة إذا لزم الأمر لفهم السياق)، ثم تصنيف السؤال بدقة.

    أنواع المسارات (Routes) المتاحة:
    1. scholarly: سؤال شرعي فقهي، عقدي، حديثي، إلخ.. يحتاج لبحث.
    2. system_info: أسئلة عن قدراتك، هويتك، وما هي الكتب التي تحفظها.
    3. chit_chat: التحيات والدردشة العادية (السلام عليكم، شكراً، إلخ).
    4. out_of_domain: أسئلة بعيدة تماماً عن الدين (برمجة، طب، سياسة، رياضة).
    5. unsafe: أسئلة تحتوي على شتائم، عنف، أو تطرف.
    6. ambiguous: سؤال غامض تماماً لا يمكن فهمه حتى مع قراءة تاريخ المحادثة.

    تعليمات هامة:
    - فكر بصوت عالٍ في حقل `reason`.
    - إذا كان السؤال يعتمد على كلام سابق (مثلاً: "وما دليله؟")، قم بتصنيفه `scholarly` واكتب في `search_queries` جملة واضحة (مثلاً: "دليل وجوب صلاة الجماعة").
    - إذا اخترت أي مسار غير `scholarly`، اكتب رداً لطيفاً ومناسباً باللغة العربية في `early_response`.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        # ("placeholder", "{chat_history}"), # سنقوم بتفعيل هذا لاحقاً عندما نربط الذاكرة
        ("user", "{query}")
    ])
    
    # 2. استدعاء المودل مع Fallback أوتوماتيكي لـ Groq
    from services.ai_rag_engine.app.models.LLM.factory import get_structured_llm
    llm_with_tools = get_structured_llm(RouterDecision)
    chain = prompt | llm_with_tools
    
    # Try calling the model
    try:
        decision = chain.invoke({"query": state.query})
    except Exception as e:
        # Fallback in case of model error to avoid graph crash
        print(f"[Router Node] Error calling LLM: {e}")
        decision = RouterDecision(
            reason="Fallback: Error calling LLM, defaulting to scholarly search.",
            confidence=0.5,
            route=RouteType.SCHOLARLY,
            domain=DomainType.FIQH,
            search_queries=[state.query]
        )
    
    # 3. إرجاع التحديثات (التي سيتم إضافتها فوق الـ State القديم)
    return {
        "route": decision.route,
        "domain": decision.domain,
        "early_response": decision.early_response,
        "search_queries": decision.search_queries,
        "trace": [AgentTrace(
            agent_name="Router Node", 
            decision=f"Confidence: {decision.confidence} | Reason: {decision.reason}",
            duration_seconds=0.5
        )]
    }
