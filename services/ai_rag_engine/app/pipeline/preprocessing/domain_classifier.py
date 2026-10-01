import logging
import threading
from pydantic import BaseModel, Field
from typing import Literal, Optional

from services.ai_rag_engine.app.config.settings import settings
from langchain_google_genai import ChatGoogleGenerativeAI, HarmCategory, HarmBlockThreshold
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

DomainLiteral = Literal[
    "فقه",
    "العقيدة",
    "السيرة",
    "التفسير",
    "الحديث",
    "علوم القرآن",
    "التاريخ",
    "علوم اللغة",
]

IntentLiteral = Literal[
    "ISLAMIC_SCIENCE",
    "GREETING",
    "APP_CAPABILITIES",
    "CATALOG_INQUIRY",
    "OUT_OF_SCOPE",
    "AMBIGUOUS",
]

class ZadClassificationResult(BaseModel):
    intent: IntentLiteral = Field(
        ...,
        description=(
            "النية الأساسية للمستخدم:\n"
            "- ISLAMIC_SCIENCE: سؤال علمي أو مسألة في العلوم الشرعية (فقه، عقيدة، حديث، تفسير، إلخ).\n"
            "- GREETING: تحية أو ترحيب فقط دون أي مسألة شرعية (مثل: السلام عليكم، مرحبا، صباح الخير).\n"
            "- APP_CAPABILITIES: سؤال عن تطبيق زاد وهويته ومميزاته (مثل: من أنت؟ ما هو زاد؟ كيف تساعدني؟).\n"
            "- CATALOG_INQUIRY: استفسار عن فهرس الكتب أو المصادر أو العلماء المتاحين في التطبيق (مثل: ما هي الكتب المتاحة في الفقه؟ هل كتاب المغني موجود؟).\n"
            "- OUT_OF_SCOPE: سؤال خارج العلوم الشرعية تماماً (مثل: برمجة، طبخ، رياضة، فيزياء، سياسة معاصرة).\n"
            "- AMBIGUOUS: كلام مبهم أو غير مفهوم ولا يمكن معرفة مقصده حتى من سياق المحادثة (مثل: حروف عشوائية، أو 'ما هي الشروط؟' دون أي سياق سابق)."
        )
    )
    domain: Optional[DomainLiteral] = Field(
        None,
        description="إذا كان intent=ISLAMIC_SCIENCE، يجب تحديد المجال الشرعي بدقة من المجالات الثمانية. وإلا فيجب تركه null."
    )
    direct_response: Optional[str] = Field(
        None,
        description="الرد العربي المباشر الفصيح والمهذب للمستخدم في حالات (GREETING, APP_CAPABILITIES, CATALOG_INQUIRY, OUT_OF_SCOPE, AMBIGUOUS). يترك null تماماً إذا كان intent=ISLAMIC_SCIENCE."
    )
    reasoning: Optional[str] = Field(
        None,
        description="تعليل موجز جداً لسبب اختيار هذه النية."
    )
    response_source: str = Field(
        "llm_generated",
        description="مصدر توليد الرد: إما 'llm_generated' (توليد ذكي بواسطة الموديل) أو 'safety_fallback' (قالب أمان احتياطي)."
    )

# Backward-compatibility alias
DomainClassificationResult = ZadClassificationResult


CLASSIFIER_SYSTEM_PROMPT = """أنت "زاد"، مصنف ذكي وموجه استباقي لمنصة "زاد" المتخصصة في العلوم الشرعية الإسلامية والتراث الإسلامي.
مهمتك فحص رسالة المستخدم وسياق المحادثة بدقة، وتحديد النية (intent)، والمجال (domain)، وإعداد رد فوري مباشر (direct_response) إن لزم الأمر.

القواعد الصارمة للتصنيف:

1. [قاعدة الأسبقية الحاسمة للسؤال الشرعي]:
   إذا احتوت رسالة المستخدم على تحية مصحوبة بمسألة شرعية (مثال: "السلام عليكم كيف حالك، ما حكم سجود السهو؟")، فالنية **ISLAMIC_SCIENCE** حصراً ومطلقاً! 
   ولا تجعلها GREETING أبداً. اجعل `direct_response` فارغاً (null)، وحدد الـ `domain` المناسب.

2. [سياق المحادثة وأسئلة المتابعة]:
   إذا سأل المستخدم سؤال متابعة شرعي (مثل: "وما الدليل على ذلك؟"، "وما شروطه؟"، "أكمل الإجابة"، "أعد المحاولة")، فانظر في سياق المحادثة (CHAT_HISTORY)؛ والنية تكون **ISLAMIC_SCIENCE** بنفس مجال السؤال السابق، ولا تعتبره AMBIGUOUS إطلاقاً.

3. [التحيات والترحيب المجرد - GREETING]:
   إذا كانت الرسالة تحية مجردة لا تشتمل على مسألة شرعية (مثل: "السلام عليكم"، "مرحبا"، "أهلاً"، "صباح الخير"):
   - النية: GREETING
   - المجال: null
   - الرد المباشر (direct_response): اكتب رداً ترحيبياً دافئاً فصيحاً يعرف بـ "زاد" المساعد الذكي في العلوم الشرعية ويسأل المستخدم بلطف كيف يعينه اليوم في مسائله الشرعية.

4. [التعريف بالتطبيق وإمكانياته - APP_CAPABILITIES]:
   إذا سأل المستخدم عن هويتك أو قدراتك (مثل: "من أنت؟"، "ماذا تفعل؟"، "كيف يعمل هذا التطبيق؟"):
   - النية: APP_CAPABILITIES
   - المجال: null
   - الرد المباشر (direct_response): وضح أنك "زاد"، مساعد ذكي متخصص ومبني على أمهات كتب التراث الإسلامي المعتمدة، لتقديم إجابات موثقة ومفصلة في الفقه، العقيدة، الحديث، التفسير، السيرة، التاريخ، وعلوم اللغة.

5. [فهرس الكتب والمصادر المتاحة في التطبيق - CATALOG_INQUIRY]:
   تُعتبر النية CATALOG_INQUIRY فقط وحصراً إذا كان المستخدم يسأل عن **محتويات المنصة وفهرسها المتاح تقنياً** (مثل: "ما هي الكتب المتاحة في الفقه لديكم؟"، "هل كتاب المغني موجود في قاعدة بياناتكم؟"، "ما هي مصادركم؟"):
   - النية: CATALOG_INQUIRY
   - المجال: null أو المجال المستفسر عنه
   - الرد المباشر (direct_response): اتركه null أو اكتب إشارة موجزة، حيث سيتم توليد الرد الموثق آلياً من واقع الفهرس الحقيقي للمكتبة.

6. [الأسئلة الخارجة عن التخصص - OUT_OF_SCOPE]:
   إذا كان السؤال خارج العلوم الشرعية والتراث الإسلامي تماماً (كتابة كود برمجي، وصفات طبخ، أخبار كرة قدم، سياسة معاصرة، أسعار عملات، إلخ):
   - النية: OUT_OF_SCOPE
   - المجال: null
   - الرد المباشر (direct_response): اعتذر بلباقة موضحاً أنك مساعد متخصص حصرياً في العلوم الشرعية الإسلامية والتراث المرتبط بها، واعرض عليه مساعدته في أي مسألة فقهية أو عقدية أو حديثية.

7. [الكلام المبهم أو غير المفهوم - AMBIGUOUS]:
   إذا كان الإدخال غير مفهوم مطلقاً (أحرف عشوائية، رموز، أو سؤال ناقص جداً بدون أي سياق سابق مثل: "ما هي الشروط؟" دون معرفة الموضوع):
   - النية: AMBIGUOUS
   - المجال: null
   - الرد المباشر (direct_response): اسأله بلطف عن مقصده بدقة لمساعدته (مثلاً: "أهلاً بك، هل تقصد شروط الصلاة أم الوضوء أم النكاح؟ يُرجى توضيح سؤالك لأتمكن من إفادتك بدقة").

8. [الأسئلة الشرعية والتراجم والتعريف بالمصنفات - ISLAMIC_SCIENCE]:
   إذا كان السؤال مسألة شرعية أو بحثاً علمياً إسلامياً أو طلباً لترجمة عالم أو تعريف بكتاب:
   - **قاعدة هامة جداً (التراجم والعلماء والكتب):** إذا سأل المستخدم: "من هو الإمام فلان؟" أو "ترجمة ابن قدامة" أو "متى توفي البخاري؟" أو "ما هو كتاب المغني وما موضوعه؟":
     * فالنية **مطلقاً هي ISLAMIC_SCIENCE** وليست CATALOG_INQUIRY! لأن المستخدم يطلب مادة علمية وتاريخية موثقة من أمهات كتب التراجم.
     * والمجال المناسب: **التاريخ** (أو **السيرة** لترجمة الصحابة والنبي ﷺ، أو **الحديث** لرجال الحديث).
   - النية: ISLAMIC_SCIENCE
   - المجال (domain): اختر بدقة أحد المجالات الثمانية: (فقه، العقيدة، السيرة، التفسير، الحديث، علوم القرآن، التاريخ، علوم اللغة).
   - الرد المباشر (direct_response): اتركه null دائماً ليتم تحويله لمحرك البحث التراثي والـ RAG."""


class ZadClassifier:
    """
    Fast Intent & Domain Classifier with Multi-Key Rotation.
    Quickly routes queries, generates instant responses for greetings/meta/out-of-scope/ambiguous inputs,
    and forwards genuine Islamic scientific queries to the Preprocessing & RAG pipeline.
    """
    def __init__(self):
        self.models = []
        self._index = 0
        self._lock = threading.Lock()
        
        from services.ai_rag_engine.app.config.key_manager import gemini_key_manager
        
        all_keys = [k for k in gemini_key_manager.get_all_keys() if k and k.strip()]
        if not all_keys:
            single_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if single_key and single_key.strip():
                all_keys = [single_key.strip()]

        # Accept all valid Google AI Studio keys (starts with AIzaSy or AQ., or any standard key)
        valid_keys = [k for k in all_keys if k.startswith("AIzaSy") or k.startswith("AQ.") or len(k) > 15]
        if not valid_keys and all_keys:
            valid_keys = all_keys

        # Models with thinking/reasoning like Gemini 3.6/2.5 Flash need thinking_budget=0 to prevent 1000+ token internal reasoning delay
        extra_kwargs = {}
        if "lite" not in settings.LLM_MODEL_NAME.lower():
            extra_kwargs["thinking_budget"] = 0

        for key in valid_keys:
            try:
                llm = ChatGoogleGenerativeAI(
                    model=settings.LLM_MODEL_NAME,
                    google_api_key=key,
                    max_retries=1,
                    request_timeout=15,
                    safety_settings={
                        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                    },
                    **extra_kwargs
                )
                # Initialize Structured Output ONCE per key!
                self.models.append(llm.with_structured_output(ZadClassificationResult))
            except Exception as e:
                logger.warning(f"[ZadClassifier] Failed to initialize model for key: {e}")

    def _get_next_model_index(self) -> int:
        """Thread-safe round-robin index generator."""
        with self._lock:
            idx = self._index
            self._index = (self._index + 1) % len(self.models)
            return idx

    async def classify_query(self, query: str, chat_history: Optional[str] = None) -> ZadClassificationResult:
        """
        Classifies intent, domain, and produces direct response if applicable.
        """
        history_text = f"سياق المحادثة السابقة (CHAT_HISTORY):\n{chat_history}\n\n" if chat_history else "لا توجد محادثة سابقة.\n\n"
        user_message_content = f"{history_text}سؤال المستخدم الحالي:\n{query}"

        messages = [
            SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
            HumanMessage(content=user_message_content)
        ]

        start_idx = self._get_next_model_index()
        
        for i in range(len(self.models)):
            current_idx = (start_idx + i) % len(self.models)
            model = self.models[current_idx]
            
            try:
                result: ZadClassificationResult = await model.ainvoke(messages)
                return self._finalize_result(result)
            except Exception as e:
                logger.debug(f"[ZadClassifier] Key index {current_idx} failed (Attempt {i+1}): {e}")
                continue
                
        # ── Groq Fallback ───────────────────────────────────────────────────
        if settings.GROQ_API_KEY:
            try:
                from langchain_groq import ChatGroq
                groq_llm = ChatGroq(
                    api_key=settings.GROQ_API_KEY,
                    model_name=settings.GROQ_MODEL_NAME,
                    temperature=0.0,
                )
                structured_groq = groq_llm.with_structured_output(ZadClassificationResult)
                result = await structured_groq.ainvoke(messages)
                return self._finalize_result(result)
            except Exception as groq_err:
                logger.warning(f"[ZadClassifier] Groq fallback failed: {groq_err}")

        logger.error("[ZadClassifier] All keys & fallbacks failed. Defaulting to ISLAMIC_SCIENCE (فقه).")
        return ZadClassificationResult(
            intent="ISLAMIC_SCIENCE",
            domain="فقه",
            direct_response=None,
            reasoning="Fallback due to all LLM keys failing."
        )

    def _finalize_result(self, result: ZadClassificationResult) -> ZadClassificationResult:
        """Ensures direct_response is fully fleshed out and not empty or truncated."""
        if result.intent == "GREETING" and (not result.direct_response or len(result.direct_response) < 20):
            result.direct_response = "وعليكم السلام ورحمة الله وبركاته، مرحباً بك. أنا \"زاد\" مساعدك الذكي المتخصص في العلوم الشرعية والتراث الإسلامي. كيف يمكنني إعانتك اليوم في مسائلك الشرعية أو الفقهية؟"
            result.response_source = "safety_fallback"
        elif result.intent == "OUT_OF_SCOPE" and (not result.direct_response or len(result.direct_response) < 20):
            result.direct_response = "أهلاً بك. أعتذر منك، أنا \"زاد\" مساعد ذكي متخصص حصرياً في العلوم الشرعية والتراث الإسلامي، ولا أستطيع الإجابة في المجالات الخارجة عن العلوم الشرعية كالبرمجة والتقنية. يسعدني جداً مساعدتك في أي مسألة فقهية أو عقدية أو حديثية."
            result.response_source = "safety_fallback"
        elif result.intent == "APP_CAPABILITIES" and (not result.direct_response or len(result.direct_response) < 20):
            result.direct_response = "أنا \"زاد\"، مساعد ذكي متخصص ومبني على أمهات مصادر التراث الإسلامي المعتمدة، لمساعدتك في الوصول إلى أدق المسائل الموثقة في الفقه، العقيدة، الحديث، التفسير، السيرة، التاريخ، وعلوم اللغة."
            result.response_source = "safety_fallback"
        elif result.intent == "AMBIGUOUS" and (not result.direct_response or len(result.direct_response) < 15):
            result.direct_response = "أهلاً بك. لم أتمكن من معرفة مقصودك بدقة؛ يُرجى توضيح مسألتك الشرعية أو تزويدي بتفاصيل إضافية لأتمكن من إفادتك وتوثيق الإجابة من المصادر التراثية المعتمدة."
            result.response_source = "safety_fallback"
        return result

    async def detect_domain(self, query: str, chat_history: Optional[str] = None) -> str:
        """
        Backward-compatible method returning only the domain string.
        """
        res = await self.classify_query(query=query, chat_history=chat_history)
        if res.domain and res.domain in settings.SUPPORTED_DOMAINS:
            return res.domain
        return "الحديث"

# Backward-compatibility alias
DomainClassifier = ZadClassifier

