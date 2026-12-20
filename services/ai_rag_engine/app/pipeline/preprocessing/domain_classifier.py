import hashlib
import logging
import os
import threading
from collections import OrderedDict
from pydantic import BaseModel, Field
from typing import Any, Literal, Optional

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.config.key_manager import (
    UserApiKeyError,
    call_gemini_with_fallbacks,
    classify_user_key_exception,
    gemini_key_manager,
    get_gemini_candidate_models,
    get_gemini_extra_kwargs,
    invoke_sync_with_timeout,
    is_model_not_found_error,
    is_transient_gemini_error,
    is_using_user_keys,
    is_vertex_express_key,
    redact_api_keys,
)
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
    search_query: Optional[str] = Field(
        None,
        description=(
            "إذا كان intent=ISLAMIC_SCIENCE، اكتب صيغة البحث التراثية المحسنة بالفصحى المعيارية (Standalone MSA Search Query) "
            "الخالية من الكلمات الزائدة، المناسبة لمحركات البحث الدلالي في أمهات كتب التراث (مثال: 'شروط الصلاة وأركانها')."
        )
    )
    has_filters: bool = Field(
        False,
        description=(
            "True حصراً إذا ذكر المستخدم صراحة في سؤاله اسم كتاب تراثي معين (مثل: عمدة الفقه، الروض المربع) "
            "أو اسم مؤلف/عالم بعينه (مثل: ابن قدامة، البهوتي، النووي) أو مذهب فقهي محدد (مثل: حنبلي، شافعي). "
            "False إذا كان السؤال عاماً بلا أي تقييد لكتاب أو مؤلف أو مذهب."
        )
    )
    raw_book_mention: Optional[str] = Field(
        None,
        description="اسم الكتاب كما ورد في السؤال إن وجد (مثل: 'عمدة الفقه' أو 'الروض المربع')."
    )
    raw_author_mention: Optional[str] = Field(
        None,
        description="اسم المؤلف أو العالم كما ورد في السؤال إن وجد (مثل: 'ابن قدامة' أو 'ابن تيمية')."
    )
    raw_madhhab_mention: Optional[str] = Field(
        None,
        description="اسم المذهب الفقهي إن وجد (حنبلي، شافعي، مالكي، حنفي)."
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


CLASSIFIER_SYSTEM_PROMPT = """أنت "زاد"، مصنف النوايا الذكي والموجه الاستباقي لمنصة "زاد" المتخصصة في العلوم الشرعية الإسلامية والتراث الإسلامي.
مهمتك فحص رسالة المستخدم وسياق المحادثة بدقة، وتحديد النية (intent)، والمجال (domain)، وصياغة استعلام البحث (search_query)، واكتشاف الفلاتر الصريحة (has_filters)، وإعداد رد فوري مباشر (direct_response) إن لزم الأمر.

القواعد الصارمة للتصنيف وصياغة الاستعلام:

1. [قاعدة الأسبقية الحاسمة للسؤال الشرعي وصياغة البحث]:
   إذا احتوت رسالة المستخدم على مسألة شرعية (حتى لو معها تحية)، فالنية **ISLAMIC_SCIENCE** حصراً ومطلقاً! 
   - حدد الـ `domain` المناسب بدقة من المجالات الثمانية (فقه، العقيدة، السيرة، التفسير، الحديث، علوم القرآن، التاريخ، علوم اللغة).
   - اكتب في `search_query` صياغة بحث تراثية فصيحة ومستقلة وموجزة ومجردة من عبارات الخطاب العامية (مثال: إذا قال "ما هي شروط الصلاة في كتاب عمدة الفقه؟" اجعل search_query: "شروط الصلاة وأركانها في الفقه").
   - افحص وجود الفلاتر الصريحة بدقة:
     * إذا ذكر المستخدم كتاباً معيناً (مثل: عمدة الفقه، المغني، الروض المربع، صحيح البخاري): اجعل `has_filters = true` وضع اسم الكتاب في `raw_book_mention`.
     * إذا ذكر مؤلفاً أو عالماً معيناً (مثل: ابن قدامة، ابن تيمية، الشافعي): اجعل `has_filters = true` وضع الاسم في `raw_author_mention`.
     * إذا ذكر مذهباً معيناً (مثل: عند الحنابلة، في المذهب الشافعي): اجعل `has_filters = true` وضع المذهب في `raw_madhhab_mention`.
     * إذا كان السؤال عاماً تماماً (مثل: "ما حكم صلاة الكسوف؟" أو "ما هي أركان الإيمان؟"): اجعل `has_filters = false` وجميع حقول raw_* فارغة (null).

2. [سياق المحادثة وأسئلة المتابعة]:
   إذا سأل المستخدم سؤال متابعة شرعي (مثل: "وما الدليل على ذلك؟"، "وما شروطه؟"، "أكمل الإجابة"، "أعد المحاولة")، فانظر في سياق المحادثة (CHAT_HISTORY)؛ والنية تكون **ISLAMIC_SCIENCE** بنفس مجال السؤال السابق، واصنع search_query يعبر عن المسألة المكتملة، ولا تعتبره AMBIGUOUS إطلاقاً.

3. [التحيات والترحيب المجرد - GREETING]:
   إذا كانت الرسالة تحية مجردة لا تشتمل على مسألة شرعية (مثل: "السلام عليكم"، "مرحبا"، "أهلاً"):
   - النية: GREETING | المجال: null | has_filters: false
   - الرد المباشر (direct_response): اكتب رداً ترحيبياً دافئاً فصيحاً يعرف بـ "زاد" المساعد الذكي في العلوم الشرعية ويسأل المستخدم بلطف كيف يعينه اليوم في مسائله الشرعية.

4. [التعريف بالتطبيق وإمكانياته - APP_CAPABILITIES]:
   إذا سأل المستخدم عن هويتك أو قدراتك (مثل: "من أنت؟"، "ماذا تفعل؟"):
   - النية: APP_CAPABILITIES | المجال: null | has_filters: false
   - الرد المباشر (direct_response): وضح أنك "زاد"، مساعد ذكي متخصص ومبني على أمهات كتب التراث الإسلامي المعتمدة، لتقديم إجابات موثقة ومفصلة في الفقه، العقيدة، الحديث، التفسير، السيرة، التاريخ، وعلوم اللغة.

5. [فهرس الكتب والمصادر المتاحة في التطبيق - CATALOG_INQUIRY]:
   تُعتبر النية CATALOG_INQUIRY فقط وحصراً إذا كان المستخدم يسأل عن **محتويات المنصة وفهرسها المتاح تقنياً** (مثل: "ما هي الكتب المتاحة في الفقه لديكم؟"، "هل كتاب المغني موجود في قاعدة بياناتكم؟"):
   - النية: CATALOG_INQUIRY | has_filters: false
   - الرد المباشر (direct_response): اتركه null، حيث سيتم توليد الرد الموثق آلياً من واقع الفهرس الحقيقي للمكتبة.

6. [الأسئلة الخارجة عن التخصص - OUT_OF_SCOPE]:
   إذا كان السؤال خارج العلوم الشرعية والتراث الإسلامي تماماً (برمجة، طبخ، رياضة، سياسة معاصرة، أسعار عملات):
   - النية: OUT_OF_SCOPE | المجال: null | has_filters: false
   - الرد المباشر (direct_response): اعتذر بلباقة موضحاً أنك مساعد متخصص حصرياً في العلوم الشرعية الإسلامية والتراث المرتبط بها.

7. [الكلام المبهم أو غير المفهوم - AMBIGUOUS]:
   إذا كان الإدخال غير مفهوم مطلقاً (أحرف عشوائية، رموز، أو سؤال ناقص جداً بدون أي سياق سابق):
   - النية: AMBIGUOUS | المجال: null | has_filters: false
   - الرد المباشر (direct_response): اسأله بلطف عن مقصده بدقة لمساعدته."""


class ZadIntentClassifier:
    """
    Fast Intent & Domain Classifier with Multi-Key Rotation.
    Quickly routes queries, generates instant responses for greetings/meta/out-of-scope/ambiguous inputs,
    rewrites the search query, detects explicit book/author filters,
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

        for key in valid_keys:
            try:
                llm = ChatGoogleGenerativeAI(
                    model=settings.LLM_MODEL_NAME,
                    google_api_key=key,
                    max_retries=0,
                    request_timeout=20,
                    safety_settings={
                        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                    },
                    **get_gemini_extra_kwargs(key, settings.LLM_MODEL_NAME),
                )
                # Initialize Structured Output ONCE per key!
                self.models.append(llm.with_structured_output(ZadClassificationResult))
            except Exception as e:
                logger.warning(f"[ZadClassifier] Failed to initialize model for key: {redact_api_keys(e)}")

    def _get_next_model_index(self) -> int:
        """Thread-safe round-robin index generator."""
        with self._lock:
            idx = self._index
            self._index = (self._index + 1) % len(self.models)
            return idx

    _user_models_cache: "OrderedDict[str, Any]" = OrderedDict()
    _user_cache_lock = threading.Lock()
    _USER_CACHE_MAX = 64

    def _get_user_structured_model(
        self,
        api_key: str,
        force_vertex: Optional[bool] = None,
        model_name: Optional[str] = None,
    ) -> Any:
        use_vertex = is_vertex_express_key(api_key) if force_vertex is None else force_vertex
        target_model = (
            model_name
            or getattr(self, "actual_model_name", None)
            or getattr(self, "model_name", None)
            or settings.LLM_MODEL_NAME
        )
        key_hash = hashlib.sha256(
            f"{int(use_vertex)}:{target_model}:{api_key}".encode("utf-8")
        ).hexdigest()
        with self._user_cache_lock:
            cached = self._user_models_cache.get(key_hash)
            if cached is not None:
                self._user_models_cache.move_to_end(key_hash)
                return cached

        extra_kwargs = get_gemini_extra_kwargs(
            api_key,
            target_model,
            force_vertex=use_vertex,
        )

        llm = ChatGoogleGenerativeAI(
            model=target_model,
            google_api_key=api_key,
            max_retries=0,
            request_timeout=20,
            safety_settings={
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            },
            temperature=0.0,
            **extra_kwargs,
        ).with_structured_output(ZadClassificationResult)

        with self._user_cache_lock:
            self._user_models_cache[key_hash] = llm
            self._user_models_cache.move_to_end(key_hash)
            while len(self._user_models_cache) > self._USER_CACHE_MAX:
                self._user_models_cache.popitem(last=False)
        return llm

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

        if is_using_user_keys():
            user_keys = gemini_key_manager.get_all_keys()
            if not user_keys:
                raise UserApiKeyError(*classify_user_key_exception(None))

            last_exc: Optional[Exception] = None
            for i, key in enumerate(user_keys):
                try:
                    result: ZadClassificationResult = await call_gemini_with_fallbacks(
                        lambda bk, model_name, k=key: self._get_user_structured_model(
                            k,
                            force_vertex=bool(bk.get("vertexai")) if "vertexai" in bk else None,
                            model_name=model_name,
                        ),
                        lambda model: invoke_sync_with_timeout(model.invoke, messages, timeout=22.0),
                        key,
                    )
                    return self._finalize_result(result)
                except Exception as e:
                    last_exc = e
                    logger.warning(
                        f"[ZadClassifier] User key attempt #{i+1} failed: {redact_api_keys(e)[:220]}"
                    )
                    continue

            status_code, err_msg = classify_user_key_exception(last_exc)
            logger.warning(f"[ZadClassifier] All user Gemini keys failed (HTTP {status_code}).")
            raise UserApiKeyError(status_code, err_msg)

        if self.models:
            start_idx = self._get_next_model_index()
            transient_failures = 0

            for i in range(len(self.models)):
                current_idx = (start_idx + i) % len(self.models)
                model = self.models[current_idx]

                try:
                    result: ZadClassificationResult = await invoke_sync_with_timeout(
                        model.invoke, messages, timeout=22.0
                    )
                    return self._finalize_result(result)
                except Exception as e:
                    logger.warning(
                        f"[ZadClassifier] Key index {current_idx} failed (Attempt {i+1}): {redact_api_keys(e)[:220]}"
                    )
                    if is_transient_gemini_error(e) or is_model_not_found_error(e):
                        transient_failures += 1
                        if transient_failures >= 2 and i + 1 < len(self.models):
                            logger.warning(
                                "[ZadClassifier] Multiple transient Gemini failures; trying backup Gemini models."
                            )
                            break
                    continue

            backup_models = get_gemini_candidate_models()[1:]
            server_keys = [k for k in gemini_key_manager.get_all_keys() if k and k.strip()]
            if backup_models and server_keys:
                backup_key = server_keys[start_idx % len(server_keys)]
                try:
                    result = await call_gemini_with_fallbacks(
                        lambda bk, model_name, k=backup_key: self._get_user_structured_model(
                            k,
                            force_vertex=bool(bk.get("vertexai")) if "vertexai" in bk else None,
                            model_name=model_name,
                        ),
                        lambda model: invoke_sync_with_timeout(model.invoke, messages, timeout=22.0),
                        backup_key,
                        models=backup_models,
                    )
                    return self._finalize_result(result)
                except Exception as backup_err:
                    logger.warning(
                        f"[ZadClassifier] Backup Gemini models failed: {redact_api_keys(backup_err)[:180]}"
                    )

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
                result = await invoke_sync_with_timeout(
                    structured_groq.invoke, messages, timeout=15.0
                )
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

# Backward-compatibility aliases
ZadClassifier = ZadIntentClassifier
DomainClassifier = ZadIntentClassifier


