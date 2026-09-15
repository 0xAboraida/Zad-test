# LLM/factory.py
def get_structured_llm(schema):
    """
    تُرجع كائن Structured LLM يعتمد على Gemini كـ Primary و Groq كـ Fallback تلقائي
    في حال حدوث 429 Rate Limit أو أي خطأ في Gemini.
    """
    primary_client = get_llm_model(ModelType.GEMINI).get_client()
    try:
        primary_structured = primary_client.with_structured_output(schema)
        fallback_client = get_llm_model(ModelType.GROQ).get_client()
        fallback_structured = fallback_client.with_structured_output(schema)
        return primary_structured.with_fallbacks([fallback_structured])
    except Exception:
        return primary_client.with_structured_output(schema)


def get_resilient_llm_client():
    """
    تُرجع LLM Client عادي مع Fallback تلقائي من Gemini إلى Groq.
    """
    primary_client = get_llm_model(ModelType.GEMINI).get_client()
    try:
        fallback_client = get_llm_model(ModelType.GROQ).get_client()
        return primary_client.with_fallbacks([fallback_client])
    except Exception:
        return primary_client




# chat.py
from services.ai_rag_engine.app.agentic_pipeline.graph import zad_graph

@router.post("/agent-ask", response_model=ChatResponse, response_model_exclude_none=True, summary="Get a chat response based on the new Agentic RAG Graph")
async def agent_chat_endpoint(request: ChatRequest):
    """
    Endpoint الجديد الذي يستخدم الـ Multi-Agent Graph (LangGraph)
    بدلاً من الـ Orchestrator القديم الخطي.
    """
    try:
        import datetime
        logger.info(f"\n{'=' * 70}")
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"🤖 [{current_time}] Received API request for /agent-ask | Session ID: {request.session_id}")

        # 1. تشغيل الـ Graph
        final_state = await zad_graph.ainvoke({
            "query": request.query,
            "session_id": str(request.session_id) if request.session_id else None,
            # لن نمرر domain هنا، لأن الـ Router Node سيكتشفه بذكاء
        })

        # 2. تحويل الـ State النهائي إلى ChatResponse format
        answer = final_state.get("final_answer")
        if not answer:
            # في حالة كان direct_response (مثل chit_chat)
            answer = final_state.get("early_response", "لم أتمكن من معالجة سؤالك.")

        # استخراج المصادر وتحويلها للـ Dictionary الذي تتوقعه الواجهة
        citations_list = final_state.get("citations", [])
        citations_dict = {}
        for c in citations_list:
            cit_data = {
                "book_title": getattr(c, "book_title", None),
                "author": getattr(c, "author", None),
                "madhhab": getattr(c, "madhhab", None),
                "part": getattr(c, "part", None),
                "page_id": getattr(c, "page_id", None),
                "hierarchy": getattr(c, "hierarchy", None),
                "source_url": getattr(c, "source_url", None),
            }
            # Remove None values to keep payload clean
            citations_dict[f"[{getattr(c, 'index', 1)}]"] = {k: v for k, v in cit_data.items() if v is not None}

        return ChatResponse(
            answer=answer,
            citations=citations_dict if citations_dict else None,
            context=None # لا نرجع السياق للواجهة لتخفيف الحجم
        )

    except Exception as e:
        logger.error(f"Error in agent-ask endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")






# settings.py
    VERBOSE_RETRIEVAL_LOGS: bool = os.getenv("VERBOSE_RETRIEVAL_LOGS", "False").lower() in (
        "true",
        "1",
        "yes",
    )