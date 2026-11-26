"""
web_ui_dashboard.py
-------------------
Interactive, Production-Grade Testing, Evaluation & Admin Observability Dashboard for Zad-AI RAG.
Features:
1. Architecture Inspection & Full RAG Testbed with Model Benchmarks.
2. Admin Observability Hub with Deep Request Telemetry.
3. Live Diagnostic Probes for Gemini Keys, Groq Fallback, MongoDB 12-Cluster Ping/Warmup, & Qdrant.
4. Real-time In-App Structured Logs Console with Filters & Search.

Run directly:
    python web_ui_dashboard.py
"""

import sys
import os
import time
import uuid
import socket
import asyncio
import webbrowser
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List

# Fix terminal encoding for Arabic display on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ── Setup Project Paths ──────────────────────────────────────────────────────
project_root = Path(__file__).resolve().parent
services_path = project_root / "services" / "ai_rag_engine"

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
if str(services_path) not in sys.path:
    sys.path.insert(0, str(services_path))

# Load local .env first (highest priority)
from dotenv import load_dotenv
local_env = services_path / ".env"
zad_ai_env = Path(r"E:\AI\AI-Code\ML Codes\Graduation Project Zad\Zad-AI\services\ai_rag_engine\.env")

if local_env.exists():
    load_dotenv(dotenv_path=local_env, override=True)
elif zad_ai_env.exists():
    load_dotenv(dotenv_path=zad_ai_env, override=True)
else:
    load_dotenv()

from fastapi import FastAPI, HTTPException, Query as FastQuery
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from services.ai_rag_engine.app.pipeline.preprocessing.domain_classifier import ZadClassifier
from services.ai_rag_engine.app.pipeline.preprocessing.catalog_manager import catalog_manager
from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.query_preprocessor import QueryPreprocessor
from services.ai_rag_engine.app.infrastructure.mongo_db.mongo_router import get_routes
from services.ai_rag_engine.app.infrastructure.telemetry import telemetry_manager, RequestTelemetry
from services.ai_rag_engine.app.config.settings import settings

# Lazy orchestrator import for Full RAG execution
orchestrator_instance = None
def get_orchestrator():
    global orchestrator_instance
    if orchestrator_instance is None:
        from services.ai_rag_engine.app.pipeline.orchestrator import PipelineOrchestrator
        orchestrator_instance = PipelineOrchestrator()
    return orchestrator_instance

app = FastAPI(title="Zad-AI Architecture & Admin Observability Dashboard")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount Turath Stateless Multi-Collection RAG Router ──────────────────────
try:
    from services.ai_rag_engine.app.turath_rag.api.routes import router as turath_rag_router
    app.include_router(turath_rag_router)
except Exception as e:
    print(f"Warning: Could not mount turath_rag router: {e}")

try:
    from services.ai_rag_engine.app.api.v1.endpoints.admin_engine import router as admin_engine_router
    app.include_router(admin_engine_router, prefix="/api")
except Exception as e:
    print(f"Warning: Could not mount admin_engine router: {e}")

classifier = ZadClassifier()
preprocessor = QueryPreprocessor()

# ── Benchmark Questions Repository ───────────────────────────────────────────
BENCHMARK_CATEGORIES = [
    {
        "id": "fiqh_madhahib",
        "title": "الفقه والمذاهب الأربعة",
        "icon": "🕌",
        "description": "اختبار المذاهب (حنبلي، شافعي، مالكي، حنفي، مقارن) والكتب المذهبية",
        "queries": [
            {"q": "لو سمحت ما هي شروط الصلاة في كتاب الروض المربع؟", "tag": "حنبلي - الروض المربع"},
            {"q": "ما حكم صلاة الجماعة في المذهب الشافعي في كتاب المجموع؟", "tag": "شافعي - المجموع"},
            {"q": "ما هي شروط صحة البيع في المدونة للإمام مالك؟", "tag": "مالكي - المدونة"},
            {"q": "ما حكم الوضوء من مس المرأة في المبسوط للسرخسي؟", "tag": "حنفي - المبسوط"},
            {"q": "ما حكم قراءة الفاتحة خلف الإمام في الصلاة الجهرية؟", "tag": "فقه عام بدون مذهب"},
            {"q": "ما الفرق بين القول القديم والجديد للشافعي في كتاب الأم؟", "tag": "شافعي - الأم"},
        ]
    },
    {
        "id": "catalog_inquiry",
        "title": "استعلامات الفهرس والمكتبة",
        "icon": "📚",
        "description": "اختبار التحقق من وجود الكتب والعلماء واقتراح البدائل بدون هلوسة أو تكرار",
        "queries": [
            {"q": "هل كتاب المغني لابن قدامة متوفر في مكتبة زاد؟", "tag": "كتاب موجود - حنبلي"},
            {"q": "هل كتاب الفقه على المذاهب الأربعة للجزيري موجود عندكم؟", "tag": "كتاب غير موجود وبدائل"},
            {"q": "ما هي الكتب المتاحة لديكم في قسم التفسير؟", "tag": "قائمة كتب التفسير"},
            {"q": "هل الإمام النووي مسجل لديكم في الفهرس وما كتبه؟", "tag": "عالم موجود وكتبه"},
            {"q": "ما هي مصادر الفقه الحنفي المتوفرة لديكم؟", "tag": "فهرس مذهب محدد"},
        ]
    },
    {
        "id": "tarikh_seerah",
        "title": "التراجم والسير والتاريخ",
        "icon": "📜",
        "description": "اختبار استخراج سيرة الأعلام والتراجم دون تلويث الفلاتر بكتب أو مؤلفين عشوائيين",
        "queries": [
            {"q": "من هو الإمام النووي ومتى توفي وما هي أهم مصنفاته؟", "tag": "ترجمة عالم"},
            {"q": "ما هي أحداث غزوة بدر الكبرى ونتائجها في زاد المعاد؟", "tag": "سيرة نبوية"},
            {"q": "متى وقعت معركة القادسية ومن كان قائد المسلمين؟", "tag": "تاريخ إسلامي"},
            {"q": "ترجمة الإمام أحمد بن حنبل ومحنته في خلق القرآن", "tag": "ترجمة وسيرة"},
        ]
    },
    {
        "id": "tafseer_hadith",
        "title": "التفسير والحديث والعقيدة",
        "icon": "📖",
        "description": "اختبار استخراج نصوص التفسير وأحاديث الصحاح والسنن والمسائل العقدية",
        "queries": [
            {"q": "ما تفسير قوله تعالى: (إنما يخشى الله من عباده العلماء) في تفسير ابن كثير؟", "tag": "تفسير ابن كثير"},
            {"q": "ما صحة حديث: (إنما الأعمال بالنيات) وما هو تخريجه في صحيح البخاري؟", "tag": "حديث - البخاري"},
            {"q": "ما هي أركان الإيمان الستة في العقيدة الواسطية لابن تيمية؟", "tag": "عقيدة - الواسطية"},
            {"q": "ما الفرق بين ربا الفضل وربا النسيئة في الشريعة الإسلامية؟", "tag": "معاملات وربا"},
        ]
    },
    {
        "id": "nahw_language",
        "title": "علوم اللغة والنحو والصرف",
        "icon": "✍️",
        "description": "اختبار مسائل النحو والإعراب والتصريف وألفية ابن مالك وسيبويه",
        "queries": [
            {"q": "ما هي علامات الإعراب الأصلية والفرعية في الآجرومية؟", "tag": "نحو - الآجرومية"},
            {"q": "ما هو إعراب (إياك نعبد وإياك نستعين) في قواعد اللغة؟", "tag": "إعراب قرآني"},
            {"q": "ما الفرق بين الميزان الصرفي والمشتقات في كتاب شذور الذهب؟", "tag": "صرف - شذور الذهب"},
        ]
    },
    {
        "id": "guardrails_meta",
        "title": "المسارات السريعة والحماية",
        "icon": "⚡",
        "description": "اختبار الردود المباشرة الفورية، التحيات، الأسئلة الخارجية، والغموض",
        "queries": [
            {"q": "السلام عليكم ورحمة الله وبركاته، كيف حالكم؟", "tag": "تحية (GREETING)"},
            {"q": "من أنت وما هي قدرات منصة زاد؟", "tag": "قدرات التطبيق (APP_CAPABILITIES)"},
            {"q": "عايز كود بايثون أعمل بيه شات بوت على تليجرام", "tag": "خارج التخصص (OUT_OF_SCOPE)"},
            {"q": "ما هي أفضل وصفة لعمل البيتزا الإيطالية؟", "tag": "خارج التخصص (OUT_OF_SCOPE)"},
            {"q": "ما هي الشروط؟", "tag": "سؤال غامض (AMBIGUOUS)"},
        ]
    }
]

class QueryRequest(BaseModel):
    query: str
    execution_mode: str = "inspect"  # "inspect" (Fast Preprocessing) or "full_rag" (Complete Generation)
    response_mode: str = "student"   # "student", "student_concise", "summary", "simple"
    chat_history: Optional[str] = None

@app.get("/api/benchmarks")
async def get_benchmarks():
    return BENCHMARK_CATEGORIES

# ── 1. Pipeline Execution & Deep Telemetry Capture ───────────────────────────
@app.post("/api/pipeline/execute")
async def execute_query(req: QueryRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
        
    req_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    
    # Initialize telemetry container
    telemetry = RequestTelemetry(
        id=req_id,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        query=query,
        query_length=len(query),
        execution_mode=req.execution_mode,
        response_mode=req.response_mode,
        primary_provider=settings.PRIMARY_PROVIDER,
        model_name=settings.LLM_MODEL_NAME
    )
    
    # ── 1. Classification Phase ──────────────────────────────────────────────
    timeline_steps = []
    latency_breakdown = {}
    
    t0 = time.time()
    classification = await classifier.classify_query(query=query, chat_history=req.chat_history)
    t_classifier = round((time.time() - t0) * 1000, 1)
    
    intent = classification.intent
    domain = classification.domain
    direct_response = classification.direct_response
    reasoning = classification.reasoning
    
    telemetry.intent = intent
    telemetry.domain = domain or "غير محدد"
    telemetry.reasoning = reasoning
    telemetry.direct_response = direct_response
    telemetry.classification_latency_ms = t_classifier
    latency_breakdown["classification"] = t_classifier
    
    timeline_steps.append({
        "step_id": "classification",
        "name": "1. تصنيف النية والمجال الشرعي (Intent & Domain Classification)",
        "category": "ai_classification",
        "icon": "🎯",
        "engine": f"{settings.PRIMARY_PROVIDER.upper()} ({settings.LLM_MODEL_NAME})",
        "status": "SUCCESS",
        "latency_ms": t_classifier,
        "output_summary": f"النية: {intent} | المجال: {domain or 'غير محدد'}",
        "details": {
            "intent": intent,
            "domain": domain or "غير محدد",
            "reasoning": reasoning,
            "response_source": getattr(classification, "response_source", "llm_generated")
        }
    })
    
    # ── 2. Routing & Processing ──────────────────────────────────────────────
    pipeline_step = ""
    catalog_response = None
    preprocessed_questions = []
    mongo_routes_info = []
    full_rag_result = None
    t_execution = 0.0
    
    try:
        if intent == "CATALOG_INQUIRY":
            pipeline_step = "CatalogManager (Deterministic Ground-Truth)"
            t_cat0 = time.time()
            catalog_response = await catalog_manager.answer_inquiry(query=query, chat_history=req.chat_history)
            t_execution = round((time.time() - t_cat0) * 1000, 1)
            telemetry.actual_provider_used = "Catalog Registry (In-Memory Ground-Truth)"
            telemetry.preprocessing_latency_ms = t_execution
            latency_breakdown["catalog_search"] = t_execution
            
            timeline_steps.append({
                "step_id": "catalog_search",
                "name": "2. استعلام فهرس المكتبة التراثية المعتمد (Ground-Truth Catalog Search)",
                "category": "catalog_registry",
                "icon": "📚",
                "engine": "In-Memory Verified Registry (Zero Hallucination)",
                "status": "SUCCESS",
                "latency_ms": t_execution,
                "output_summary": "تم التحقق ومطابقة الكتب والمؤلفين المعتمدين من واقع قاعدة البيانات الرسمية",
                "details": {
                    "catalog_status": "MATCHED",
                    "response_length": len(catalog_response) if catalog_response else 0
                }
            })
            
        elif intent in ["GREETING", "APP_CAPABILITIES", "OUT_OF_SCOPE", "AMBIGUOUS"]:
            pipeline_step = "Instant Direct Responder (Bypass RAG)"
            t_execution = 0.0
            telemetry.actual_provider_used = "Fast Classifier Direct Responder"
            latency_breakdown["fast_responder"] = 0.0
            
            timeline_steps.append({
                "step_id": "fast_path_direct_response",
                "name": "2. المسار السريع والرد الفوري (Instant Short-Circuit Bypass)",
                "category": "fast_path",
                "icon": "⚡",
                "engine": "Instant Direct Responder",
                "status": "SUCCESS",
                "latency_ms": 0.0,
                "output_summary": "تم تجاوز الـ RAG وتوليد رد فوري ومباشر",
                "details": {
                    "intent": intent,
                    "direct_response": direct_response
                }
            })
            
        elif intent == "ISLAMIC_SCIENCE":
            selected_domain = domain or "فقه"
            
            # Mode A: Preprocessing Inspection (Fast)
            if req.execution_mode == "inspect":
                pipeline_step = "Turath Query Preprocessor & Metadata Extractor"
                t_prep0 = time.time()
                prep_result = await preprocessor.process_query(user_input=query, domain=selected_domain, chat_history=req.chat_history)
                t_execution = round((time.time() - t_prep0) * 1000, 1)
                
                telemetry.preprocessing_latency_ms = t_execution
                telemetry.actual_provider_used = settings.PRIMARY_PROVIDER
                latency_breakdown["preprocessing"] = t_execution
                
                for q in prep_result.questions:
                    q_dict = {
                        "original_question": q.original_question,
                        "search_query": q.search_query,
                        "is_safe": q.is_safe,
                        "is_ambiguous": q.is_ambiguous,
                        "metadata": {
                            "domain": q.metadata.domain if q.metadata else selected_domain,
                            "madhhab": q.metadata.madhhab if q.metadata else None,
                            "source_book": q.metadata.source_book if q.metadata else None,
                            "author": q.metadata.author if q.metadata else None,
                            "kitab": q.metadata.kitab if q.metadata else None,
                        } if q.metadata else None
                    }
                    preprocessed_questions.append(q_dict)
                    
                    if q.search_query:
                        telemetry.sub_queries.append(q.search_query)
                    if q.metadata:
                        if q.metadata.madhhab: telemetry.madhhab = q.metadata.madhhab
                        if q.metadata.source_book: telemetry.source_books.extend(q.metadata.source_book)
                        if q.metadata.author: telemetry.authors.extend(q.metadata.author)
                        if q.metadata.kitab: telemetry.kitab = q.metadata.kitab
                
                timeline_steps.append({
                    "step_id": "preprocessing",
                    "name": "2. تفكيك السؤال واستخراج الميتاداتا الفقهية (Query Rewriting & Metadata Extraction)",
                    "category": "metadata_extraction",
                    "icon": "🔬",
                    "engine": f"{settings.PRIMARY_PROVIDER.upper()} ({settings.LLM_MODEL_NAME})",
                    "status": "SUCCESS",
                    "latency_ms": t_execution,
                    "output_summary": f"الأسئلة الفرعية: {len(preprocessed_questions)} | المذهب: {telemetry.madhhab or 'عام'} | الكتب: {', '.join(telemetry.source_books) if telemetry.source_books else 'جميع الكتب'}",
                    "details": {
                        "questions_count": len(preprocessed_questions),
                        "sub_queries": telemetry.sub_queries,
                        "madhhab": telemetry.madhhab,
                        "source_books": telemetry.source_books,
                        "authors": telemetry.authors,
                        "kitab": telemetry.kitab,
                        "is_safe": True
                    }
                })
                
                # Step 3: Inspect MongoDB routing
                t_route0 = time.time()
                try:
                    target_madhhab = telemetry.madhhab
                    routes = get_routes(selected_domain, target_madhhab)
                    mongo_routes_info = [
                        {
                            "cluster_env": r.uri_env_key,
                            "db_name": r.db_name,
                            "collection": r.collection_name
                        }
                        for r in routes
                    ]
                    t_route = round((time.time() - t_route0) * 1000, 2)
                    telemetry.mongo_clusters_queried = [r.uri_env_key for r in routes]
                    latency_breakdown["mongo_routing"] = t_route
                    
                    timeline_steps.append({
                        "step_id": "mongo_routing",
                        "name": "3. توجيه وتوزيع قواعد البيانات (12-Cluster MongoDB Routing)",
                        "category": "database_routing",
                        "icon": "🗄️",
                        "engine": "Zad Dynamic Domain-Madhhab Router",
                        "status": "SUCCESS",
                        "latency_ms": t_route,
                        "output_summary": f"تم توجيه الاستعلام إلى {len(mongo_routes_info)} كلاستر ومجموعة في MongoDB",
                        "details": {
                            "target_clusters": [r["cluster_env"] for r in mongo_routes_info],
                            "collections": [r["collection"] for r in mongo_routes_info]
                        }
                    })
                except Exception as e:
                    mongo_routes_info = [{"error": str(e)}]
                    timeline_steps.append({
                        "step_id": "mongo_routing",
                        "name": "3. توجيه قواعد البيانات (MongoDB Routing)",
                        "category": "database_routing",
                        "icon": "🗄️",
                        "engine": "Zad Dynamic Router",
                        "status": "ERROR",
                        "latency_ms": 0.0,
                        "output_summary": f"فشل التوجيه: {str(e)}",
                        "details": {"error": str(e)}
                    })
            
            # Mode B: Full End-to-End RAG Execution
            else:
                pipeline_step = "Full End-to-End RAG (Retrieval + Parent-Child + LLM Generation)"
                t_rag0 = time.time()
                orch = get_orchestrator()
                rag_output = await orch.generate_chat_response(
                    query=query,
                    domain=selected_domain,
                    response_mode=req.response_mode
                )
                t_execution = round((time.time() - t_rag0) * 1000, 1)
                full_rag_result = rag_output
                
                telemetry.actual_provider_used = settings.PRIMARY_PROVIDER
                telemetry.generation_latency_ms = t_execution
                latency_breakdown["full_rag_generation"] = t_execution
                
                cits_count = 0
                if rag_output and isinstance(rag_output, dict):
                    cits = rag_output.get("citations", {})
                    cits_count = len(cits)
                    telemetry.citations_count = cits_count
                    telemetry.citations_summary = [
                        {"book": c.get("book_title"), "author": c.get("author"), "page": c.get("page_id")}
                        for c in cits.values()
                    ]
                
                timeline_steps.append({
                    "step_id": "full_rag",
                    "name": "2. تنفيذ الـ RAG الكامل (Vector Retrieval + Parent Fetch + LLM Generation)",
                    "category": "full_rag_pipeline",
                    "icon": "🧠",
                    "engine": f"{settings.PRIMARY_PROVIDER.upper()} + Qdrant + MongoDB 12-Cluster",
                    "status": "SUCCESS",
                    "latency_ms": t_execution,
                    "output_summary": f"تم توليد الإجابة بنجاح واستخراج {cits_count} استشهاد وتوثيق شرعي",
                    "details": {
                        "citations_count": cits_count,
                        "answer_preview": str(rag_output.get("answer", ""))[:150] if isinstance(rag_output, dict) else ""
                    }
                })
        
        telemetry.status = "SUCCESS"
    except Exception as exc:
        telemetry.status = "ERROR"
        telemetry.error_message = str(exc)
        raise exc
    finally:
        total_latency_ms = round((time.time() - start_time) * 1000, 1)
        telemetry.total_latency_ms = total_latency_ms
        telemetry.pipeline_step = pipeline_step
        latency_breakdown["total"] = total_latency_ms
        
        # Calculate percentage for each timeline step
        for step in timeline_steps:
            lat = step.get("latency_ms", 0.0)
            pct = round((lat / max(total_latency_ms, 1.0)) * 100, 1)
            step["percentage"] = min(pct, 100.0)
        
        telemetry.timeline_steps = timeline_steps
        telemetry.latency_breakdown = latency_breakdown
        
        response_payload = {
            "req_id": req_id,
            "query": query,
            "execution_mode": req.execution_mode,
            "classification": {
                "intent": intent,
                "domain": domain or "غير محدد",
                "direct_response": direct_response,
                "reasoning": reasoning,
                "response_source": getattr(classification, "response_source", "llm_generated") if 'classification' in locals() and classification else "llm_generated",
                "latency_ms": t_classifier
            },
            "pipeline_step": pipeline_step,
            "catalog_response": catalog_response,
            "preprocessed_questions": preprocessed_questions,
            "mongo_routes": mongo_routes_info,
            "full_rag_result": full_rag_result,
            "timeline_steps": timeline_steps,
            "latency_breakdown": latency_breakdown,
            "performance": {
                "total_latency_ms": total_latency_ms,
                "primary_provider": settings.PRIMARY_PROVIDER,
                "model_name": settings.LLM_MODEL_NAME,
                "fallback_provider": settings.FALLBACK_PROVIDER,
                "execution_latency_ms": t_execution,
                "classification_latency_ms": t_classifier
            }
        }
        telemetry.raw_response = response_payload
        # Record into global telemetry manager
        telemetry_manager.record_request(telemetry)
    
    return response_payload


# ── 2. Admin Observability & Diagnostics Endpoints ───────────────────────────
@app.get("/api/admin/metrics")
async def get_admin_metrics():
    """Returns summarized KPIs and performance counters."""
    return telemetry_manager.get_summary_metrics()

@app.get("/api/admin/telemetry")
async def get_admin_telemetry(limit: int = 100):
    """Returns deep request execution records."""
    return telemetry_manager.get_telemetry_history(limit=limit)

@app.get("/api/admin/logs")
async def get_admin_logs(
    limit: int = 150,
    level: Optional[str] = None,
    search: Optional[str] = None
):
    """Returns in-memory live application logs."""
    return telemetry_manager.get_logs(limit=limit, level=level, search=search)

@app.delete("/api/admin/logs")
async def clear_admin_logs():
    """Clears in-memory log buffer."""
    telemetry_manager.clear_logs()
    return {"status": "cleared"}

@app.post("/api/admin/probe/gemini")
async def probe_gemini():
    """Diagnostics probe testing all Gemini keys."""
    results = await telemetry_manager.probe_gemini_keys()
    return {"results": results}

@app.post("/api/admin/probe/groq")
async def probe_groq():
    """Diagnostics probe testing Groq fallback server."""
    result = await telemetry_manager.probe_groq()
    return {"result": result}

@app.post("/api/admin/probe/mongo")
async def probe_mongo_warmup():
    """Diagnostics probe pinging and warming up all 12 MongoDB clusters."""
    results = await telemetry_manager.warmup_mongo_clusters()
    return {"results": results}

@app.post("/api/admin/probe/qdrant")
async def probe_qdrant():
    """Diagnostics probe checking Qdrant vector cloud instances."""
    results = await telemetry_manager.probe_qdrant()
    return {"results": results}


# ── 3. Frontend HTML/CSS/JS (Embedded SPA) ──────────────────────────────────
HTML_CONTENT = """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>زاد للذكاء الاصطناعي | مركز المراقبة والتحكم المعماري</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Tajawal:wght@400;500;700;900&family=Fira+Code:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-dark: #07090e;
      --bg-card: #0d1117;
      --bg-card-hover: #161b22;
      --bg-surface: #121820;
      --border-color: #21262d;
      --border-gold: #d4af37;
      --gold: #d4af37;
      --gold-light: #f3e5ab;
      --gold-glow: rgba(212, 175, 55, 0.25);
      --emerald: #10b981;
      --emerald-glow: rgba(16, 185, 129, 0.25);
      --indigo: #6366f1;
      --indigo-glow: rgba(99, 102, 241, 0.25);
      --cyan: #06b6d4;
      --rose: #f43f5e;
      --amber: #f59e0b;
      --text-main: #f0f6fc;
      --text-muted: #8b949e;
      --font-arabic: 'Tajawal', sans-serif;
      --font-quran: 'Amiri', serif;
      --font-mono: 'Fira Code', monospace;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      scrollbar-width: thin;
      scrollbar-color: var(--border-color) var(--bg-dark);
    }

    body {
      background-color: var(--bg-dark);
      color: var(--text-main);
      font-family: var(--font-arabic);
      direction: rtl;
      min-height: 100vh;
      overflow-x: hidden;
    }

    /* ── Top Navigation Bar ── */
    .navbar {
      background: rgba(13, 17, 23, 0.95);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border-color);
      padding: 0.75rem 2rem;
      position: sticky;
      top: 0;
      z-index: 100;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .brand-section {
      display: flex;
      align-items: center;
      gap: 1rem;
    }

    .brand-logo {
      width: 42px;
      height: 42px;
      background: linear-gradient(135deg, #d4af37, #aa820a);
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.5rem;
      font-weight: 900;
      color: #000;
      box-shadow: 0 0 15px var(--gold-glow);
    }

    .brand-title {
      font-size: 1.25rem;
      font-weight: 900;
      color: var(--gold-light);
      letter-spacing: -0.5px;
    }

    .brand-subtitle {
      font-size: 0.75rem;
      color: var(--text-muted);
    }

    .nav-tabs {
      display: flex;
      gap: 0.6rem;
      background: rgba(0, 0, 0, 0.3);
      padding: 0.3rem;
      border-radius: 12px;
      border: 1px solid var(--border-color);
    }

    .nav-tab-btn {
      padding: 0.5rem 1.2rem;
      border-radius: 8px;
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-family: var(--font-arabic);
      font-size: 0.9rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .nav-tab-btn:hover {
      color: #fff;
      background: rgba(255, 255, 255, 0.05);
    }

    .nav-tab-btn.active {
      background: var(--gold);
      color: #000;
      box-shadow: 0 0 12px var(--gold-glow);
    }

    .container {
      max-width: 1550px;
      margin: 1.5rem auto;
      padding: 0 1.5rem;
    }

    .view-content {
      display: none;
    }
    .view-content.active {
      display: block;
    }

    /* ── Cards & Utilities ── */
    .card {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      padding: 1.5rem;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
      margin-bottom: 1.5rem;
    }

    .card-title {
      font-size: 1.1rem;
      font-weight: 700;
      color: var(--gold-light);
      display: flex;
      align-items: center;
      gap: 0.6rem;
      margin-bottom: 1rem;
    }

    /* ── Probes & Action Toolbar ── */
    .probes-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }

    .probe-btn-card {
      background: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 1.2rem;
      text-align: right;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.8rem;
    }

    .probe-btn-card:hover {
      border-color: var(--gold);
      background: var(--bg-card-hover);
      transform: translateY(-2px);
    }

    .probe-btn-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .probe-icon {
      font-size: 1.6rem;
    }

    .probe-name {
      font-weight: 700;
      font-size: 1rem;
      color: #fff;
    }

    .probe-desc {
      font-size: 0.78rem;
      color: var(--text-muted);
      line-height: 1.4;
    }

    .probe-action-btn {
      padding: 0.45rem 0.9rem;
      background: rgba(212, 175, 55, 0.15);
      border: 1px solid var(--gold);
      color: var(--gold-light);
      border-radius: 8px;
      font-family: var(--font-arabic);
      font-size: 0.8rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.2s;
      align-self: flex-start;
    }

    .probe-action-btn:hover {
      background: var(--gold);
      color: #000;
    }

    /* ── KPIs Metric Cards ── */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }

    .kpi-card {
      background: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 1.2rem;
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }

    .kpi-label {
      font-size: 0.82rem;
      color: var(--text-muted);
      font-weight: 500;
    }

    .kpi-value {
      font-size: 1.8rem;
      font-weight: 900;
      color: var(--gold-light);
      font-family: var(--font-mono);
    }

    .kpi-sub {
      font-size: 0.75rem;
      color: #34d399;
    }

    /* ── Telemetry Table ── */
    .table-container {
      overflow-x: auto;
      border-radius: 12px;
      border: 1px solid var(--border-color);
    }

    .telemetry-table {
      width: 100%;
      border-collapse: collapse;
      text-align: right;
      font-size: 0.88rem;
    }

    .telemetry-table th {
      background: rgba(0, 0, 0, 0.35);
      color: var(--gold-light);
      padding: 0.85rem 1rem;
      font-weight: 700;
      border-bottom: 1px solid var(--border-color);
    }

    .telemetry-table td {
      padding: 0.8rem 1rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.04);
      color: var(--text-main);
    }

    .telemetry-table tr:hover {
      background: rgba(255, 255, 255, 0.02);
      cursor: pointer;
    }

    .badge {
      display: inline-block;
      padding: 0.2rem 0.6rem;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 700;
    }

    .badge-success { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-error { background: rgba(244, 63, 94, 0.2); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.4); }
    .badge-warn { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
    .badge-info { background: rgba(99, 102, 241, 0.2); color: #818cf8; border: 1px solid rgba(99, 102, 241, 0.4); }

    /* ── Live Log Terminal Console ── */
    .terminal-box {
      background: #040608;
      border: 1px solid var(--border-color);
      border-radius: 14px;
      font-family: var(--font-mono);
      font-size: 0.84rem;
      color: #e6edf3;
      padding: 1rem;
      height: 480px;
      overflow-y: auto;
      direction: ltr;
      text-align: left;
    }

    .log-entry {
      padding: 0.25rem 0;
      line-height: 1.5;
      border-bottom: 1px solid rgba(255, 255, 255, 0.02);
      word-break: break-word;
    }

    .log-time { color: #8b949e; margin-right: 0.5rem; }
    .log-INFO { color: #58a6ff; }
    .log-WARNING { color: #d29922; }
    .log-ERROR { color: #f85149; font-weight: bold; }
    .log-DEBUG { color: #8b949e; }

    /* ── Testbed Layout ── */
    .testbed-grid {
      display: grid;
      grid-template-columns: 1fr 360px;
      gap: 1.5rem;
    }

    @media (max-width: 1024px) {
      .testbed-grid { grid-template-columns: 1fr; }
    }

    .query-input-box {
      width: 100%;
      background: var(--bg-surface);
      border: 1.5px solid var(--border-color);
      border-radius: 12px;
      padding: 1rem;
      color: #fff;
      font-family: var(--font-arabic);
      font-size: 1.05rem;
      resize: vertical;
      min-height: 80px;
      outline: none;
      transition: all 0.2s;
    }

    .query-input-box:focus {
      border-color: var(--gold);
      box-shadow: 0 0 15px var(--gold-glow);
    }

    .btn-submit {
      padding: 0.85rem 1.8rem;
      background: linear-gradient(135deg, var(--gold), #aa820a);
      color: #000;
      border: none;
      border-radius: 10px;
      font-family: var(--font-arabic);
      font-size: 1.05rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.2s;
      display: flex;
      align-items: center;
      gap: 0.6rem;
    }

    .btn-submit:hover {
      box-shadow: 0 0 20px var(--gold-glow);
      transform: translateY(-1px);
    }

    .spinner {
      display: inline-block;
      width: 18px;
      height: 18px;
      border: 3px solid rgba(255,255,255,0.2);
      border-radius: 50%;
      border-top-color: #fff;
      animation: spin 0.8s ease-in-out infinite;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    .probe-result-box {
      margin-top: 1rem;
      padding: 1rem;
      border-radius: 12px;
      background: rgba(0, 0, 0, 0.4);
      border: 1px solid var(--border-color);
      max-height: 300px;
      overflow-y: auto;
    }

    /* ── Telemetry Details Modal ── */
    .modal-overlay {
      display: none;
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background: rgba(0, 0, 0, 0.88);
      backdrop-filter: blur(8px);
      z-index: 9999;
      align-items: center;
      justify-content: center;
      padding: 1.5rem;
    }

    .modal-content {
      background: #0d1117;
      border: 1px solid var(--border-gold);
      border-radius: 18px;
      max-width: 950px;
      width: 100%;
      max-height: 88vh;
      overflow-y: auto;
      padding: 1.5rem;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.85), 0 0 30px var(--gold-glow);
      direction: rtl;
    }

    .modal-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border-color);
      padding-bottom: 1rem;
    }

    .json-code-box {
      background: #040608;
      border: 1px solid #30363d;
      border-radius: 12px;
      padding: 1.2rem;
      font-family: var(--font-mono);
      font-size: 0.82rem;
      color: #e6edf3;
      overflow-x: auto;
      direction: ltr;
      text-align: left;
      line-height: 1.6;
      max-height: 400px;
    }

    .copy-btn {
      padding: 0.45rem 1rem;
      background: rgba(212, 175, 55, 0.15);
      border: 1px solid var(--gold);
      color: var(--gold-light);
      border-radius: 8px;
      font-family: var(--font-arabic);
      font-size: 0.82rem;
      font-weight: 700;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      transition: all 0.2s;
    }

    .copy-btn:hover {
      background: var(--gold);
      color: #000;
      box-shadow: 0 0 12px var(--gold-glow);
    }

    /* ── Waterfall Timeline Breakdown ── */
    .waterfall-container {
      background: #040608;
      border: 1px solid var(--border-color);
      border-radius: 14px;
      padding: 1.2rem;
      margin-top: 1.2rem;
    }
    .waterfall-title {
      font-size: 0.95rem;
      font-weight: 700;
      color: var(--gold-light);
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.8rem;
    }
    .waterfall-bar {
      display: flex;
      height: 24px;
      background: rgba(255, 255, 255, 0.05);
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid rgba(255, 255, 255, 0.1);
      margin-bottom: 1rem;
    }
    .waterfall-segment {
      height: 100%;
      transition: all 0.3s ease;
      position: relative;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 0.72rem;
      font-weight: 700;
      color: #000;
      min-width: 8px;
    }
    .waterfall-segment:hover {
      filter: brightness(1.2);
    }
    .seg-classification { background: linear-gradient(135deg, #f59e0b, #d97706); }
    .seg-preprocessing { background: linear-gradient(135deg, #6366f1, #4f46e5); color: #fff; }
    .seg-mongo_routing { background: linear-gradient(135deg, #10b981, #059669); }
    .seg-catalog_search { background: linear-gradient(135deg, #06b6d4, #0891b2); }
    .seg-full_rag { background: linear-gradient(135deg, #ec4899, #be185d); color: #fff; }
    .seg-fast_path_direct_response { background: linear-gradient(135deg, #3b82f6, #2563eb); color: #fff; }

    .timeline-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
      text-align: right;
    }
    .timeline-table th {
      background: rgba(255, 255, 255, 0.03);
      color: var(--text-muted);
      padding: 0.6rem 0.8rem;
      font-weight: 600;
      border-bottom: 1px solid var(--border-color);
    }
    .timeline-table td {
      padding: 0.65rem 0.8rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.03);
      color: var(--text-main);
    }
    .timeline-table tr:hover {
      background: rgba(255, 255, 255, 0.02);
    }
  </style>
</head>
<body>

  <!-- ── Top Navbar ── -->
  <nav class="navbar">
    <div class="brand-section">
      <div class="brand-logo">ز</div>
      <div>
        <div class="brand-title">منصة زاد للذكاء الاصطناعي | Zad-AI</div>
        <div class="brand-subtitle">مركز المراقبة المعمارية والرصد الحي (Telemetry & Observability Hub)</div>
      </div>
    </div>

    <div class="nav-tabs">
      <button class="nav-tab-btn active" onclick="switchTab('testbed')">
        <span>🧪</span><span>مختبر الفحص والأسئلة</span>
      </button>
      <button class="nav-tab-btn" onclick="switchTab('admin')">
        <span>👑</span><span>لوحة مراقبة المشرف والسجلات</span>
      </button>
    </div>
  </nav>

  <div class="container">

    <!-- ══════════════════════════════════════════════════════════════════════ -->
    <!-- VIEW 1: ARCHITECTURE TESTBED                                           -->
    <!-- ══════════════════════════════════════════════════════════════════════ -->
    <div id="view-testbed" class="view-content active">
      <div class="testbed-grid">
        
        <!-- Main Query Section -->
        <div>
          <div class="card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.2rem; flex-wrap: wrap; gap: 0.8rem;">
              <div class="card-title" style="margin-bottom: 0;">⚡ موجه الاستعلامات المعماري</div>
              
              <!-- Mode selector -->
              <div style="display: flex; align-items: center; gap: 0.8rem;">
                <label style="font-size: 0.85rem; color: var(--text-muted); font-weight: 700;">وضع التشغيل:</label>
                <div style="display: flex; background: var(--bg-surface); padding: 0.25rem; border-radius: 8px; border: 1px solid var(--border-color);">
                  <button id="modeInspectBtn" class="nav-tab-btn active" style="padding: 0.35rem 0.8rem; font-size: 0.8rem;" onclick="setExecutionMode('inspect')">
                    ⚡ فحص وتفكيك المسارات
                  </button>
                  <button id="modeRagBtn" class="nav-tab-btn" style="padding: 0.35rem 0.8rem; font-size: 0.8rem;" onclick="setExecutionMode('full_rag')">
                    📖 توليد الإجابة بالـ RAG الكامل
                  </button>
                </div>
              </div>
            </div>

            <form id="queryForm" onsubmit="handleQuerySubmit(event)">
              <textarea id="queryInput" class="query-input-box" placeholder="اكتب سؤالك الشرعي أو استفسارك هنا (مثال: ما هي شروط الصلاة في الروض المربع؟ أو هل كتاب المغني متوفر لديكم؟)..."></textarea>
              <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 1rem; flex-wrap: wrap; gap: 0.8rem;">
                <button type="submit" id="submitBtn" class="btn-submit">
                  <span>فحص واختبار</span>
                  <span>⚡</span>
                </button>

                <div style="display: flex; align-items: center; gap: 0.6rem;">
                  <span style="font-size: 0.82rem; color: var(--text-muted);">نمط الصياغة:</span>
                  <select id="responseModeSelect" style="background: var(--bg-surface); color: #fff; border: 1px solid var(--border-color); padding: 0.4rem 0.8rem; border-radius: 8px; font-family: var(--font-arabic); outline: none;">
                    <option value="student">طالب علم (موسع وموثق)</option>
                    <option value="student_concise">طالب علم (موجز ومكثف)</option>
                    <option value="summary">ملخص نقاط رئيسية</option>
                    <option value="simple">مبسط للعامة</option>
                  </select>
                </div>
              </div>
            </form>
          </div>

          <!-- Results Panel -->
          <div id="resultsPanel"></div>
        </div>

        <!-- Sidebar Benchmarks -->
        <div>
          <div class="card" style="padding: 1.2rem;">
            <div class="card-title" style="font-size: 1rem;">📑 بنك الأسئلة الاختبارية النموذجية</div>
            <p style="font-size: 0.78rem; color: var(--text-muted); margin-bottom: 1rem;">انقر على أي سؤال لتجربته فوراً واختبار تفكيك السؤال واستخراج الفلاتر أو تشغيل الـ RAG الكامل:</p>
            <div id="benchmarksList" style="display: flex; flex-direction: column; gap: 1rem; max-height: 650px; overflow-y: auto;"></div>
          </div>
        </div>

      </div>
    </div>


    <!-- ══════════════════════════════════════════════════════════════════════ -->
    <!-- VIEW 2: ADMIN OBSERVABILITY & TELEMETRY HUB                            -->
    <!-- ══════════════════════════════════════════════════════════════════════ -->
    <div id="view-admin" class="view-content">
      
      <!-- Action Diagnostics Bar -->
      <div class="card">
        <div class="card-title">🛠️ أدوات الفحص والتنشيط المباشر للبنية التحتية (Diagnostics & Probes)</div>
        <div class="probes-grid">
          
          <div class="probe-btn-card">
            <div>
              <div class="probe-btn-header">
                <span class="probe-name">فحص مفاتيح Gemini</span>
                <span class="probe-icon">💎</span>
              </div>
              <div class="probe-desc">فحص جميع مفاتيح Google Gemini المسجلة، واكتشاف أي مفتاح به ضغط أو استنفاد حصة (429 Rate Limit) فوراً.</div>
            </div>
            <button class="probe-action-btn" onclick="runProbe('gemini')">بدء الفحص ⚡</button>
          </div>

          <div class="probe-btn-card">
            <div>
              <div class="probe-btn-header">
                <span class="probe-name">فحص المزود الاحتياطي (Groq)</span>
                <span class="probe-icon">🚀</span>
              </div>
              <div class="probe-desc">فحص جاهزية سيرفر Groq (Qwen 3.8 27B) وسرعة الاستجابة لضمان استمرار الخدمة في حالة طوارئ Gemini.</div>
            </div>
            <button class="probe-action-btn" onclick="runProbe('groq')">فحص Groq ⚡</button>
          </div>

          <div class="probe-btn-card">
            <div>
              <div class="probe-btn-header">
                <span class="probe-name">تنشيط وفحص 12 MongoDB Clusters</span>
                <span class="probe-icon">🗄️</span>
              </div>
              <div class="probe-desc">إرسال Ping لجميع الـ 12 كلاستر في MongoDB لتنشيط الاتصالات (Connection Pool Warmup) وقياس سرعة الشبكة.</div>
            </div>
            <button class="probe-action-btn" onclick="runProbe('mongo')">تنشيط الـ 12 كلاستر ⚡</button>
          </div>

          <div class="probe-btn-card">
            <div>
              <div class="probe-btn-header">
                <span class="probe-name">فحص متجهات Qdrant</span>
                <span class="probe-icon">🔍</span>
              </div>
              <div class="probe-desc">التحقق من اتصال سحابة Qdrant Vector Cloud واسترجاع عدد المجموعات الفقهية والتراثية المفهرسة.</div>
            </div>
            <button class="probe-action-btn" onclick="runProbe('qdrant')">فحص Qdrant ⚡</button>
          </div>

        </div>

        <!-- Diagnostic Probes Output Container -->
        <div id="probeResultsContainer" style="display: none;">
          <h4 style="font-size: 0.9rem; color: var(--gold-light); margin-bottom: 0.6rem;">نتائج الفحص والتشخيص اللحظي:</h4>
          <div id="probeResultsBox" class="probe-result-box"></div>
        </div>
      </div>

      <!-- KPIs Summary Metrics -->
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">إجمالي الطلبات المسجلة</div>
          <div class="kpi-value" id="kpiTotal">0</div>
          <div class="kpi-sub">Total Telemetry Events</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">متوسط وقت الاستجابة</div>
          <div class="kpi-value" id="kpiLatency">0 ms</div>
          <div class="kpi-sub">Average End-to-End Latency</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">نسبة النجاح</div>
          <div class="kpi-value" id="kpiSuccess">100%</div>
          <div class="kpi-sub">Success Rate</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">استخدام Gemini vs Groq</div>
          <div class="kpi-value" id="kpiProviders" style="font-size: 1.3rem;">0 / 0</div>
          <div class="kpi-sub">Primary vs Fallback Usage</div>
        </div>
      </div>

      <!-- Deep Request Telemetry Table -->
      <div class="card">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; flex-wrap: wrap; gap: 0.8rem;">
          <div class="card-title" style="margin-bottom: 0;">📋 سجل التتبع والعمليات الحية (Deep Request Telemetry)</div>
          <button class="probe-action-btn" onclick="refreshTelemetry()">تحديث السجل 🔄</button>
        </div>

        <div class="table-container">
          <table class="telemetry-table">
            <thead>
              <tr>
                <th>الوقت</th>
                <th>نص الاستعلام</th>
                <th>النية والمجال</th>
                <th>المذهب المستنتج</th>
                <th>الكتب المستهدفة</th>
                <th>المزود والموديل</th>
                <th>الزمن (ms)</th>
                <th>الحالة</th>
              </tr>
            </thead>
            <tbody id="telemetryTableBody">
              <tr>
                <td colspan="8" style="text-align: center; color: var(--text-muted); padding: 2rem;">لا توجد طلبات مسجلة بعد. قم بتجربة استعلام من المختبر ليظهر هنا تلقائياً.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Live Structured Logs Console -->
      <div class="card">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; flex-wrap: wrap; gap: 0.8rem;">
          <div class="card-title" style="margin-bottom: 0;">🖥️ طرفية السجلات الحية (Live In-App Logs Stream)</div>
          
          <div style="display: flex; align-items: center; gap: 0.8rem;">
            <input type="text" id="logSearchInput" placeholder="بحث في السجلات..." oninput="filterLogs()" style="background: var(--bg-surface); color: #fff; border: 1px solid var(--border-color); padding: 0.35rem 0.8rem; border-radius: 8px; font-size: 0.82rem; outline: none;">
            
            <select id="logLevelSelect" onchange="filterLogs()" style="background: var(--bg-surface); color: #fff; border: 1px solid var(--border-color); padding: 0.35rem 0.8rem; border-radius: 8px; font-size: 0.82rem; outline: none;">
              <option value="ALL">جميع المستويات (ALL)</option>
              <option value="INFO">INFO فقط</option>
              <option value="WARNING">WARNING فقط</option>
              <option value="ERROR">ERROR فقط</option>
            </select>

            <button class="probe-action-btn" onclick="clearLogs()" style="background: rgba(244, 63, 94, 0.15); border-color: var(--rose); color: #fb7185;">مسح السجلات 🗑️</button>
          </div>
        </div>

        <div id="terminalLogsBox" class="terminal-box"></div>
      </div>

    </div>

  </div>

  <!-- Telemetry Details & Raw JSON Modal -->
  <div id="telemetryModal" class="modal-overlay" onclick="closeTelemetryModal(event)">
    <div class="modal-content" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div style="display: flex; align-items: center; gap: 0.8rem;">
          <span style="font-size: 1.5rem;">📊</span>
          <div>
            <h3 style="font-size: 1.15rem; color: var(--gold-light); font-weight: 700;">تفاصيل الاستعلام وسجل الـ JSON الكامل</h3>
            <div id="modalReqId" style="font-size: 0.75rem; color: var(--text-muted); font-family: var(--font-mono);"></div>
          </div>
        </div>
        <button onclick="document.getElementById('telemetryModal').style.display='none'" style="background: transparent; border: none; color: var(--text-muted); font-size: 1.5rem; cursor: pointer; padding: 0.2rem 0.6rem;">✕</button>
      </div>
      
      <div id="modalContentBody" style="display: flex; flex-direction: column; gap: 1rem; margin-top: 1.2rem;"></div>
    </div>
  </div>

  <script>
    let currentExecutionMode = 'inspect';
    let currentTab = 'testbed';
    let autoRefreshLogsTimer = null;

    function switchTab(tabId) {
      currentTab = tabId;
      document.querySelectorAll('.nav-tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.view-content').forEach(v => v.classList.remove('active'));

      if (tabId === 'testbed') {
        document.getElementById('view-testbed').classList.add('active');
        document.querySelectorAll('.nav-tabs .nav-tab-btn')[0].classList.add('active');
        if (autoRefreshLogsTimer) clearInterval(autoRefreshLogsTimer);
      } else {
        document.getElementById('view-admin').classList.add('active');
        document.querySelectorAll('.nav-tabs .nav-tab-btn')[1].classList.add('active');
        refreshAdminMetrics();
        refreshTelemetry();
        fetchLogs();
        if (!autoRefreshLogsTimer) {
          autoRefreshLogsTimer = setInterval(() => {
            if (currentTab === 'admin') fetchLogs();
          }, 2500);
        }
      }
    }

    function setExecutionMode(mode) {
      currentExecutionMode = mode;
      const btnInspect = document.getElementById('modeInspectBtn');
      const btnRag = document.getElementById('modeRagBtn');
      const submitBtn = document.getElementById('submitBtn');

      if (mode === 'inspect') {
        btnInspect.classList.add('active');
        btnRag.classList.remove('active');
        submitBtn.innerHTML = `<span>فحص واختبار</span><span>⚡</span>`;
      } else {
        btnRag.classList.add('active');
        btnInspect.classList.remove('active');
        submitBtn.innerHTML = `<span>توليد بالـ RAG الكامل</span><span>📖</span>`;
      }
    }

    async function loadBenchmarks() {
      try {
        const res = await fetch('/api/benchmarks');
        const categories = await res.json();
        const container = document.getElementById('benchmarksList');
        
        container.innerHTML = categories.map(cat => `
          <div style="background: var(--bg-surface); border: 1px solid var(--border-color); border-radius: 10px; padding: 0.8rem;">
            <div style="font-weight: 700; color: var(--gold-light); font-size: 0.9rem; margin-bottom: 0.5rem;">
              <span>${cat.icon}</span> ${cat.title}
            </div>
            <div style="display: flex; flex-direction: column; gap: 0.4rem;">
              ${cat.queries.map(q => `
                <div onclick="selectQuery('${q.q.replace(/'/g, "\\\\'")}')" style="background: rgba(0,0,0,0.3); padding: 0.45rem 0.6rem; border-radius: 6px; font-size: 0.8rem; cursor: pointer; border: 1px solid transparent; transition: all 0.2s;" onmouseover="this.style.borderColor='var(--gold)'" onmouseout="this.style.borderColor='transparent'">
                  <div style="color: #e6edf3;">${q.q}</div>
                  <div style="font-size: 0.7rem; color: var(--text-muted); margin-top: 0.2rem;">${q.tag}</div>
                </div>
              `).join('')}
            </div>
          </div>
        `).join('');
      } catch (e) {
        console.error("Failed to load benchmarks", e);
      }
    }

    function selectQuery(text) {
      const input = document.getElementById('queryInput');
      input.value = text;
      document.getElementById('queryForm').dispatchEvent(new Event('submit'));
    }

    async function handleQuerySubmit(e) {
      e.preventDefault();
      const input = document.getElementById('queryInput');
      const btn = document.getElementById('submitBtn');
      const panel = document.getElementById('resultsPanel');
      const respMode = document.getElementById('responseModeSelect').value;
      const query = input.value.trim();

      if (!query) return;

      btn.disabled = true;
      const loadingText = currentExecutionMode === 'full_rag' ? 'جاري البحث وتوليد الإجابة بالـ RAG...' : 'جاري تحليل وتوجيه المسار المعماري...';
      btn.innerHTML = `<span class="spinner"></span><span>جاري المعالجة...</span>`;
      
      panel.innerHTML = `
        <div class="card" style="text-align: center; padding: 3.5rem;">
          <div class="spinner" style="width: 36px; height: 36px; border-width: 4px; border-top-color: var(--gold); margin-bottom: 1rem;"></div>
          <p style="color: var(--gold-light); font-weight: 700; font-size: 1.1rem;">${loadingText}</p>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-top: 0.4rem;">استدعاء محرك زاد الذكي (Classifier -> Retrieval -> LLM)</p>
        </div>
      `;

      try {
        const res = await fetch('/api/pipeline/execute', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ 
            query: query,
            execution_mode: currentExecutionMode,
            response_mode: respMode
          })
        });

        if (!res.ok) throw new Error("Pipeline execution failed");
        const data = await res.json();
        renderResults(data);
      } catch (err) {
        panel.innerHTML = `
          <div class="card" style="border-color: var(--rose);">
            <h3 style="color: var(--rose);">حدث خطأ أثناء معالجة الاستعلام</h3>
            <p style="color: var(--text-muted); margin-top: 0.5rem;">${err.message}</p>
          </div>
        `;
      } finally {
        btn.disabled = false;
        btn.innerHTML = currentExecutionMode === 'full_rag' ? `<span>توليد بالـ RAG</span><span>📖</span>` : `<span>فحص واختبار</span><span>⚡</span>`;
      }
    }

    function renderWaterfallAndTimelineHtml(steps, totalLatency) {
      if (!steps || steps.length === 0) return '';

      const segmentsHtml = steps.map(s => {
        const pct = s.percentage || 0;
        const colorClass = `seg-${s.step_id}`;
        const showText = pct >= 8 ? `${pct}%` : '';
        return `
          <div class="waterfall-segment ${colorClass}" style="width: ${pct}%;" title="${s.name}: ${s.latency_ms} ms (${pct}%)">
            ${showText}
          </div>
        `;
      }).join('');

      const tableRowsHtml = steps.map(s => {
        return `
          <tr>
            <td style="font-weight: 700;">
              <span style="margin-left: 0.4rem;">${s.icon || '⚡'}</span>
              <span>${s.name}</span>
            </td>
            <td><span style="font-family: var(--font-mono); font-size: 0.75rem; color: var(--gold-light);">${s.engine || '-'}</span></td>
            <td style="color: var(--text-muted); max-width: 280px; font-size: 0.78rem;">${s.output_summary || '-'}</td>
            <td style="font-family: var(--font-mono); font-weight: 700; color: #34d399;">${s.latency_ms} ms</td>
            <td style="font-family: var(--font-mono); font-weight: 700; color: var(--gold);">${s.percentage}%</td>
            <td><span class="badge ${s.status === 'SUCCESS' ? 'badge-success' : 'badge-error'}">${s.status}</span></td>
          </tr>
        `;
      }).join('');

      return `
        <div class="waterfall-container">
          <div class="waterfall-title">
            <span>⏱️ مخطط الشلال الزمني لتفكيك سرعة المراحل (Waterfall Latency Breakdown)</span>
            <span style="font-family: var(--font-mono); color: #34d399; font-size: 0.85rem;">إجمالي زمن الاستجابة: ${totalLatency} ms</span>
          </div>
          
          <div class="waterfall-bar">
            ${segmentsHtml}
          </div>

          <div style="overflow-x: auto;">
            <table class="timeline-table">
              <thead>
                <tr>
                  <th>المرحلة المعمارية</th>
                  <th>المحرك / المزود</th>
                  <th>البيانات والمخرجات</th>
                  <th>الزمن (ms)</th>
                  <th>النسبة %</th>
                  <th>الحالة</th>
                </tr>
              </thead>
              <tbody>
                ${tableRowsHtml}
              </tbody>
            </table>
          </div>
        </div>
      `;
    }

    function renderResults(data) {
      const panel = document.getElementById('resultsPanel');
      const c = data.classification;
      const p = data.performance;

      let routingHtml = '';
      if (data.mongo_routes && data.mongo_routes.length > 0) {
        routingHtml = `
          <div style="margin-top: 1.2rem;">
            <h4 style="font-size: 0.88rem; color: #a7f3d0; margin-bottom: 0.5rem;">🗄️ مسارات قواعد بيانات MongoDB المستهدفة:</h4>
            <div style="display: flex; flex-wrap: wrap; gap: 0.6rem;">
              ${data.mongo_routes.map(r => `
                <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); padding: 0.4rem 0.8rem; border-radius: 8px; font-size: 0.8rem; color: #34d399;">
                  <strong>${r.db_name}.${r.collection}</strong> (${r.cluster_env})
                </div>
              `).join('')}
            </div>
          </div>
        `;
      }

      let mainBodyHtml = '';

      if (data.full_rag_result) {
        const rag = data.full_rag_result;
        let citationsHtml = '';
        if (rag.citations && Object.keys(rag.citations).length > 0) {
          citationsHtml = `
            <div style="margin-top: 1.2rem; background: rgba(0,0,0,0.3); border: 1px solid var(--border-color); border-radius: 12px; padding: 1rem;">
              <h4 style="color: #34d399; margin-bottom: 0.5rem;">📜 المصادر والمراجع المستخرجة (${Object.keys(rag.citations).length}):</h4>
              <div style="display: flex; flex-direction: column; gap: 0.6rem;">
                ${Object.entries(rag.citations).map(([k, cit]) => `
                  <div style="background: rgba(255,255,255,0.03); padding: 0.6rem; border-radius: 8px;">
                    <div style="font-weight: 700; color: var(--gold-light);">${cit.book_title || 'كتاب غير معروف'} - ${cit.author || ''}</div>
                    <div style="font-size: 0.78rem; color: var(--text-muted); margin-top: 0.2rem;">المذهب: ${cit.madhhab || 'عام'} | الباب: ${cit.hierarchy || 'غير محدد'} | الجزء: ${cit.part || '-'} | الصفحة: ${cit.page_id || '-'}</div>
                  </div>
                `).join('')}
              </div>
            </div>
          `;
        }

        mainBodyHtml = `
          <div style="background: rgba(0,0,0,0.3); border-radius: 12px; padding: 1.2rem; margin-top: 1rem;">
            <h4 style="color: var(--gold-light); margin-bottom: 0.8rem;">📖 الإجابة العلمية الموثقة (Full RAG Response):</h4>
            <div style="font-size: 1.05rem; line-height: 1.85;">${rag.answer}</div>
          </div>
          ${citationsHtml}
        `;
      }
      else if (data.catalog_response) {
        mainBodyHtml = `
          <div style="background: rgba(0,0,0,0.3); border-radius: 12px; padding: 1.2rem; margin-top: 1rem;">
            <h4 style="color: var(--gold-light); margin-bottom: 0.6rem;">📚 استجابة أمين مكتبة زاد الموثقة:</h4>
            <div>${data.catalog_response}</div>
          </div>
        `;
      } 
      else if (c.direct_response) {
        const isLlm = c.response_source === 'llm_generated';
        const badgeSource = isLlm 
          ? `<span style="display: inline-block; background: rgba(99, 102, 241, 0.2); color: #818cf8; border: 1px solid rgba(99, 102, 241, 0.4); padding: 0.2rem 0.6rem; border-radius: 6px; font-size: 0.72rem; font-weight: 700;">🤖 توليد ذكي سياقي (LLM Dynamic)</span>`
          : `<span style="display: inline-block; background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); padding: 0.2rem 0.6rem; border-radius: 6px; font-size: 0.72rem; font-weight: 700;">🛡️ قالب أمان احتياطي (Safety Guardrail Fallback)</span>`;

        mainBodyHtml = `
          <div style="background: rgba(0,0,0,0.3); border-radius: 12px; padding: 1.2rem; margin-top: 1rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; flex-wrap: wrap; gap: 0.4rem;">
              <h4 style="color: #818cf8; margin: 0;">⚡ الرد الفوري المباشر:</h4>
              ${badgeSource}
            </div>
            <div style="font-size: 1.05rem; line-height: 1.7;">${c.direct_response}</div>
          </div>
        `;
      } 
      else if (data.preprocessed_questions && data.preprocessed_questions.length > 0) {
        mainBodyHtml = data.preprocessed_questions.map((q, idx) => `
          <div style="background: rgba(0,0,0,0.25); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 1.2rem; margin-top: 1rem;">
            <h4 style="color: var(--cyan); margin-bottom: 0.5rem;">🔍 السؤال المستخرج [${idx + 1}]:</h4>
            <div style="font-size: 1.05rem; font-weight: 600; color: #fff; margin-bottom: 0.8rem;">${q.search_query || q.original_question}</div>
            
            ${q.metadata ? `
              <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.8rem;">
                <div style="background: rgba(255,255,255,0.03); padding: 0.6rem; border-radius: 8px;">
                  <div style="font-size: 0.75rem; color: var(--text-muted);">المذهب المستنتج</div>
                  <div style="font-weight: 700; color: #34d399;">${q.metadata.madhhab || 'عام / غير محدد'}</div>
                </div>
                <div style="background: rgba(255,255,255,0.03); padding: 0.6rem; border-radius: 8px;">
                  <div style="font-size: 0.75rem; color: var(--text-muted);">الكتاب المستهدف (source_book)</div>
                  <div style="font-weight: 700; color: var(--gold-light);">${q.metadata.source_book ? q.metadata.source_book.join(', ') : 'جميع كتب المجال'}</div>
                </div>
                <div style="background: rgba(255,255,255,0.03); padding: 0.6rem; border-radius: 8px;">
                  <div style="font-size: 0.75rem; color: var(--text-muted);">المؤلف المحدد (author)</div>
                  <div style="font-weight: 700;">${q.metadata.author ? q.metadata.author.join(', ') : 'غير محدد (بحث شامل)'}</div>
                </div>
              </div>
            ` : ''}
          </div>
        `).join('');
      }

      if (!mainBodyHtml) {
        mainBodyHtml = `
          <div style="background: rgba(0,0,0,0.3); border-radius: 12px; padding: 1.2rem; margin-top: 1rem;">
            <h4 style="color: #fbbf24; margin-bottom: 0.6rem;">⚡ استجابة النظام:</h4>
            <div style="font-size: 1.05rem;">${c.reasoning || 'السؤال يحتاج إلى توضيح أو لا يشتمل على مسألة شرعية محددة.'}</div>
          </div>
        `;
      }

      const waterfallHtml = renderWaterfallAndTimelineHtml(data.timeline_steps, p.total_latency_ms);

      panel.innerHTML = `
        <div class="card">
          <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.8rem;">
            <div>
              <span class="badge badge-info">النية: ${c.intent}</span>
              <span class="badge badge-success">المجال: ${c.domain}</span>
              <span class="badge badge-warn">${data.pipeline_step}</span>
            </div>
            <div style="display: flex; gap: 1rem; font-size: 0.82rem; color: var(--text-muted);">
              <div>وقت الاستجابة: <span style="color: #34d399; font-weight: 700;">${p.total_latency_ms} ms</span></div>
              <div>المزود والموديل: <span style="color: var(--gold-light); font-weight: 700;">${p.primary_provider.toUpperCase()} (${p.model_name})</span></div>
            </div>
          </div>

          ${mainBodyHtml}
          ${routingHtml}
          ${waterfallHtml}

          <div style="margin-top: 1.5rem;">
            <details>
              <summary style="cursor: pointer; color: var(--text-muted); font-size: 0.85rem;">عرض كائن البيانات الكامل (Raw JSON Payload)</summary>
              <pre style="background: #000; padding: 1rem; border-radius: 8px; margin-top: 0.6rem; overflow-x: auto; font-family: var(--font-mono); font-size: 0.78rem; direction: ltr; text-align: left;">${JSON.stringify(data, null, 2)}</pre>
            </details>
          </div>
        </div>
      `;
    }

    // ── Diagnostic Probes Handler ──
    async function runProbe(type) {
      const container = document.getElementById('probeResultsContainer');
      const box = document.getElementById('probeResultsBox');
      container.style.display = 'block';
      box.innerHTML = `<div style="text-align: center; padding: 1.5rem;"><span class="spinner"></span><span style="margin-right: 0.8rem;">جاري تنفيذ الفحص اللحظي...</span></div>`;

      try {
        const res = await fetch(`/api/admin/probe/${type}`, { method: 'POST' });
        const data = await res.json();
        
        if (type === 'gemini') {
          box.innerHTML = `
            <div style="display: flex; flex-direction: column; gap: 0.6rem;">
              ${data.results.map(r => `
                <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(255,255,255,0.03); padding: 0.6rem 0.8rem; border-radius: 8px;">
                  <div>
                    <strong>مفتاح #${r.key_index}</strong> (${r.masked_key}) - <span style="color: var(--text-muted);">${r.model}</span>
                  </div>
                  <div style="display: flex; align-items: center; gap: 0.8rem;">
                    <span style="font-family: var(--font-mono); font-size: 0.8rem;">${r.latency_ms} ms</span>
                    <span class="badge ${r.status === 'ACTIVE' ? 'badge-success' : 'badge-error'}">${r.status}</span>
                  </div>
                </div>
              `).join('')}
            </div>
          `;
        } else if (type === 'groq') {
          const r = data.result;
          box.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(255,255,255,0.03); padding: 0.8rem; border-radius: 8px;">
              <div>
                <strong>${r.provider}</strong> - <span style="color: var(--gold-light);">${r.model}</span>
                <div style="font-size: 0.78rem; color: var(--text-muted); margin-top: 0.3rem;">${r.message}</div>
              </div>
              <div style="display: flex; align-items: center; gap: 0.8rem;">
                <span style="font-family: var(--font-mono);">${r.latency_ms} ms</span>
                <span class="badge ${r.status === 'ACTIVE' ? 'badge-success' : 'badge-error'}">${r.status}</span>
              </div>
            </div>
          `;
        } else if (type === 'mongo') {
          box.innerHTML = `
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 0.6rem;">
              ${data.results.map(r => `
                <div style="background: rgba(255,255,255,0.03); padding: 0.6rem 0.8rem; border-radius: 8px; display: flex; justify-content: space-between; align-items: center;">
                  <div>
                    <div style="font-weight: 700; font-size: 0.85rem;">${r.title}</div>
                    <div style="font-size: 0.72rem; color: var(--text-muted);">${r.cluster_id}</div>
                  </div>
                  <div style="text-align: left;">
                    <span class="badge ${r.status === 'CONNECTED' ? 'badge-success' : 'badge-error'}">${r.status}</span>
                    <div style="font-size: 0.72rem; font-family: var(--font-mono); color: var(--text-muted); margin-top: 0.2rem;">${r.latency_ms} ms</div>
                  </div>
                </div>
              `).join('')}
            </div>
          `;
        } else if (type === 'qdrant') {
          box.innerHTML = `
            <div style="display: flex; flex-direction: column; gap: 0.6rem;">
              ${data.results.map(r => `
                <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(255,255,255,0.03); padding: 0.6rem 0.8rem; border-radius: 8px;">
                  <div>
                    <strong>${r.title}</strong> (${r.instance})
                    <div style="font-size: 0.75rem; color: #34d399; margin-top: 0.2rem;">المجموعات: ${r.collections_count} (${(r.collections || []).join(', ')})</div>
                  </div>
                  <div style="display: flex; align-items: center; gap: 0.8rem;">
                    <span style="font-family: var(--font-mono);">${r.latency_ms} ms</span>
                    <span class="badge ${r.status === 'ONLINE' ? 'badge-success' : 'badge-error'}">${r.status}</span>
                  </div>
                </div>
              `).join('')}
            </div>
          `;
        }
      } catch (err) {
        box.innerHTML = `<div style="color: var(--rose);">فشل تنفيذ الفحص: ${err.message}</div>`;
      }
    }

    // ── Admin KPIs & Telemetry ──
    async function refreshAdminMetrics() {
      try {
        const res = await fetch('/api/admin/metrics');
        const m = await res.json();
        document.getElementById('kpiTotal').innerText = m.total_requests;
        document.getElementById('kpiLatency').innerText = m.avg_latency_ms + ' ms';
        document.getElementById('kpiSuccess').innerText = m.success_rate_pct + '%';
        document.getElementById('kpiProviders').innerText = `${m.gemini_usage_count} / ${m.groq_usage_count}`;
      } catch (e) {
        console.error("Failed to load admin metrics", e);
      }
    }

    let currentTelemetryData = [];

    async function refreshTelemetry() {
      try {
        const res = await fetch('/api/admin/telemetry?limit=50');
        const list = await res.json();
        currentTelemetryData = list || [];
        const tbody = document.getElementById('telemetryTableBody');

        if (!list || list.length === 0) {
          tbody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--text-muted); padding: 2rem;">لا توجد طلبات مسجلة بعد. قم بتجربة استعلام من المختبر ليظهر هنا تلقائياً.</td></tr>`;
          return;
        }

        tbody.innerHTML = list.slice().reverse().map((r, idx) => {
          const actualIdx = list.length - 1 - idx;
          return `
            <tr onclick="openTelemetryModal(${actualIdx})" style="cursor: pointer;" title="انقر لعرض تفاصيل السؤال وكائن الـ JSON الكامل والمخطط الزمني">
              <td style="font-size: 0.78rem; color: var(--text-muted);">${r.timestamp}</td>
              <td style="font-weight: 600; max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                <span>${r.query}</span>
                <span style="margin-right: 0.4rem; font-size: 0.75rem; color: var(--gold);">🔍</span>
              </td>
              <td><span class="badge badge-info">${r.intent || 'عام'}</span> <span style="font-size: 0.78rem; color: var(--text-muted);">${r.domain || ''}</span></td>
              <td>${r.madhhab || '-'}</td>
              <td style="max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--gold-light);">${r.source_books && r.source_books.length ? r.source_books.join(', ') : 'جميع الكتب'}</td>
              <td><span style="font-size: 0.78rem;">${r.actual_provider_used || r.primary_provider}</span></td>
              <td style="font-family: var(--font-mono); font-weight: 700; color: #34d399;">${r.total_latency_ms}</td>
              <td><span class="badge ${r.status === 'SUCCESS' ? 'badge-success' : 'badge-error'}">${r.status}</span></td>
            </tr>
          `;
        }).join('');
      } catch (e) {
        console.error("Failed to load telemetry table", e);
      }
    }

    function openTelemetryModal(index) {
      const item = currentTelemetryData[index];
      if (!item) return;
      
      const modal = document.getElementById('telemetryModal');
      const modalReqId = document.getElementById('modalReqId');
      const modalBody = document.getElementById('modalContentBody');
      
      modalReqId.innerText = `ID: ${item.id} • ${item.timestamp} • النمط: ${item.execution_mode || 'inspect'}`;
      
      const rawObj = item.raw_response || item;
      const rawJsonStr = JSON.stringify(rawObj, null, 2);
      const steps = rawObj.timeline_steps || item.timeline_steps || [];
      const waterfallHtml = renderWaterfallAndTimelineHtml(steps, item.total_latency_ms);
      
      modalBody.innerHTML = `
        <!-- Query & Overview Header -->
        <div style="background: var(--bg-surface); border: 1px solid var(--border-color); border-radius: 12px; padding: 1.2rem;">
          <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.3rem;">نص السؤال:</div>
          <div style="font-size: 1.05rem; font-weight: 700; color: #fff; line-height: 1.5;">${item.query}</div>
          <div style="display: flex; flex-wrap: wrap; gap: 0.6rem; margin-top: 0.8rem;">
            <span class="badge badge-info">النية: ${item.intent || 'ISLAMIC_SCIENCE'}</span>
            <span class="badge" style="background: rgba(212,175,55,0.2); color: var(--gold-light); border: 1px solid var(--border-gold);">المجال: ${item.domain || 'فقه'}</span>
            ${item.madhhab ? `<span class="badge" style="background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.4);">المذهب: ${item.madhhab}</span>` : ''}
            <span class="badge ${item.status === 'SUCCESS' ? 'badge-success' : 'badge-error'}">${item.status}</span>
            <span class="badge" style="background: rgba(255,255,255,0.06); color: var(--text-muted);">وقت المعالجة: ${item.total_latency_ms} ms</span>
          </div>
        </div>

        ${waterfallHtml}

        <!-- JSON Viewer Section with Copy Button -->
        <div style="background: var(--bg-surface); border: 1px solid var(--border-color); border-radius: 12px; padding: 1.2rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem; flex-wrap: wrap; gap: 0.6rem;">
            <div style="font-weight: 700; font-size: 0.95rem; color: var(--gold-light); display: flex; align-items: center; gap: 0.5rem;">
              <span>📦</span>
              <span>كائن بيانات الاستجابة الكامل (Full Execution JSON Payload)</span>
            </div>
            <button id="copyJsonBtn" class="copy-btn" onclick="copyModalJson()">
              <span>📋</span>
              <span id="copyBtnText">نسخ كائن الـ JSON</span>
            </button>
          </div>
          <pre id="modalJsonCode" class="json-code-box">${escapeHtml(rawJsonStr)}</pre>
        </div>
      `;
      
      modal.style.display = 'flex';
    }

    function copyModalJson() {
      const code = document.getElementById('modalJsonCode').innerText;
      navigator.clipboard.writeText(code).then(() => {
        const btnText = document.getElementById('copyBtnText');
        btnText.innerText = 'تم النسخ بنجاح! ✓';
        btnText.style.color = '#34d399';
        setTimeout(() => {
          btnText.innerText = 'نسخ كائن الـ JSON';
          btnText.style.color = '';
        }, 2000);
      });
    }

    function closeTelemetryModal(e) {
      if (e.target.id === 'telemetryModal') {
        document.getElementById('telemetryModal').style.display = 'none';
      }
    }

    function escapeHtml(text) {
      return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    // ── Logs Console ──
    async function fetchLogs() {
      const level = document.getElementById('logLevelSelect').value;
      const search = document.getElementById('logSearchInput').value;
      try {
        const res = await fetch(`/api/admin/logs?limit=200&level=${encodeURIComponent(level)}&search=${encodeURIComponent(search)}`);
        const logs = await res.json();
        const box = document.getElementById('terminalLogsBox');
        
        if (!logs || logs.length === 0) {
          box.innerHTML = `<div style="color: #8b949e; text-align: center; padding: 2rem;">No logs available matching current filter.</div>`;
          return;
        }

        box.innerHTML = logs.map(l => `
          <div class="log-entry">
            <span class="log-time">[${l.timestamp}]</span>
            <span class="log-${l.level}">[${l.level}]</span>
            <span style="color: #8b949e;">[${l.module}:${l.line}]</span>
            <span>${l.message}</span>
          </div>
        `).join('');
      } catch (e) {
        console.error("Failed to fetch logs", e);
      }
    }

    function filterLogs() {
      fetchLogs();
    }

    async function clearLogs() {
      try {
        await fetch('/api/admin/logs', { method: 'DELETE' });
        fetchLogs();
      } catch (e) {
        console.error("Failed to clear logs", e);
      }
    }

    loadBenchmarks();
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    return HTML_CONTENT

def find_available_port(start_port: int = 8550) -> int:
    """Finds the next available TCP port starting from start_port."""
    port = start_port
    while port < start_port + 50:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
            port += 1
    return start_port

def start_dashboard():
    preferred_port = int(os.getenv("DASHBOARD_PORT", "8550"))
    port = find_available_port(preferred_port)
    url = f"http://127.0.0.1:{port}"
    print("\n" + "=" * 70, flush=True)
    print("      🚀 جاري تشغيل لوحة التحكم ومراقبة المشرف لزاد 🚀", flush=True)
    print(f"      🔗 الرابط المباشر: {url}", flush=True)
    print("=" * 70 + "\n", flush=True)
    # Browser pop-up disabled; React web app consumes this as pure API backend
    # try:
    #     webbrowser.open(url)
    # except Exception:
    #     pass
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")

if __name__ == "__main__":
    start_dashboard()
