"""
test_pipeline.py
----------------
Interactive & Automated Test Script for Zad-AI RAG Preprocessing & Routing Architecture.
Run this script directly:
    python test_pipeline.py
"""

import sys
import os
import asyncio
from pathlib import Path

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

# Load .env (local project .env highest priority)
from dotenv import load_dotenv
local_env = services_path / ".env"
zad_ai_env = Path(r"E:\AI\AI-Code\ML Codes\Graduation Project Zad\Zad-AI\services\ai_rag_engine\.env")

if local_env.exists():
    load_dotenv(dotenv_path=local_env, override=True)
elif zad_ai_env.exists():
    load_dotenv(dotenv_path=zad_ai_env, override=True)
else:
    load_dotenv()

# ── Imports ──────────────────────────────────────────────────────────────────
from services.ai_rag_engine.app.pipeline.preprocessing.domain_classifier import ZadClassifier
from services.ai_rag_engine.app.pipeline.preprocessing.catalog_manager import catalog_manager
from services.ai_rag_engine.app.pipeline.preprocessing.question_preprocessing.query_preprocessor import QueryPreprocessor


async def process_single_query(query: str, classifier: ZadClassifier, preprocessor: QueryPreprocessor):
    print("\n" + "═" * 70)
    print(f"🔹 سؤال المستخدم: {query}")
    print("─" * 70)
    
    # الخطوة 1: الفحص والتصنيف الفوري (ZadClassifier)
    classification = await classifier.classify_query(query=query)
    intent = classification.intent
    domain = classification.domain
    print(f"📌 النية المكتشفة (Intent) : {intent}")
    print(f"📌 المجال المكتشف (Domain) : {domain or 'غير محدد'}")
    
    # الخطوة 2: التوجيه
    if intent == "CATALOG_INQUIRY":
        print("\n📚 [مسار استعلام الفهرس الموثق - CatalogManager (Gemini/Groq)]:")
        print("جاري مراجعة قائمة الكتب والمؤلفين الفعلية...")
        answer = await catalog_manager.answer_inquiry(query=query)
        print(f"الرد:\n{answer}")
        
    elif intent in ["GREETING", "APP_CAPABILITIES", "OUT_OF_SCOPE", "AMBIGUOUS"]:
        print(f"\n⚡ [مسار الرد المباشر الفوري السريع (بدون RAG)]:")
        print(f"الرد:\n{classification.direct_response}")
        
    elif intent == "ISLAMIC_SCIENCE":
        print("\n🔍 [مسار معالجة المسائل الشرعية والبحث التراثي (Gemini/Groq)]:")
        selected_domain = domain or "فقه"
        prep_result = await preprocessor.process_query(user_input=query, domain=selected_domain)
        print(f"عدد الأسئلة المستخرجة: {prep_result.total_questions}")
        for i, q in enumerate(prep_result.questions, 1):
            print(f"  [{i}] صيغة البحث التراثية (search_query): {q.search_query}")
            if q.metadata:
                print(f"      • المذهب (madhhab)      : {q.metadata.madhhab}")
                print(f"      • الكتاب (source_book)  : {q.metadata.source_book}")
                print(f"      • المؤلف (author)       : {q.metadata.author}")
                print(f"      • الباب الفقهي (kitab)  : {q.metadata.kitab}")
    print("═" * 70)


async def main():
    classifier = ZadClassifier()
    preprocessor = QueryPreprocessor()
    
    print("\n" + "█" * 70)
    print("      🚀 مرحباً بك في سكريبت اختبار معمارية زاد الذكية 🚀      ")
    print("█" * 70)
    
    # ── تشغيل الاختبارات الآلية النموذجية ─────────────────────────────────────
    sample_queries = [
        ("السلام عليكم ورحمة الله وبركاته، كيف حالكم؟", "1. تحية مجردة (GREETING)"),
        ("هل كتاب المغني لابن قدامة متوفر في مكتبة زاد؟", "2. استعلام عن كتاب موجود (CATALOG_INQUIRY)"),
        ("هل كتاب الفقه على المذاهب الأربعة للجزيري موجود عندكم؟", "3. استعلام عن كتاب غير موجود واقتراح البدائل (CATALOG_INQUIRY)"),
        ("من هو الإمام النووي ومتى توفي وما هي أهم مصنفاته؟", "4. سؤال ترجمة وسيرة عالم (ISLAMIC_SCIENCE -> التاريخ)"),
        ("لو سمحت ما هي شروط الصلاة في كتاب الروض المربع؟", "5. مسألة فقهية في كتاب مذهبي (ISLAMIC_SCIENCE -> فقه)"),
        ("عايز كود بايثون أعمل بيه شات بوت على تليجرام", "6. سؤال برمجي خارج التخصص (OUT_OF_SCOPE)"),
    ]
    
    print("\nهل تود تشغيل الاختبارات النموذجية أولاً؟ (اضغط Enter للتشغيل التلقائي، أو اكتب n للدخول فوراً في الوضع التفاعلي)")
    choice = input("اختيارك [Y/n]: ").strip().lower()
    
    if choice != "n":
        for q, title in sample_queries:
            print(f"\n▶ جاري تشغيل: {title}")
            await process_single_query(q, classifier, preprocessor)
            await asyncio.sleep(0.5)
            
    # ── الوضع التفاعلي المباشر ────────────────────────────────────────────────
    print("\n" + "━" * 70)
    print("✨ الآن يمكنك تجربة أي سؤال بنفسك مباشرة! (اكتب exit للخروج)")
    print("━" * 70)
    
    while True:
        try:
            user_input = input("\n📝 أدخل سؤالك هنا: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "خروج"]:
                print("\nوداعاً! تم إنهاء الاختبار بنجاح. ✨\n")
                break
                
            await process_single_query(user_input, classifier, preprocessor)
        except (KeyboardInterrupt, EOFError):
            print("\nتم إنهاء الاختبار.")
            break


if __name__ == "__main__":
    asyncio.run(main())
