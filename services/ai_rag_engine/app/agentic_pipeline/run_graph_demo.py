import asyncio
import sys
import os

# حل مشكلة طباعة الحروف العربية في شاشة الأوامر (Windows)
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# إجبار HuggingFace و Transformers على استخدام النسخة المحلية وعدم الاتصال بالإنترنت (يحل مشكلة Timeout)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# إضافة مسار المشروع الجذري حتى تعمل الـ imports
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from services.ai_rag_engine.app.agentic_pipeline.graph import zad_graph
from services.ai_rag_engine.app.agentic_pipeline.state import ZadAgentState

async def main():
    print("\n" + "="*50)
    print("STARTING Zad Agentic Graph")
    print("="*50)

    # 1. إعداد حالة مبدئية بسؤال تجريبي
    query = "ما حكم الصلاة في السفر؟"

    print(f"السؤال: {query}\n")
    print("يتم المعالجة الآن...\n")

    # نستخدم ainvoke لأن الـ nodes بداخلها async (مثل retrieval و generator)
    final_state = await zad_graph.ainvoke({"query": query})

    # 3. طباعة النتائج
    print("="*50)
    print("SUCCESS: اكتملت الدورة. إليك التقرير:")
    print("="*50)
    print(f"- المسار النهائي (Route): {final_state.get('route')}")
    print(f"- المجال (Domain): {final_state.get('domain')}")
    print(f"- عدد مرات البحث (Iterations): {final_state.get('iteration_count')}")
    print(f"- عدد الوثائق المسترجعة: {len(final_state.get('retrieved_docs', []))}")
    print(f"- هل النتائج كانت كافية؟: {final_state.get('is_sufficient')}")
    
    print("\nAnswer: الإجابة النهائية:")
    print(final_state.get("final_answer")[:500] + "...\n")

    print("Trace: تتبع قرارات الـ Agents:")
    for trace in final_state.get("trace", []):
        agent_name = getattr(trace, "agent_name", trace.get("agent_name") if isinstance(trace, dict) else "")
        duration = getattr(trace, "duration_seconds", trace.get("duration_seconds") if isinstance(trace, dict) else 0)
        decision = getattr(trace, "decision", trace.get("decision") if isinstance(trace, dict) else "")
        print(f"  [{agent_name}] استغرق {duration}s")
        print(f"   -> {decision}")

if __name__ == "__main__":
    asyncio.run(main())
