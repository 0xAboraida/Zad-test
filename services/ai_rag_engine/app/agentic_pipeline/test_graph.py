"""
test_graph.py
-------------
اختبارات لـ Agentic Pipeline.

يختبر:
    1. الـ State validation
    2. الـ Graph structure (nodes/edges)
    3. تدفق البيانات عبر الـ Graph (مع محاكاة)
    4. منطق الفلترة والـ normalization

تشغيل:
    python -m pytest services/ai_rag_engine/app/agentic_pipeline/test_graph.py -v
    أو:
    python services/ai_rag_engine/app/agentic_pipeline/test_graph.py
"""

import asyncio
import sys
import os

# ── إضافة الـ Root لمسار البحث ────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from services.ai_rag_engine.app.agentic_pipeline.state import (
    ZadAgentState,
    RouteType,
    DomainType,
    SearchFilters,
    AgentTrace,
    RetrievedDocument,
    DocumentMetadata,
)

PASS = "✅"
FAIL = "❌"


# ─────────────────────────────────────────────────────────────────────────────
# 1. اختبارات الـ State
# ─────────────────────────────────────────────────────────────────────────────
def test_state_creation():
    """يتحقق من أن الـ State يُنشأ بشكل صحيح مع القيم الافتراضية."""
    state = ZadAgentState(query="ما حكم الصلاة في السفر؟")
    assert state.query == "ما حكم الصلاة في السفر؟"
    assert state.route == RouteType.SCHOLARLY
    assert state.domain is None
    assert state.iteration_count == 0
    assert state.is_sufficient is False
    assert state.final_answer == ""
    assert state.retrieved_docs == []
    print(f"  {PASS} State creation: OK")


def test_state_route_enum():
    """يتحقق من أن الـ RouteType Enum يعمل بشكل صحيح."""
    state = ZadAgentState(query="test", route=RouteType.UNSAFE)
    assert state.route == RouteType.UNSAFE
    assert state.route == "unsafe"      # str comparison يجب أن يعمل
    print(f"  {PASS} RouteType Enum: OK")


def test_state_domain_enum():
    """يتحقق من أن الـ DomainType Enum يعمل."""
    state = ZadAgentState(query="test", domain=DomainType.FIQH)
    assert state.domain == DomainType.FIQH
    assert state.domain == "فقه"
    print(f"  {PASS} DomainType Enum: OK")


def test_state_filters():
    """يتحقق من أن SearchFilters تعمل."""
    filters = SearchFilters(madhhab="hanafi", author="ابن قدامة")
    state = ZadAgentState(query="test", filters=filters)
    assert state.filters.madhhab == "hanafi"
    assert state.filters.author == "ابن قدامة"
    print(f"  {PASS} SearchFilters: OK")


def test_state_retrieved_doc():
    """يتحقق من أن RetrievedDocument يُنشأ بشكل صحيح."""
    doc = RetrievedDocument(
        parent_id="test_id",
        content="نص الوثيقة",
        score=0.95,
        metadata=DocumentMetadata(
            domain="فقه",
            madhhab="hanafi",
            book_title="المغني",
            author="ابن قدامة",
        ),
    )
    assert doc.parent_id == "test_id"
    assert doc.score == 0.95
    assert doc.metadata.book_title == "المغني"
    print(f"  {PASS} RetrievedDocument: OK")


def test_state_trace():
    """يتحقق من أن AgentTrace يُضاف للـ State."""
    trace = AgentTrace(
        agent_name="Router Node",
        decision="Routed to scholarly",
        duration_seconds=0.5,
    )
    state = ZadAgentState(query="test", trace=[trace])
    assert len(state.trace) == 1
    assert state.trace[0].agent_name == "Router Node"
    print(f"  {PASS} AgentTrace: OK")


# ─────────────────────────────────────────────────────────────────────────────
# 2. اختبارات الـ Normalization (من mongo_router)
# ─────────────────────────────────────────────────────────────────────────────
def test_madhhab_normalization():
    """يتحقق من أن الـ normalize يُحوّل القيم العربية بشكل صحيح."""
    from services.ai_rag_engine.app.infrastructure.mongo_db.mongo_router import _normalize_madhhab
    assert _normalize_madhhab("حنفي")  == "hanafi"
    assert _normalize_madhhab("شافعي") == "shafii"
    assert _normalize_madhhab("حنبلي") == "hanbali"
    assert _normalize_madhhab("مالكي") == "maliki"
    assert _normalize_madhhab(None)    is None
    print(f"  {PASS} Madhhab normalization: OK")


def test_domain_normalization():
    """يتحقق من أن الـ domain normalize يعمل."""
    from services.ai_rag_engine.app.infrastructure.mongo_db.mongo_router import _normalize_domain
    assert _normalize_domain("فقه")       == "fiqh"
    assert _normalize_domain("الحديث")    == "hadith"
    assert _normalize_domain("علوم اللغة") == "nahw_sarf"
    assert _normalize_domain(None)        is None
    print(f"  {PASS} Domain normalization: OK")


# ─────────────────────────────────────────────────────────────────────────────
# 3. اختبارات الـ Router Node Logic
# ─────────────────────────────────────────────────────────────────────────────
def test_router_node_simulation():
    """يتحقق من أن router_node يُرجع dict بالحقول الصحيحة."""
    from services.ai_rag_engine.app.agentic_pipeline.nodes.router import router_node

    state = ZadAgentState(query="ما حكم صلاة الجماعة؟")
    state_dict = state.model_dump()

    result = router_node(state_dict)

    assert "route" in result
    assert "trace" in result
    assert len(result["trace"]) > 0
    print(f"  {PASS} Router node returns correct keys: OK")


# ─────────────────────────────────────────────────────────────────────────────
# 4. اختبارات الـ Planner Node Logic
# ─────────────────────────────────────────────────────────────────────────────
def test_planner_node_simulation():
    """يتحقق من أن planner_node يُرجع search_queries وfilters."""
    from services.ai_rag_engine.app.agentic_pipeline.nodes.planner import planner_node

    state = ZadAgentState(
        query="ما حكم الصلاة في السفر؟",
        domain=DomainType.FIQH,
        route=RouteType.SCHOLARLY,
    )

    result = planner_node(state)

    assert "search_queries" in result
    assert "filters" in result
    assert "trace" in result
    assert len(result["search_queries"]) >= 1
    print(f"  {PASS} Planner node returns correct keys: OK")


def test_planner_schema_builds_for_each_domain():
    """يتحقق من أن الـ Schema يُبنى لكل مجال."""
    from services.ai_rag_engine.app.agentic_pipeline.nodes.planner import _build_planner_schema

    for domain in [DomainType.FIQH, DomainType.HADITH, DomainType.LANGUAGE_SCIENCES]:
        schema = _build_planner_schema(domain)
        assert schema is not None
        # نتأكد أن الـ Schema Pydantic Model صحيح
        instance = schema(
            reasoning="test",
            search_queries=["test query"],
        )
        assert instance.reasoning == "test"
    print(f"  {PASS} Dynamic schema builds for all domains: OK")


# ─────────────────────────────────────────────────────────────────────────────
# 5. اختبارات الـ Gap Analyzer Logic
# ─────────────────────────────────────────────────────────────────────────────
def test_gap_analyzer_with_no_docs():
    """يتحقق من أن Gap Analyzer يُقرر إعادة البحث عندما لا يوجد docs."""
    from services.ai_rag_engine.app.agentic_pipeline.nodes.gap_analyzer_node import gap_analyzer_node

    state = ZadAgentState(
        query="ما حكم الصلاة في السفر؟",
        retrieved_docs=[],
        iteration_count=0,
    )

    result = gap_analyzer_node(state)
    assert result["is_sufficient"] is False
    print(f"  {PASS} Gap Analyzer: no docs → not sufficient: OK")


def test_gap_analyzer_max_iterations():
    """يتحقق من أن Gap Analyzer يتوقف عند الحد الأقصى."""
    from services.ai_rag_engine.app.agentic_pipeline.nodes.gap_analyzer_node import (
        gap_analyzer_node,
        MAX_ITERATIONS,
    )

    state = ZadAgentState(
        query="test",
        retrieved_docs=[],
        iteration_count=MAX_ITERATIONS,  # وصلنا للحد الأقصى
    )

    result = gap_analyzer_node(state)
    assert result["is_sufficient"] is True   # يُكمل بما عنده
    print(f"  {PASS} Gap Analyzer: max iterations → force sufficient: OK")


def test_decide_after_gap_analysis():
    """يتحقق من أن دالة التوجيه تعمل بشكل صحيح."""
    from services.ai_rag_engine.app.agentic_pipeline.nodes.gap_analyzer_node import decide_after_gap_analysis

    # حالة: كافي → generator
    state_ok = ZadAgentState(query="test", is_sufficient=True, iteration_count=1)
    assert decide_after_gap_analysis(state_ok) == "generator"

    # حالة: غير كافي → planner
    state_not_ok = ZadAgentState(query="test", is_sufficient=False, iteration_count=0)
    assert decide_after_gap_analysis(state_not_ok) == "planner"

    print(f"  {PASS} decide_after_gap_analysis routing: OK")


# ─────────────────────────────────────────────────────────────────────────────
# 6. اختبار بناء الـ Graph
# ─────────────────────────────────────────────────────────────────────────────
def test_graph_compiles():
    """يتحقق من أن الـ Graph يُبنى بدون أخطاء."""
    try:
        from services.ai_rag_engine.app.agentic_pipeline.graph import build_zad_graph
        graph = build_zad_graph()
        assert graph is not None
        print(f"  {PASS} Graph compiles without errors: OK")
    except Exception as e:
        print(f"  {FAIL} Graph compile failed: {e}")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Main Runner
# ─────────────────────────────────────────────────────────────────────────────
def run_all_tests():
    tests = [
        # State Tests
        ("State Creation",              test_state_creation),
        ("RouteType Enum",              test_state_route_enum),
        ("DomainType Enum",             test_state_domain_enum),
        ("SearchFilters",               test_state_filters),
        ("RetrievedDocument",           test_state_retrieved_doc),
        ("AgentTrace",                  test_state_trace),
        # Normalization Tests
        ("Madhhab Normalization",       test_madhhab_normalization),
        ("Domain Normalization",        test_domain_normalization),
        # Node Tests
        ("Router Node Simulation",      test_router_node_simulation),
        ("Planner Node Simulation",     test_planner_node_simulation),
        ("Planner Dynamic Schema",      test_planner_schema_builds_for_each_domain),
        # Gap Analyzer Tests
        ("Gap Analyzer No Docs",        test_gap_analyzer_with_no_docs),
        ("Gap Analyzer Max Iterations", test_gap_analyzer_max_iterations),
        ("Gap Analyzer Routing",        test_decide_after_gap_analysis),
        # Graph Tests
        ("Graph Compilation",           test_graph_compiles),
    ]

    print("\n" + "=" * 60)
    print("  🧪 Zad Agentic Pipeline - Test Suite")
    print("=" * 60)

    passed = 0
    failed = 0

    for name, fn in tests:
        print(f"\n[{name}]")
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {FAIL} FAILED: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"  Results: {PASS} {passed} passed | {FAIL} {failed} failed")
    print("=" * 60 + "\n")

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
