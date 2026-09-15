"""
graph.py
--------
بناء الـ LangGraph الرئيسي لنظام زاد الـ Agentic.

الرسم البياني (Flow):

    START
      │
      ▼
    router_node
      │
      ├─► [unsafe / chit_chat / ambiguous / system_info / out_of_domain]
      │       └─► direct_response_node ─► END
      │
      └─► [scholarly]
              └─► planner_node
                      └─► retrieval_node
                              └─► gap_analyzer_node
                                      │
                                  ┌───┴──────────┐
                                  │              │
                               [sufficient]  [not sufficient & iter < MAX]
                                  │              │
                              generator_node  planner_node (re-search)
                                  │
                                 END
"""

import logging
from typing import Literal

from langgraph.graph import StateGraph, END

from services.ai_rag_engine.app.agentic_pipeline.state import ZadAgentState, RouteType
from services.ai_rag_engine.app.agentic_pipeline.nodes.router import router_node
from services.ai_rag_engine.app.agentic_pipeline.nodes.planner import planner_node
from services.ai_rag_engine.app.agentic_pipeline.nodes.retrieval_node import retrieval_node
from services.ai_rag_engine.app.agentic_pipeline.nodes.gap_analyzer_node import (
    gap_analyzer_node,
    decide_after_gap_analysis,
)
from services.ai_rag_engine.app.agentic_pipeline.nodes.generator_node import generator_node
from services.ai_rag_engine.app.agentic_pipeline.nodes.direct_response_node import direct_response_node

logger = logging.getLogger(__name__)


# ─── دالة التوجيه بعد الـ Router ─────────────────────────────────────────────
def decide_after_router(state: ZadAgentState) -> Literal["planner", "direct_response"]:
    """
    يُقرر مسار الـ Graph بناءً على قرار الـ Router:
        - scholarly → planner
        - أي شيء آخر → direct_response
    """
    if state.route == RouteType.SCHOLARLY:
        return "planner"
    return "direct_response"


# ─── بناء الـ Graph ───────────────────────────────────────────────────────────
def build_zad_graph() -> StateGraph:
    """
    يبني ويُعيد الـ LangGraph الكامل لنظام زاد.
    استدعه مرة واحدة عند startup وخزّن النتيجة.
    """
    # نستخدم ZadAgentState كـ Schema
    # LangGraph سيتولى تحديث الحقول وتطبيق الـ Reducers (مثل operator.add للـ trace)
    builder = StateGraph(ZadAgentState)

    # ── إضافة العُقد ─────────────────────────────────────────────────────────
    builder.add_node("router",          router_node)
    builder.add_node("planner",         planner_node)
    builder.add_node("retrieval",       retrieval_node)
    builder.add_node("gap_analyzer",    gap_analyzer_node)
    builder.add_node("generator",       generator_node)
    builder.add_node("direct_response", direct_response_node)

    # ── نقطة البداية ─────────────────────────────────────────────────────────
    builder.set_entry_point("router")

    # ── الحواف الشرطية (Conditional Edges) ───────────────────────────────────
    builder.add_conditional_edges(
        "router",
        decide_after_router,
        {
            "planner":         "planner",
            "direct_response": "direct_response",
        }
    )

    builder.add_conditional_edges(
        "gap_analyzer",
        decide_after_gap_analysis,
        {
            "generator": "generator",
            "retrieval": "retrieval",     # إعادة البحث مباشرة لتجنب مسح الـ Queries بواسطة الـ Planner
        }
    )

    # ── الحواف الثابتة (Fixed Edges) ─────────────────────────────────────────
    builder.add_edge("planner",         "retrieval")
    builder.add_edge("retrieval",       "gap_analyzer")
    builder.add_edge("generator",       END)
    builder.add_edge("direct_response", END)

    return builder.compile()


# ─── Singleton ────────────────────────────────────────────────────────────────
zad_graph = build_zad_graph()
logger.info("[ZadGraph] Agentic Graph compiled successfully.")
