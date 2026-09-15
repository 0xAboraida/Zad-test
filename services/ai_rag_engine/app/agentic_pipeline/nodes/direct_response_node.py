"""
direct_response_node.py
-----------------------
عقدة الرد المباشر (Direct Response Node).

الوظيفة:
    تُستدعى للمسارات التي لا تحتاج بحثاً:
        - chit_chat
        - system_info
        - unsafe
        - ambiguous

    تأخذ الـ early_response الذي كتبه الـ Router وتضعه في final_answer.
"""

import logging
from services.ai_rag_engine.app.agentic_pipeline.state import ZadAgentState, AgentTrace

logger = logging.getLogger(__name__)


def direct_response_node(state: ZadAgentState) -> dict:
    """
    عقدة الرد المباشر.
    Input: state.early_response (كتبه الـ Router)
    Output: state.final_answer
    """
    answer = state.early_response or "أهلاً بك في زاد!"
    logger.info(
        f"[DirectResponse] route='{state.route}' | "
        f"answer_preview='{answer[:60]}...'"
    )
    return {
        "final_answer": answer,
        "trace": [AgentTrace(
            agent_name="Direct Response Node",
            decision=f"Route='{state.route}' → Direct response (no retrieval needed)",
            duration_seconds=0.0,
        )],
    }
