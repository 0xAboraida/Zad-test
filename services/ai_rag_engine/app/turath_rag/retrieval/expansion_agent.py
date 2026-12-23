"""expansion_agent.py
------------------
Flexible, iterative semantic context-expansion agent for child-window retrieval.

Capabilities:
1. Reads retrieved child chunks semantically (no rigid keyword/grammar checklists).
2. Per chunk, chooses:
   - ``keep``: chunk is complete and relevant.
   - ``drop``: chunk is irrelevant / not needed for answering the question.
   - ``prev`` / ``next`` / ``both``: chunk feels cut off and needs neighbors.
3. Supports iterative **boundary-only** rounds up to ``MAX_EXPANSION_STEPS`` (default 4)
   so rounds 2..4 only inspect newly fetched edge chunks (never re-reading everything).
4. The agent is the *only* decision-maker for expansion: if all providers fail,
   chunks are kept as-is (no automatic neighbor expansion).
5. Multi-provider fallback (Groq -> Mistral -> Gemini) with a shared per-round timeout budget.
"""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.observability import flow

logger = logging.getLogger(__name__)


ExpansionDirection = Literal["keep", "drop", "prev", "next", "both"]


class ChunkExpansionDecision(BaseModel):
    """Per-chunk semantic decision made by the LLM."""

    chunk_id: str = Field(..., description="Identifier of the child chunk.")
    direction: ExpansionDirection = Field(
        "keep",
        description="keep (complete & relevant), drop (not needed), prev, next, or both.",
    )
    steps: int = Field(
        0,
        ge=0,
        description="Number of neighboring chunks to pull (0 if keep/drop; clamped by the agent).",
    )
    reason: str = Field(
        "",
        description="تقييم مختصر للمقطع: صلته بالسؤال، ثم سبب الاختيار (keep/drop/توسيع الاتجاه والعدد).",
    )


class ExpansionPlan(BaseModel):
    """Structured output returned by the agent for one round."""

    decisions: List[ChunkExpansionDecision] = Field(default_factory=list)


_EXPANSION_SYSTEM_PROMPT = """أنت مساعد بحث دقيق. مهمتك مراجعة مقاطع نصية مسترجعة بالنسبة لسؤال المستخدم وتحديد قرار لكل مقطع:

لا تتبع قواعد جامدة — اقرأ النص بفهمك الطبيعي:
- إذا كان المقطع مهماً ومكتملاً ولا ينقصه شيء لفهم ما يهم السؤال: direction="keep", steps=0.
- إذا كان المقطع غير مرتبط بالسؤال أو لن نحتاجه في الإجابة: direction="drop", steps=0.
- إذا شعرت أن الكلام ناقص أو مقطوع من قبله: direction="prev".
- إذا شعرت أن الكلام ناقص أو مقطوع من بعده: direction="next".
- إذا شعرت أنه مقطوع من الطرفين: direction="both".
- حدد steps من 1 إلى {max_steps} حسب تقديرك لمقدار النقص (ابدأ بأقل عدد كافٍ).
- لكل مقطع يجب أن تضع reason يشرح تقييمك له: هل هو مرتبط بالسؤال، وهل هو مكتمل أم ناقص، ولماذا اخترت هذا الاتجاه وهذا العدد من الخطوات. اجعل الشرح مختصرًا ومحددًا.
أعد النتيجة بصيغة JSON مطابقة للـ schema فقط."""


def _build_user_payload(
    query: str,
    chunks: List[Dict[str, Any]],
    round_num: int = 1,
) -> str:
    items = []
    for c in chunks:
        meta = c.get("metadata") or {}
        items.append(
            {
                "chunk_id": str(c.get("chunk_id") or ""),
                "book_title": meta.get("book_title", ""),
                "chapter_title": c.get("chapter_title", ""),
                "pages": (
                    f"{c.get('child_start_page') or c.get('start_page') or '?'}-"
                    f"{c.get('child_end_page') or c.get('start_page') or '?'}"
                ),
                "text": (c.get("fallback_content") or c.get("content") or "")[:1800],
            }
        )
    return json.dumps(
        {"round": round_num, "question": query, "chunks": items},
        ensure_ascii=False,
    )


def clamp_decision(
    decision: ChunkExpansionDecision,
    max_steps: int,
) -> Dict[str, Any]:
    """Normalizes and clamps an LLM decision to safe production bounds."""
    valid_dirs = ("keep", "drop", "prev", "next", "both")
    direction = decision.direction if decision.direction in valid_dirs else "keep"
    if direction in ("keep", "drop"):
        steps = 0
    else:
        steps = max(1, min(int(decision.steps or 1), max(1, int(max_steps))))
    return {
        "chunk_id": str(decision.chunk_id),
        "direction": direction,
        "steps": steps,
        "reason": (decision.reason or "").strip(),
    }


class ChildWindowExpansionAgent:
    """Decides per-chunk keep/drop/expansion across up to ``max_steps`` rounds."""

    def __init__(
        self,
        max_steps: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self.max_steps = max(
            1,
            int(max_steps if max_steps is not None else getattr(settings, "MAX_EXPANSION_STEPS", 4)),
        )
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else getattr(settings, "EXPANSION_AGENT_TIMEOUT_SECONDS", 10.0)
        )

    def _fallback_decisions(
        self,
        chunks: List[Dict[str, Any]],
        reason: str = "agent_unavailable_keep_center",
    ) -> Dict[str, Dict[str, Any]]:
        """Safe degradation: keep every chunk as-is without automatic expansion."""
        return {
            str(c.get("chunk_id") or ""): {
                "chunk_id": str(c.get("chunk_id") or ""),
                "direction": "keep",
                "steps": 0,
                "reason": reason,
            }
            for c in chunks
            if c.get("chunk_id")
        }

    def _provider_order(self) -> List[str]:
        providers: List[str] = []
        for name in (
            getattr(settings, "EXPANSION_AGENT_PROVIDER", "groq"),
            getattr(settings, "FALLBACK_PROVIDER", "groq"),
            "groq",
            "mistral",
            getattr(settings, "PRIMARY_PROVIDER", "gemini"),
            "gemini",
        ):
            clean = (name or "").strip().lower()
            if clean and clean not in providers:
                providers.append(clean)
        return providers

    async def _invoke_provider(
        self,
        provider: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Optional[ExpansionPlan]:
        # Fast-skip providers without configured API keys before importing SDKs.
        if provider == "groq" and not (
            getattr(settings, "GROQ_API_KEYS", "") or getattr(settings, "GROQ_API_KEY", "")
        ):
            return None
        if provider == "mistral" and not getattr(settings, "MISTRAL_API_KEY", ""):
            return None

        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        if provider == "groq":
            from langchain_groq import ChatGroq
            from services.ai_rag_engine.app.config.key_manager import groq_key_manager

            keys = groq_key_manager.get_all_keys()
            for idx, key in enumerate(keys, start=1):
                try:
                    llm = ChatGroq(
                        api_key=key,
                        model_name=getattr(settings, "GROQ_MODEL_NAME", settings.FALLBACK_MODEL_NAME),
                        temperature=0.0,
                        max_retries=0,
                    )
                    structured = llm.with_structured_output(ExpansionPlan)
                    return await structured.ainvoke(messages)
                except Exception as exc:
                    logger.warning("[ExpansionAgent] Groq key #%d failed: %s", idx, str(exc)[:140])
            return None

        if provider == "mistral" and getattr(settings, "MISTRAL_API_KEY", ""):
            from langchain_openai import ChatOpenAI

            try:
                llm = ChatOpenAI(
                    api_key=settings.MISTRAL_API_KEY,
                    base_url=getattr(settings, "MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
                    model=getattr(settings, "MISTRAL_MODEL_NAME", "ministral-8b-latest"),
                    temperature=0.0,
                    max_retries=0,
                )
                structured = llm.with_structured_output(ExpansionPlan)
                return await structured.ainvoke(messages)
            except Exception as exc:
                logger.warning("[ExpansionAgent] Mistral failed: %s", str(exc)[:140])
                return None

        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            from services.ai_rag_engine.app.config.key_manager import (
                gemini_key_manager,
                get_gemini_candidate_models,
                get_gemini_extra_kwargs,
            )

            keys = gemini_key_manager.get_all_keys()
            if not keys:
                return None
            models = get_gemini_candidate_models()
            for model_name in models[:2]:
                for key in keys[:2]:
                    try:
                        extra = get_gemini_extra_kwargs(key, model_name)
                        llm = ChatGoogleGenerativeAI(
                            model=model_name,
                            google_api_key=key,
                            temperature=0.0,
                            max_retries=0,
                            **extra,
                        )
                        structured = llm.with_structured_output(ExpansionPlan)
                        return await structured.ainvoke(messages)
                    except Exception as exc:
                        logger.warning(
                            "[ExpansionAgent] Gemini (%s) failed: %s",
                            model_name,
                            str(exc)[:140],
                        )
            return None

        return None

    async def decide_round(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        round_num: int = 1,
        max_steps_override: Optional[int] = None,
        timeout_override: Optional[float] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Runs one evaluation round and returns ``chunk_id -> decision``.

        ``timeout_seconds`` (or ``timeout_override``) is a single budget shared by
        the whole provider cascade for this round, not a per-provider timeout.
        If every provider fails, all chunks are kept without automatic expansion.
        """
        if not chunks:
            return {}

        step_cap = max(1, int(max_steps_override or self.max_steps))
        started = time.perf_counter()
        budget = float(timeout_override) if timeout_override is not None else self.timeout_seconds
        deadline = started + max(0.0, budget)

        system_prompt = _EXPANSION_SYSTEM_PROMPT.format(max_steps=step_cap)
        user_prompt = _build_user_payload(query, chunks, round_num=round_num)

        plan: Optional[ExpansionPlan] = None
        used_provider = "fallback"
        for provider in self._provider_order():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                logger.warning(
                    "[ExpansionAgent] round=%d budget %.1fs exhausted before provider '%s'",
                    round_num,
                    budget,
                    provider,
                )
                break
            try:
                plan = await asyncio.wait_for(
                    self._invoke_provider(provider, system_prompt, user_prompt),
                    timeout=remaining,
                )
                if plan and plan.decisions:
                    used_provider = provider
                    break
            except asyncio.TimeoutError:
                logger.warning(
                    "[ExpansionAgent] Provider '%s' timed out (round=%d, remaining=%.1fs)",
                    provider,
                    round_num,
                    remaining,
                )
            except Exception as exc:
                logger.warning("[ExpansionAgent] Provider '%s' error: %s", provider, str(exc)[:140])

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        if not plan or not plan.decisions:
            flow.note(
                f"exp-agent r{round_num} : no provider decision (budget={budget:.1f}s, "
                f"elapsed={elapsed_ms:.1f}ms) -> DEGRADED keep centres only"
            )
            logger.warning(
                "[ExpansionAgent] round=%d no provider decision -> keep centers only (%.1fms)",
                round_num,
                elapsed_ms,
            )
            return self._fallback_decisions(chunks, reason="agent_unavailable_keep_center")

        decision_map = self._fallback_decisions(chunks, reason="missing_decision_keep_center")
        for raw_dec in plan.decisions:
            clamped = clamp_decision(raw_dec, max_steps=step_cap)
            if clamped["chunk_id"] in decision_map:
                decision_map[clamped["chunk_id"]] = clamped

        needs_expansion = any(
            d["direction"] in ("prev", "next", "both") for d in decision_map.values()
        )
        flow.line(
            f"exp-agent r{round_num} : provider={used_provider} | chunks={len(chunks)} "
            f"| needs_expand={needs_expansion} | latency={elapsed_ms:.1f}ms"
        )
        chunks_by_id = {str(c.get("chunk_id") or ""): c for c in chunks}
        for chunk in chunks:
            cid = str(chunk.get("chunk_id") or "")
            dec = decision_map.get(cid) or {}
            meta = chunk.get("metadata") or {}
            book = str(meta.get("book_title") or "?")[:26]
            pages = (
                f"{chunk.get('child_start_page') or chunk.get('start_page') or '?'}-"
                f"{chunk.get('child_end_page') or chunk.get('start_page') or '?'}"
            )
            direction = dec.get("direction", "keep")
            steps = dec.get("steps", 0)
            reason = " ".join(str(dec.get("reason") or "").split())[:180] or "-"
            flow.line(
                f"  r{round_num} {cid[:34]:<34} | {direction}:{steps} | "
                f"{book} p.{pages} | تقييم: {reason}"
            )
        logger.info(
            "[ExpansionAgent] round=%d provider=%s chunks=%d needs_expand=%s latency=%.1fms decisions=%s",
            round_num,
            used_provider,
            len(chunks),
            needs_expansion,
            elapsed_ms,
            {
                k: f"{v['direction']}:{v['steps']} | {v.get('reason', '')}"
                for k, v in decision_map.items()
            },
        )
        return decision_map

    async def decide(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Backward-compatible single-round helper returning ``chunk_id -> decision``."""
        return await self.decide_round(
            query=query,
            chunks=chunks,
            round_num=1,
        )
