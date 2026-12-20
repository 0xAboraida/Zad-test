"""
llm_service.py
--------------
Generates the final response using the LLM.

Flow:
    1. Preparation: Prepares the citation payload and the domain-specific system prompt using the retrieved context.
    2. Generation (Primary): Streams the generation using the primary LLM (Gemini) while rotating API keys to bypass rate limits.
    3. Generation (Fallback): If all Gemini keys fail, automatically falls back to an alternative provider (OpenAI/Groq).
    4. Post-processing: Extracts the in-text citations used by the LLM (e.g., [1], [3]), filters the citations payload to only include those actually used, and sequentially renumbers them.

Why an LLM Service?
    It isolates the complexity of interacting with the LLM API, handling rate limits via key rotation,
    and managing fallback providers. Most importantly, it handles the complex logic of mapping
    what the LLM generated (citation markers) back to the actual structured citations sent to the UI.
"""

import re
import json
import logging
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from typing import AsyncGenerator, List, Any, Optional

from services.ai_rag_engine.app.models.LLM import get_llm_model, ModelType
from services.ai_rag_engine.app.config.settings import settings
from services.ai_rag_engine.app.pipeline.generation.prompt_builder import build_prompt
from services.ai_rag_engine.app.pipeline.generation.citations import (
    prepare_citations_payloads,
)
from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from services.ai_rag_engine.app.config.key_manager import (
    UserApiKeyError,
    call_gemini_with_fallbacks,
    classify_user_key_exception,
    gemini_key_manager,
    get_gemini_candidate_models,
    is_model_not_found_error,
    is_transient_gemini_error,
    is_using_user_keys,
    is_vertex_express_key,
    mark_vertex_express_key,
    redact_api_keys,
    supports_vertexai_mode,
)

logger = logging.getLogger(__name__)

# Matches ordinary citations [1] and page-qualified citations [1:17].
_CITATION_PATTERN = re.compile(r"\[(\d+)(?::(\d+))?\]")


def _citation_for_page(citation: dict, page: int) -> dict:
    """Return a citation payload pinned to one verified book page."""
    result = citation.copy()
    result.update({"page_id": page, "start_page": page, "end_page": page})
    source_url = result.get("source_url")
    if source_url:
        parsed = urlsplit(source_url)
        query = [(key, value) for key, value in parse_qsl(parsed.query) if key != "page"]
        query.append(("page", str(page)))
        result["source_url"] = urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
        )
    return result


class LLMService:
    def __init__(self):
        pass

    @staticmethod
    def _normalize_chunk_text(content_chunk: Any) -> str:
        if isinstance(content_chunk, str):
            return content_chunk
        if isinstance(content_chunk, list):
            return "".join(str(x) for x in content_chunk)
        return str(content_chunk)

    @classmethod
    async def _collect_stream_text(cls, model_instance: Any, messages: list) -> str:
        text_parts = []
        async for content_chunk in model_instance.astream(messages):
            text_parts.append(cls._normalize_chunk_text(content_chunk))
        return "".join(text_parts)

    async def _stream_with_provider(
        self, provider_name: str, messages: list
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Streams token chunks live from the specified provider and emits a final
        internal '_done' event with the full text and model instance."""
        provider = (provider_name or "").strip().lower()

        if provider == "gemini":
            byok_active = is_using_user_keys()
            all_keys = gemini_key_manager.get_all_keys()
            if byok_active and not all_keys:
                raise UserApiKeyError(*classify_user_key_exception(None))
            if not all_keys:
                all_keys = [""]

            last_e = None
            transient_failures = 0
            candidate_models = get_gemini_candidate_models()
            for attempt, key in enumerate(all_keys):
                force_modes: list[Optional[bool]] = [None]
                if key.startswith("AQ.") and supports_vertexai_mode() and not is_vertex_express_key(key):
                    force_modes.append(True)

                key_failed = False
                for model_idx, model_name in enumerate(candidate_models):
                    model_failed = False
                    for mode_idx, force_vertex in enumerate(force_modes):
                        emitted_any = False
                        collected: list[str] = []
                        current_llm_model = get_llm_model(
                            ModelType.GEMINI,
                            api_key=key,
                            force_vertex=force_vertex,
                            model_name=model_name,
                        )
                        try:
                            async for raw_chunk in current_llm_model.astream(messages):
                                delta = self._normalize_chunk_text(raw_chunk)
                                if delta:
                                    emitted_any = True
                                    collected.append(delta)
                                    yield {"event": "token", "delta": delta}
                            if force_vertex is True:
                                mark_vertex_express_key(key, True)
                            logger.info(
                                f"[LLMService] Response streamed by Gemini ({model_name}, Key #{attempt+1})"
                            )
                            yield {
                                "event": "_done",
                                "text": "".join(collected),
                                "model": current_llm_model,
                            }
                            return
                        except Exception as e:
                            if emitted_any:
                                logger.warning(
                                    f"[LLMService] Gemini stream interrupted mid-response on Key #{attempt+1}: {redact_api_keys(str(e)[:180])}"
                                )
                                yield {
                                    "event": "_done",
                                    "text": "".join(collected),
                                    "model": current_llm_model,
                                }
                                return

                            status_code, _ = classify_user_key_exception(e)
                            if mode_idx == 0:
                                last_e = e
                            # Only probe Vertex Express fallback on auth/routing rejection (401), preserving primary error
                            if mode_idx == 0 and status_code == 401 and len(force_modes) > 1:
                                continue
                            model_failed = True
                            break

                    if model_failed and last_e is not None:
                        has_next_model = model_idx + 1 < len(candidate_models)
                        if has_next_model and (
                            is_transient_gemini_error(last_e)
                            or is_model_not_found_error(last_e)
                        ):
                            logger.warning(
                                f"[LLMService] Gemini model '{model_name}' failed on Key #{attempt+1} "
                                f"({redact_api_keys(str(last_e)[:140])}); trying '{candidate_models[model_idx + 1]}'."
                            )
                            continue
                        key_failed = True
                        break

                if key_failed and last_e is not None:
                    logger.warning(
                        f"[LLMService] Gemini attempt #{attempt+1} failed: {redact_api_keys(str(last_e)[:180])}"
                    )
                    if not byok_active and (
                        is_transient_gemini_error(last_e) or is_model_not_found_error(last_e)
                    ):
                        transient_failures += 1
                        if transient_failures >= 2 and attempt + 1 < len(all_keys):
                            logger.warning(
                                "[LLMService] Multiple transient Gemini failures; switching early to fallback provider."
                            )
                            break

            if byok_active:
                status_code, err_msg = classify_user_key_exception(last_e)
                logger.warning(f"[LLMService] All user Gemini keys failed (HTTP {status_code}); skipping fallbacks.")
                raise UserApiKeyError(status_code, err_msg)

            yield {"event": "_failed", "error": last_e}
            return

        # Other providers: mistral, groq, openai
        emitted_any = False
        collected = []
        current_llm_model = None
        try:
            model_type = ModelType(provider)
            current_llm_model = get_llm_model(model_type)
            async for raw_chunk in current_llm_model.astream(messages):
                delta = self._normalize_chunk_text(raw_chunk)
                if delta:
                    emitted_any = True
                    collected.append(delta)
                    yield {"event": "token", "delta": delta}
            logger.info(f"[LLMService] Response streamed by {provider.upper()}")
            yield {"event": "_done", "text": "".join(collected), "model": current_llm_model}
        except Exception as e:
            if emitted_any:
                yield {"event": "_done", "text": "".join(collected), "model": current_llm_model}
                return
            logger.warning(f"[LLMService] Provider '{provider}' stream failed: {str(e)[:150]}")
            yield {"event": "_failed", "error": e}

    async def _try_generate_with_provider(
        self, provider_name: str, messages: list
    ) -> tuple[bool, str, Any, Optional[Exception]]:
        """
        Attempts to generate response from a specified provider (gemini, mistral, groq, openai).
        Returns (success, text, model_instance, exception).
        """
        provider = (provider_name or "").strip().lower()

        if provider == "gemini":
            byok_active = is_using_user_keys()
            all_keys = gemini_key_manager.get_all_keys()
            if byok_active and not all_keys:
                raise UserApiKeyError(*classify_user_key_exception(None))
            if not all_keys:
                all_keys = [""]
            last_e = None
            transient_failures = 0
            for attempt, key in enumerate(all_keys):
                try:
                    current_llm_model = None

                    async def _run_generation(client):
                        nonlocal current_llm_model
                        current_llm_model = client
                        return await self._collect_stream_text(client, messages)

                    generated_text = await call_gemini_with_fallbacks(
                        lambda bk, model_name, k=key: get_llm_model(
                            ModelType.GEMINI,
                            api_key=k,
                            force_vertex=bool(bk["vertexai"]) if "vertexai" in bk else None,
                            model_name=model_name,
                        ),
                        _run_generation,
                        key,
                    )
                    logger.info(
                        f"[LLMService] Response generated by Gemini (Key #{attempt+1})"
                    )
                    return True, generated_text, current_llm_model, None
                except Exception as e:
                    logger.warning(
                        f"[LLMService] Gemini attempt #{attempt+1} failed: {redact_api_keys(str(e)[:180])}"
                    )
                    last_e = e
                    if not byok_active and (is_transient_gemini_error(e) or is_model_not_found_error(e)):
                        transient_failures += 1
                        if transient_failures >= 2 and attempt + 1 < len(all_keys):
                            logger.warning(
                                "[LLMService] Multiple transient Gemini failures; switching early to fallback provider."
                            )
                            break

            if byok_active:
                status_code, err_msg = classify_user_key_exception(last_e)
                logger.warning(f"[LLMService] All user Gemini keys failed (HTTP {status_code}); skipping fallbacks.")
                raise UserApiKeyError(status_code, err_msg)

            return False, "", None, last_e

        # Other providers: mistral, groq, openai
        try:
            model_type = ModelType(provider)
            current_llm_model = get_llm_model(model_type)
            text_parts = []
            async for content_chunk in current_llm_model.astream(messages):
                if isinstance(content_chunk, str):
                    text_parts.append(content_chunk)
                elif isinstance(content_chunk, list):
                    text_parts.append("".join(str(x) for x in content_chunk))
                else:
                    text_parts.append(str(content_chunk))
            logger.info(
                f"[LLMService] Response successfully generated by {provider.upper()}"
            )
            return True, "".join(text_parts), current_llm_model, None
        except Exception as e:
            logger.warning(
                f"[LLMService] Provider '{provider}' failed: {str(e)[:150]}..."
            )
            return False, "", None, e

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Arabic text usually consumes more tokens (around 2 to 3 tokens per word)
        return max(len(text) // 4, int(len(text.split()) * 2.5))

    def _prepare_generation_context_with_mode(
        self,
        query: str,
        domain: str,
        parents: List[RetrievedParent],
        chat_history: Optional[str] = None,
        response_mode: str = "student",
    ) -> tuple[dict, Any, list, int, str, str]:
        all_citations, context_payload = prepare_citations_payloads(parents)
        system_prompt = build_prompt(
            query, domain, parents, response_mode=response_mode
        )

        messages = [SystemMessage(content=system_prompt)]
        if chat_history:
            for line in chat_history.split("\n"):
                line_str = line.strip()
                if line_str.startswith("User:"):
                    messages.append(HumanMessage(content=line_str[5:].strip()))
                elif line_str.startswith("AI:"):
                    messages.append(AIMessage(content=line_str[3:].strip()))
        messages.append(HumanMessage(content=query))

        input_tokens = self._estimate_tokens(system_prompt + query)
        logger.info(
            f"[LLMService] Starting generation for domain='{domain}' | estimated_input_tokens=~{input_tokens}"
        )

        byok_active = is_using_user_keys()
        primary_provider = "gemini" if byok_active else getattr(settings, "PRIMARY_PROVIDER", "gemini").lower()
        fallback_provider = getattr(settings, "FALLBACK_PROVIDER", "groq").lower()
        return all_citations, context_payload, messages, input_tokens, primary_provider, fallback_provider

    def _finalize_generation_output(
        self,
        full_generated_text: str,
        all_citations: dict,
        context_payload: Any,
        current_llm_model: Any,
        input_tokens: int,
        domain: str,
        response_mode: str,
    ) -> dict:
        citation_matches = list(_CITATION_PATTERN.finditer(full_generated_text))
        cited_source_ids = sorted({int(match.group(1)) for match in citation_matches})
        available_ids = [int(k.split("_")[1]) for k in all_citations.keys()]
        output_tokens = self._estimate_tokens(full_generated_text)

        try:
            lc_client = current_llm_model.get_client()
            if hasattr(lc_client, "get_num_tokens"):
                output_tokens = lc_client.get_num_tokens(full_generated_text)
        except Exception:
            pass

        if (
            hasattr(current_llm_model, "usage_metadata")
            and current_llm_model.usage_metadata
        ):
            exact_input = current_llm_model.usage_metadata.get("input_tokens")
            if exact_input:
                input_tokens = exact_input

        logger.info(
            f"      [LLMService] Generation complete | cited_ids={cited_source_ids} available_ids={sorted(available_ids)} | actual_input_tokens={input_tokens} actual_output_tokens={output_tokens}"
        )

        used_citations = {}
        if citation_matches:
            ref_mapping = {}
            replacement_by_span = {}
            for match in citation_matches:
                old_id = int(match.group(1))
                old_key = f"cit_{old_id}"
                if old_key not in all_citations:
                    continue
                requested_page = int(match.group(2)) if match.group(2) else None
                citation = all_citations[old_key]
                if requested_page is not None:
                    allowed_pages = citation.get("citation_pages") or []
                    if requested_page not in allowed_pages:
                        logger.warning(
                            "[LLMService] Rejected citation to unavailable page %s for source %s",
                            requested_page,
                            old_id,
                        )
                        replacement_by_span[match.span()] = ""
                        continue
                ref = (old_id, requested_page)
                if ref not in ref_mapping:
                    new_id = len(ref_mapping) + 1
                    ref_mapping[ref] = new_id
                    page_citation = (
                        _citation_for_page(citation, requested_page)
                        if requested_page is not None
                        else citation.copy()
                    )
                    used_citations[f"cit_{new_id}"] = page_citation
                replacement_by_span[match.span()] = f"[{ref_mapping[ref]}]"

            for match in reversed(citation_matches):
                replacement = replacement_by_span.get(match.span())
                if replacement is not None:
                    full_generated_text = (
                        full_generated_text[:match.start()]
                        + replacement
                        + full_generated_text[match.end():]
                    )
            full_generated_text = re.sub(
                r"[ \t]+([،؛,.!?؟])", r"\1", full_generated_text
            )
        elif all_citations:
            logger.warning(
                "[LLMService] No citation markers found in generated text. Falling back to sending all citations."
            )
            for idx, (key, cit_data) in enumerate(all_citations.items(), start=1):
                used_citations[f"cit_{idx}"] = cit_data.copy()

        response_dict: dict[str, Any] = {
            "answer": full_generated_text,
            "citations": used_citations,
            "domain": domain,
            "response_mode": response_mode,
        }

        if settings.RETURN_CONTEXT_CHUNKS:
            response_dict["context"] = context_payload

        return response_dict

    async def astream_response(
        self,
        query: str,
        domain: str,
        parents: List[RetrievedParent],
        chat_history: Optional[str] = None,
        response_mode: str = "student",
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Streams token chunks live as the LLM generates them, then yields 'complete'."""
        (
            all_citations,
            context_payload,
            messages,
            input_tokens,
            primary_provider,
            fallback_provider,
        ) = self._prepare_generation_context_with_mode(
            query=query,
            domain=domain,
            parents=parents,
            chat_history=chat_history,
            response_mode=response_mode,
        )

        logger.info(f"[LLMService] Attempting streaming generation with Primary Provider: '{primary_provider}'")

        done_text: Optional[str] = None
        done_model: Any = None
        primary_failed = False

        async for ev in self._stream_with_provider(primary_provider, messages):
            if ev["event"] == "token":
                yield ev
            elif ev["event"] == "_done":
                done_text = ev["text"]
                done_model = ev["model"]
            elif ev["event"] == "_failed":
                primary_failed = True

        if primary_failed or done_text is None:
            logger.warning(
                f"[LLMService] Primary provider '{primary_provider}' failed. Switching to Fallback Provider: '{fallback_provider}'"
            )
            notice = "\n\n*(عذراً، الخادم الأساسي مشغول. تم توليد الإجابة بالنموذج الإحتياطي)*\n\n"
            fb_text: Optional[str] = None
            fb_model: Any = None
            fb_err: Optional[Exception] = None
            sent_notice = False

            async for ev in self._stream_with_provider(fallback_provider, messages):
                if ev["event"] == "token":
                    if not sent_notice:
                        sent_notice = True
                        yield {"event": "token", "delta": notice}
                    yield ev
                elif ev["event"] == "_done":
                    fb_text = (notice if sent_notice else "") + ev["text"]
                    fb_model = ev["model"]
                elif ev["event"] == "_failed":
                    fb_err = ev.get("error")

            if fb_text is None:
                logger.error(
                    f"[LLMService] Both Primary ({primary_provider}) and Fallback ({fallback_provider}) failed! Error: {fb_err}",
                    exc_info=True,
                )
                yield {
                    "event": "complete",
                    "data": {
                        "answer": "عذراً، حدث خطأ في جميع نماذج الذكاء الاصطناعي، يرجى المحاولة مرة أخرى لاحقاً.",
                        "citations": {},
                        "domain": domain,
                        "response_mode": response_mode,
                    },
                }
                return

            done_text = fb_text
            done_model = fb_model

        yield {
            "event": "complete",
            "data": self._finalize_generation_output(
                full_generated_text=done_text,
                all_citations=all_citations,
                context_payload=context_payload,
                current_llm_model=done_model,
                input_tokens=input_tokens,
                domain=domain,
                response_mode=response_mode,
            ),
        }

    async def generate_response(
        self,
        query: str,
        domain: str,
        parents: List[RetrievedParent],
        chat_history: Optional[str] = None,
        response_mode: str = "student",
    ) -> dict:
        """
        Returns a single dictionary containing the full text, citations, and optionally context.
        """
        (
            all_citations,
            context_payload,
            messages,
            input_tokens,
            primary_provider,
            fallback_provider,
        ) = self._prepare_generation_context_with_mode(
            query=query,
            domain=domain,
            parents=parents,
            chat_history=chat_history,
            response_mode=response_mode,
        )

        logger.info(
            f"[LLMService] Attempting generation with Primary Provider: '{primary_provider}'"
        )
        success, full_generated_text, current_llm_model, last_exception = (
            await self._try_generate_with_provider(primary_provider, messages)
        )

        if not success:
            logger.warning(
                f"[LLMService] Primary provider '{primary_provider}' failed. Switching to Fallback Provider: '{fallback_provider}'"
            )
            fallback_success, fb_text, fb_model, fb_exception = (
                await self._try_generate_with_provider(fallback_provider, messages)
            )
            if fallback_success:
                full_generated_text = (
                    "\n\n*(عذراً، الخادم الأساسي مشغول. تم توليد الإجابة بالنموذج الإحتياطي)*\n\n"
                    + fb_text
                )
                current_llm_model = fb_model
                success = True
            else:
                logger.error(
                    f"[LLMService] Both Primary ({primary_provider}) and Fallback ({fallback_provider}) failed! Error: {fb_exception}",
                    exc_info=True,
                )
                return {
                    "answer": "عذراً، حدث خطأ في جميع نماذج الذكاء الاصطناعي، يرجى المحاولة مرة أخرى لاحقاً.",
                    "citations": {},
                }

        return self._finalize_generation_output(
            full_generated_text=full_generated_text,
            all_citations=all_citations,
            context_payload=context_payload,
            current_llm_model=current_llm_model,
            input_tokens=input_tokens,
            domain=domain,
            response_mode=response_mode,
        )


llm_service = LLMService()
