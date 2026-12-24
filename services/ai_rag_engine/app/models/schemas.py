from pydantic import BaseModel, Field
from typing import Optional, List, Literal, Dict, Union


class ChatRequest(BaseModel):
    """Request body for the /stream and /ask endpoints."""

    session_id: Optional[Union[int, str]] = Field(None, description="Unique ID for the conversation session (int or UUID string).")
    query: str = Field(..., description="The user's current question.")
    domain: int = Field(
        ...,
        ge=0,
        le=8,
        description="0: Auto | 1: فقه | 2: العقيدة | 3: السيرة | 4: التفسير | 5: الحديث | 6: علوم القران | 7: التاريخ | 8: علوم اللغه",
    )
    response_mode: Optional[str] = Field(
        default="student",
        description="Response style mode: 'student' (Detailed academic), 'student_concise' (Focused academic), 'simple' (General public), 'summary' (Concise points)"
    )
    preferred_engine: Optional[str] = Field(
        default=None,
        description="Optional engine override: 'auto', 'turath', 'mongo', or 'hosted_corpus'. Defaults to global runtime mode."
    )
    retrieval_mode: Optional[str] = Field(
        default=None,
        description="Optional retrieval override: 'parent' (legacy), 'child_windows', or 'hosted_passages'. Defaults to global runtime mode."
    )
    book_id: Optional[int] = Field(
        default=None,
        description="Optional Turath book id filter (used by reading-assistant book scope)."
    )
    genres: Optional[List[str]] = Field(
        default=None,
        max_length=20,
        description=(
            "Optional book-genre slugs (max 20) restricting retrieval on the hosted path. "
            "Accepted slugs are listed by GET /api/v1/admin/engine/genres. "
            "Ignored by legacy engines."
        ),
    )
    source_scope: Optional[str] = Field(
        default=None,
        description="Optional retrieval source scope: 'salafi_dawah' selects the Salafi Da'wah collection (requires ENABLE_SALAFI_DAWAH)."
    )
    user_api_keys: Optional[List[str]] = Field(
        default=None,
        exclude=True,
        description="Optional request-scoped user Gemini API keys (prefer X-Gemini-Api-Keys header).",
    )


class ValidateKeysRequest(BaseModel):
    """Request body for testing one or more Google AI Studio Gemini API keys."""

    keys: List[str] = Field(..., min_length=1, max_length=15)


class KeyValidationItem(BaseModel):
    """Sanitized validation status for a single user API key (never returns raw key)."""

    key_hint: str
    status: Literal["valid", "quota_exceeded", "invalid", "error"]
    is_valid: bool
    message: str


class ValidateKeysResponse(BaseModel):
    """Batch validation result for user Gemini keys."""

    results: List[KeyValidationItem]


class HierarchyInfo(BaseModel):
    kitab: Optional[str] = None
    sections: Optional[List[str]] = []


class CitationDict(BaseModel):
    """Final citation structure.

    v2 additive fields (all optional, backward compatible):
    book_id, start_page, end_page, snippet, full_text, chunk_id, parent_id, engine, source_type.
    """
    book_title: Optional[str] = None
    madhhab: Optional[str] = None
    author: Optional[str] = None
    author_death: Optional[str] = None
    total_parts: Optional[int] = None
    part: Optional[str] = None
    page_id: Optional[int] = None
    hierarchy: Optional[str] = None
    source_url: Optional[str] = None
    # --- v2 additive fields ---
    book_id: Optional[int] = None
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    snippet: Optional[str] = None
    full_text: Optional[str] = None
    chunk_id: Optional[str] = None
    parent_id: Optional[str] = None
    engine: Optional[str] = None
    source_type: Optional[str] = None
    source: Optional[str] = None
    date: Optional[str] = None
    tags: Optional[List[str]] = None
    citation_pages: Optional[List[int]] = None
    citation_id: Optional[str] = None
    paragraph_index: Optional[int] = None
    source_index: Optional[int] = None


class CitationParagraph(BaseModel):
    """One natural-language paragraph and the JSON citation IDs attached to it."""

    index: int
    text: str
    citation_ids: List[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Final response structure."""

    answer: str
    citation_schema_version: Optional[str] = None
    paragraphs: Optional[List[CitationParagraph]] = None
    citations: Optional[Dict[str, CitationDict]] = Field(default=None)
    context: Optional[List[dict]] = Field(default=None)
    engine_used: Optional[str] = Field(default=None, description="The RAG engine that answered the query ('turath', 'mongo', 'hosted_corpus', or 'mongo (fallback)')")
    retrieval_mode_used: Optional[str] = Field(default=None, description="Retrieval path actually used: 'parent', 'child_windows', or 'hosted_passages'")
