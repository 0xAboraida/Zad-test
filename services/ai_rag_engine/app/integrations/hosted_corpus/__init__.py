"""Provider-neutral hosted corpus retrieval path."""

from .genres import (
    BOOK_GENRES,
    GENRE_LABELS,
    GENRE_SLUGS,
    MAX_GENRES_PER_REQUEST,
    genre_label,
    list_book_genres,
    normalize_genres,
)
from .models import HostedPage, HostedPassage, HostedPassageDetail
from .provider import (
    HostedCorpusAuthError,
    HostedCorpusError,
    HostedCorpusProvider,
    HostedCorpusRateLimitError,
    HostedCorpusRequestError,
    QafHostedCorpusProvider,
)
from .service import (
    ENGINE_NAME,
    RETRIEVAL_MODE_NAME,
    HostedCorpusRetriever,
    build_hosted_window,
    close_hosted_corpus_client,
    create_hosted_corpus_provider,
    get_hosted_corpus_retriever,
    get_hosted_corpus_status,
    is_hosted_corpus_available,
    reset_hosted_corpus_retriever,
)

__all__ = [
    "BOOK_GENRES",
    "ENGINE_NAME",
    "GENRE_LABELS",
    "GENRE_SLUGS",
    "MAX_GENRES_PER_REQUEST",
    "RETRIEVAL_MODE_NAME",
    "genre_label",
    "list_book_genres",
    "normalize_genres",
    "HostedPage",
    "HostedPassage",
    "HostedPassageDetail",
    "HostedCorpusAuthError",
    "HostedCorpusError",
    "HostedCorpusProvider",
    "HostedCorpusRateLimitError",
    "HostedCorpusRequestError",
    "HostedCorpusRetriever",
    "QafHostedCorpusProvider",
    "build_hosted_window",
    "close_hosted_corpus_client",
    "create_hosted_corpus_provider",
    "get_hosted_corpus_retriever",
    "get_hosted_corpus_status",
    "is_hosted_corpus_available",
    "reset_hosted_corpus_retriever",
]
