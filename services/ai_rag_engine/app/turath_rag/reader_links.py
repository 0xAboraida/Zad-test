"""Canonical in-app links for books published in the Zad library."""

from urllib.parse import urlencode


def build_zad_reader_url(book_id: int, page: int | None = None) -> str:
    """Build a same-origin deep link to a book/page in the Zad reader."""
    params = {"book": int(book_id)}
    if page is not None and int(page) > 0:
        params["page"] = int(page)
    return f"/library?{urlencode(params)}"
