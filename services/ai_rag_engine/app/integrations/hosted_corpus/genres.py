"""Neutral book-genre taxonomy used by the hosted retrieval path.

The hosted corpus groups books into fixed genre slugs. This module keeps the
canonical list and Arabic display labels in one place so API requests, admin
tooling, and future clients share the same vocabulary.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

MAX_GENRES_PER_REQUEST = 20

# (slug, Arabic label)
BOOK_GENRES: Tuple[Tuple[str, str], ...] = (
    ("creed", "العقيدة"),
    ("sects-and-refutations", "الفرق والردود"),
    ("quran-commentary", "التفسير"),
    ("quranic-sciences-and-principles-of-exegesis", "علوم القرآن وأصول التفسير"),
    ("quran-recitation-and-readings", "القراءات والتجويد"),
    ("hadith-collections", "كتب الحديث"),
    ("hadith-commentary", "شروح الحديث"),
    ("hadith-sourcing-and-indexes", "التخريج والفهارس"),
    ("hadith-defects-and-scholarly-questions", "علل الحديث والأسئلة العلمية"),
    ("hadith-sciences", "علوم الحديث"),
    ("principles-of-jurisprudence", "أصول الفقه"),
    ("legal-maxims-and-jurisprudence", "القواعد الفقهية"),
    ("logic", "المنطق"),
    ("hanafi-fiqh", "الفقه الحنفي"),
    ("maliki-fiqh", "الفقه المالكي"),
    ("shafii-fiqh", "الفقه الشافعي"),
    ("hanbali-fiqh", "الفقه الحنبلي"),
    ("general-fiqh", "الفقه العام"),
    ("fiqh-issues", "مسائل فقهية"),
    ("islamic-governance-and-judiciary", "السياسة الشرعية والقضاء"),
    ("inheritance-and-wills", "المواريث والوصايا"),
    ("fatwas", "الفتاوى"),
    ("spirituality-etiquette-and-remembrances", "الرقائق والآداب والأذكار"),
    ("prophetic-biography", "السيرة النبوية"),
    ("history", "التاريخ"),
    ("biographies-and-generations", "التراجم والطبقات"),
    ("genealogy", "الأنساب"),
    ("geography-and-travel", "الجغرافيا والرحلات"),
    ("arabic-language", "اللغة العربية"),
    ("rare-words-and-dictionaries", "غريب اللغة والمعاجم"),
    ("grammar-and-morphology", "النحو والصرف"),
    ("literature", "الأدب"),
    ("prosody-and-rhyme", "العروض والقافية"),
    ("poetry", "الشعر"),
    ("rhetoric", "البلاغة"),
    ("collected-works-and-compilations", "المجاميع والمصنفات"),
    ("bibliographies-and-guides", "الفهارس والأدلة"),
    ("medicine", "الطب"),
    ("general-books", "كتب عامة"),
    ("other-sciences", "علوم أخرى"),
)

GENRE_SLUGS: Tuple[str, ...] = tuple(slug for slug, _ in BOOK_GENRES)
GENRE_LABELS: Dict[str, str] = dict(BOOK_GENRES)
GENRE_ALIASES: Dict[str, str] = {
    **{slug: slug for slug in GENRE_SLUGS},
    **{label: slug for slug, label in BOOK_GENRES},
}


def list_book_genres() -> List[Dict[str, str]]:
    """Returns the canonical genre list for UI/admin display."""
    return [{"slug": slug, "label": label} for slug, label in BOOK_GENRES]


def normalize_genres(values: Any) -> List[str]:
    """Normalizes user/provider genre input into unique canonical slugs.

    Accepts a single string or an iterable of strings (slug or Arabic label).
    Unknown values are dropped. The result is capped at the provider limit.
    """
    if values is None:
        return []
    if isinstance(values, str):
        raw_values: Iterable[Any] = [values]
    elif isinstance(values, Iterable):
        raw_values = values
    else:
        return []

    normalized: List[str] = []
    seen = set()
    for raw in raw_values:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        slug = GENRE_ALIASES.get(text) or GENRE_ALIASES.get(text.lower())
        if not slug or slug in seen:
            continue
        seen.add(slug)
        normalized.append(slug)
        if len(normalized) >= MAX_GENRES_PER_REQUEST:
            break
    return normalized


def genre_label(slug: str) -> str:
    """Arabic display label for a slug (falls back to the slug itself)."""
    return GENRE_LABELS.get(str(slug or "").strip(), str(slug or "").strip())
