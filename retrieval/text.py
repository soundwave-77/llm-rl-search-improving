import re
import unicodedata

UNIT_PATTERN = r"(oz|gb|tb|kg|g|mg|ml|l|w|v|cm|mm|m|ft|in|inch|inches)"

CHAR_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\xa0", " "),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2013", "-"),
    ("\u2014", "-"),
    ("/", " "),
    ("_", " "),
)

RE_UNIT_AFTER_DIGIT = re.compile(rf"(\d)\s+{UNIT_PATTERN}\b")
RE_UNIT_BEFORE_DIGIT = re.compile(rf"\b{UNIT_PATTERN}\s+(\d)")
RE_DASHES = re.compile(r"-+")
RE_NON_ALNUM = re.compile(r"[^a-z0-9\s.+#&'\"]")
RE_WHITESPACE = re.compile(r"\s+")


def normalize_query(text: str | None) -> str:
    if text is None:
        return ""

    normalized = unicodedata.normalize("NFKC", str(text).strip()).lower()
    for source, target in CHAR_REPLACEMENTS:
        normalized = normalized.replace(source, target)

    normalized = RE_UNIT_AFTER_DIGIT.sub(r"\1\2", normalized)
    normalized = RE_UNIT_BEFORE_DIGIT.sub(r"\1\2", normalized)
    normalized = RE_DASHES.sub(" ", normalized)
    normalized = RE_NON_ALNUM.sub(" ", normalized)
    return RE_WHITESPACE.sub(" ", normalized).strip()


def normalize_for_search(text: str | None) -> str:
    return normalize_query(text)


def strip_original_query_prefix(query: str, expanded_query: str) -> str:
    normalized_query = normalize_for_search(query)
    normalized_expansion = normalize_for_search(expanded_query)
    if not normalized_query:
        return normalized_expansion
    if normalized_expansion == normalized_query:
        return ""

    prefix = f"{normalized_query} "
    if normalized_expansion.startswith(prefix):
        return normalized_expansion[len(prefix):].strip()
    return normalized_expansion


def build_expanded_search_query(query: str, expanded_query: str) -> str:
    return normalize_for_search(f"{query} {strip_original_query_prefix(query, expanded_query)}")
