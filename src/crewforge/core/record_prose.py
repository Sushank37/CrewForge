"""Conservative checks on independently releasable record propositions."""

import re

_DANGLING = re.compile(
    r"\b(?:(?:and|or|because|although|unless|if|while|whereas|whether)"
    r"|(?:when|where|since)\s+(?:the|a|an|this|that)|(?:the|an))$",
    re.IGNORECASE,
)
_GENDERED = re.compile(
    r"\b(?:he|him|his|himself|she|her|hers|herself|Mr|Mrs|Ms|Miss|sir|madam)\b",
    re.IGNORECASE,
)
_NAMED_ROLE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:is|was)\s+(?:a|an|the)\s+"
    r"([a-z]+(?:[- ][a-z]+){0,2})(?=[,.;]|$)"
)


def unfinished_proposition(text: str, record_text: str = "") -> bool:
    """Flag visibly open clauses. Terminal sentence punctuation is optional."""
    clean = text.strip().rstrip('”"’\'').strip()
    if clean.endswith((",", ";", ":", "…", "...", "—", "–")):
        return True
    ending = clean.rstrip(".?!").rstrip()
    if _DANGLING.search(ending):
        return True
    # A bare short prefix after a quantity is actionable only when the sources
    # supply a longer word and never use the short form (including real units).
    tail = re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten) ([a-z]{2})$", ending)
    if not tail or tail[1] in {"am", "cm", "ft", "hr", "in", "kg", "km", "lb", "mg",
                               "ml", "mm", "ms", "oz", "pm", "yd"}:
        return False
    words = set(re.findall(r"[a-z]+", record_text.casefold()))
    return tail[1] not in words and any(
        word.startswith(tail[1]) and len(word) > len(tail[1]) + 1 for word in words
    )


def without_trailing_fragment(text: str, record_text: str = "") -> str:
    """Preserve preceding sentences before a visibly truncated final clause."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    while parts and unfinished_proposition(parts[-1], record_text):
        parts.pop()
    return " ".join(parts).strip()


def unsupported_record_attribute(text: str, record_text: str) -> str | None:
    """Guard explicit personal descriptions without inferring identity from names."""
    records = re.split(r"[.!?]\s+|\n+", record_text)
    if _GENDERED.search(text) and not any(
        text.strip().rstrip(".!?").casefold() in passage.casefold() for passage in records
    ):
        return "A gendered personal reference is not stated in the cited records."
    for match in _NAMED_ROLE.finditer(text):
        name, role = match.groups()
        if not re.search(rf"\b{re.escape(name)}\b", record_text):
            continue
        role_words = role.split()
        if not role_words or role_words[0] in {
            "only", "sole", "first", "last", "next", "valid", "current", "other", "second",
        }:
            continue
        if not any(
            re.search(rf"\b{re.escape(name)}\b", passage)
            and re.search(rf"\b{re.escape(role)}s?\b", passage, re.I)
            for passage in records
        ):
            return f"The assigned role for {name} is not stated in the cited records."
    return None
