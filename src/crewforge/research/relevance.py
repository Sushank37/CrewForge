"""Small lexical ranking signals; never a substitute for source verification."""

import re

_STOP = frozenset(
    [
        "what",
        "who",
        "how",
        "is",
        "was",
        "were",
        "does",
        "when",
        "and",
        "for",
        "the",
        "its",
        "latest",
        "current",
        "currently",
        "today",
        "find",
        "please",
        "from",
        "of",
        "a",
        "an",
        "to",
        "in",
        "at",
        "it",
    ]
)


def terms(text):
    return {
        w
        for w in re.findall(r"[a-z]+|\d+(?:\.\d+)*", text.casefold())
        if w not in _STOP and (len(w) > 1 or w.isdigit())
    }


def relevance(query, text):
    return len(terms(query) & terms(text))
