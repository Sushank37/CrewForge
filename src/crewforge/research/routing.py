"""Select research using only the request, before any model or network access."""

import re
from contextvars import ContextVar
from functools import wraps

live_call_limit: ContextVar[int | None] = ContextVar("live_call_limit", default=None)

TRIGGER = re.compile(
    r"\b(today|tomorrow|now|latest|current(?:ly)?|prices?|rates?|convert|weather|forecast|"
    r"news|who (?:is|currently)|how much is|exchange rate)\b",
    re.I,
)
RECORD_ONLY = re.compile(
    r"\b(?:us(?:e|ing)|from|based on|rely on)\s+(?:(?:only|solely)\s+)?"
    r"(?:the |these |my |our )?"
    r"(?:supplied|provided|attached|enclosed|following|these records|records)"
    r"|\b(?:records?|documents?) only\b",
    re.I,
)
EXTERNAL = re.compile(
    r"\b(?:web|external sources?|exchange rates?|news|weather|forecast|market price|"
    r"look up|search online|who (?:is|currently)|currency|"
    r"(?-i:[A-Z]{3}) (?:to|in) (?-i:[A-Z]{3}))\b",
    re.I,
)
INVENTORY = re.compile(r"\b(?:flights?|airfares?|airline tickets?)\b", re.I)


def needs_research(prompt: str) -> bool:
    if not TRIGGER.search(prompt):
        return False
    if RECORD_ONLY.search(prompt):
        # An explicit outside lookup in a mixed request is still actionable.
        return bool(EXTERNAL.search(prompt)) and not bool(
            re.search(
                r"\b(?:only|solely) (?:the |these )?"
                r"(?:provided|supplied|attached|records|documents)",
                prompt,
                re.I,
            )
        )
    return True


def bounded_live_run(fn):
    @wraps(fn)
    async def run(self, prompt, **kwargs):
        if not self._settings.enable_live_tools or not needs_research(prompt):
            return await fn(self, prompt, **kwargs)
        token = live_call_limit.set(self._settings.live_max_model_calls)
        try:
            return await fn(self, prompt, **kwargs)
        finally:
            live_call_limit.reset(token)

    return run
