"""Select research using only the request, before any model or network access."""

import re
from contextvars import ContextVar
from functools import wraps

from crewforge.research.currencies import fx_intent, parse_fx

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


def request_scopes(prompt: str) -> tuple[str, str]:
    """An explicitly additional external question has its own evidence scope."""
    if RECORD_ONLY.search(prompt):
        for separator in re.finditer(
            r"(?:[.!?;]\s+|\n+|\band\s+)(?:also\s+|separately[, ]+)", prompt, re.I
        ):
            external = prompt[separator.end() :].strip()
            if not RECORD_ONLY.search(external) and (
                fx_intent(external) or EXTERNAL.search(external)
            ):
                return prompt[: separator.start()].strip(), external
    return "", prompt


def research_enabled_for(settings, prompt, reference_documents=None):
    if not settings.enable_web_research:
        return bool(
            settings.enable_live_fx
            and not reference_documents
            and not settings.reference_documents
            and parse_fx(prompt, standalone=True)
        )

    _, external = request_scopes(prompt)
    return needs_research(prompt) and (
        settings.enable_live_fx if fx_intent(external) else settings.enable_web_research
    )


def needs_research(prompt: str) -> bool:
    local, prompt = request_scopes(prompt)
    if not TRIGGER.search(prompt) and not fx_intent(prompt):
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
        if not research_enabled_for(self._settings, prompt, kwargs.get("reference_documents")):
            return await fn(self, prompt, **kwargs)
        token = live_call_limit.set(self._settings.live_max_model_calls)
        try:
            return await fn(self, prompt, **kwargs)
        finally:
            live_call_limit.reset(token)

    return run
