"""Deterministic indexing for a single-agent-equivalent prose draft."""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

from crewforge.schemas import ArithmeticRequest

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*“\[])")
_SOURCE = re.compile(r"\b(?:doc|up)_\d+\b", re.I)
_CITATION = re.compile(r"(?<=\s)[\[(]((?:\s*(?:doc|up)_\d+\s*[,;–—-]?)+)[\])]", re.I)
_QUOTATION = re.compile(r'["“]([^"”\n]+)["”]')
_SUBQUESTION = re.compile(
    r",?\s+and\s+(?=(?:tell|state|show|explain|identify|determine|give|list|compare|"
    r"calculate|describe|recommend|specify|report|check)\b)", re.I,
)
_FORMAT_ONLY = re.compile(r"(?:use (?:only |the )?(?:supplied |attached |provided )?records|"
                          r"cite (?:your|the) (?:records|conclusions))\b", re.I)
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_MONTH_WORD = "|".join(_MONTHS + tuple(m[:3] for m in _MONTHS))
_DATE = re.compile(
    rf"(?P<iso>\b20\d{{2}}-\d{{2}}-\d{{2}}\b)|"
    rf"\b(?P<day>\d{{1,2}})\s+(?P<month>{_MONTH_WORD})(?:\s+(?P<year>20\d{{2}}))?\b",
    re.I,
)
_TIME = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_ORDER = re.compile(r"\b(before|after|earlier than|later than)\b", re.I)
_HYPOTHETICAL = re.compile(r"\b(?:if|unless|not|never|could|may|would)\b", re.I)
_EXACT_RESULT = re.compile(r"(?:=|≈|\b(?:is|gives|equals)\b)\s*\$?([−-]?\d[\d,.]*)", re.I)


def split_draft(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Keep sentence order. A paragraph citation supplies context to its sentences."""
    claims = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d+\.)\s)", text.strip()):
        block = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", block).strip()
        if not block:
            continue
        refs = tuple(dict.fromkeys(
            ref.casefold() for ref in _SOURCE.findall(" ".join(_CITATION.findall(block)))
        ))
        prose = _CITATION.sub("", block)
        for sentence in _SENTENCE.split(prose):
            if sentence.strip():
                claims.append((sentence.strip(), refs))
    return claims


def request_items(prompt: str) -> list[str]:
    """Retain explicit instructions rather than inferring completeness from one link."""
    items = []
    for sentence, _ in split_draft(prompt):
        if _FORMAT_ONLY.match(sentence.strip()):
            continue
        items.extend(part.strip() for part in _SUBQUESTION.split(sentence) if part.strip())
    return list(dict.fromkeys(items)) or [prompt]


def exact_passage_quotes(
    text: str, refs: tuple[str, ...], passages: list[tuple[str, str]],
) -> list[tuple[int, str]]:
    """Only attest literal text from the draft in an unambiguous source passage."""
    candidate_quotes = [text.strip(), *_QUOTATION.findall(text)]
    result = []
    for quote in candidate_quotes:
        matches = [i for i, (ref, passage) in enumerate(passages, 1)
                   if (not refs or ref in refs) and quote in passage]
        if quote and len(quote) <= 360 and len(matches) == 1:
            result.append((matches[0], quote))
    return list(dict.fromkeys(result))


def quotation_missing(text: str, refs: list[str], passages: list[tuple[str, str]]) -> bool:
    """Detect literal source quotations absent from the named records."""
    if not refs or not re.search(r"\b(?:says|states|reads|records|quotes)\b", text, re.I):
        return False
    cited = [passage for document, passage in passages if document in refs]
    joined = " ".join(cited)
    return bool(cited) and any(quote not in joined for quote in _QUOTATION.findall(text))


def computation_for(text: str, computations: list[ArithmeticRequest]) -> ArithmeticRequest | None:
    displayed = set()
    for value in _EXACT_RESULT.findall(text):
        try:
            displayed.add(Decimal(value.rstrip(".").replace(",", "").replace("−", "-")))
        except InvalidOperation:
            continue
    matching = []
    for request in computations:
        try:
            if Decimal(str(request.proposed_result).replace(",", "")) in displayed:
                matching.append(request)
        except InvalidOperation:
            continue
    return matching[0] if len(matching) == 1 else None


def _timestamps(text: str, year: int) -> dict[str, set[datetime]]:
    times: dict[str, set[datetime]] = {}
    dates = list(_DATE.finditer(text))
    for index, day in enumerate(dates):
        stop = dates[index + 1].start() if index + 1 < len(dates) else len(text)
        nearby = [at for at in _TIME.finditer(text, day.end(), stop)]
        prefix = text[max(0, day.start() - 42):day.start()]
        time_before = list(_TIME.finditer(prefix))
        if time_before:
            preceding = time_before[-1]
            gap = prefix[preceding.end():].strip()
            if (
                re.fullmatch(r"(?:(?:UTC|signature|entry|signed|recorded|on)\s*)*", gap, re.I)
                and (not nearby or nearby[0].start() - day.end() > 22)
            ):
                nearby.insert(0, preceding)
        try:
            if day["iso"]:
                base = datetime.fromisoformat(day["iso"])
            else:
                month = next(i for i, m in enumerate(_MONTHS, 1)
                             if m.casefold().startswith(day["month"].casefold()))
                base = datetime(int(day["year"] or year), month, int(day["day"]))
        except (ValueError, StopIteration):
            continue
        for at in nearby:
            key = f"{int(at[1]):02}:{at[2]}"
            times.setdefault(key, set()).add(base.replace(hour=int(at[1]), minute=int(at[2])))
    return times


def disproved_date_order(text: str, prompt: str, records: list[str]) -> str | None:
    """Disprove only an unambiguous timestamp comparison, never a hypothetical."""
    relation = _ORDER.search(text)
    years = set(re.findall(r"\b20\d{2}\b", prompt))
    if not relation or len(years) != 1:
        return None
    left_text = text[:relation.start()].rsplit(";", 1)[-1]
    right_text = text[relation.end():]
    if _HYPOTHETICAL.search(left_text + right_text):
        return None
    year = int(next(iter(years)))
    by_claim = _timestamps(text, year)
    by_prompt = _timestamps(prompt, year)
    by_record: dict[str, set[datetime]] = {}
    for record in records:
        for time, dates in _timestamps(record, year).items():
            by_record.setdefault(time, set()).update(dates)

    def resolve(segment: str) -> set[datetime]:
        keys = [f"{int(m[1]):02}:{m[2]}" for m in _TIME.finditer(segment)]
        result = set()
        for key in keys:
            local = _timestamps(segment, year).get(key)
            candidates = local or by_claim.get(key) or by_record.get(key) or by_prompt.get(key)
            if not candidates or len(candidates) != 1:
                return set()
            result.update(candidates)
        return result

    left = resolve(left_text)
    right = resolve(right_text)
    if not right and re.match(r"\s+(?:the\s+)?cutoff\b", right_text, re.I):
        right = set().union(*by_prompt.values()) if by_prompt else set()
    if left and len(right) == 1:
        deadline, = right
        before = relation[1].casefold() in {"before", "earlier than"}
        if all(not (date < deadline if before else date > deadline) for date in left):
            return "The calendar dates and times disprove the stated ordering."
    return None
