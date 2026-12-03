"""Deterministic indexing for a single-agent-equivalent prose draft."""

from __future__ import annotations

import re
from dataclasses import dataclass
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


_LOCAL_CITE = re.compile(r"[\[(]\s*((?:doc|up)_\d+(?:\s*[,;]\s*(?:doc|up)_\d+)*)\s*[\])]", re.I)


def cited_ids(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ref.casefold() for group in _LOCAL_CITE.findall(text)
                               for ref in _SOURCE.findall(group)))


def cite_proposition(text: str, refs: tuple[str, ...]) -> str:
    prose = _LOCAL_CITE.sub("", text).strip()
    prose = re.sub(r"[ \t]+([.,;!?])", r"\1", prose)
    return prose + " [" + ", ".join(refs) + "]"


def resolve_literal_citation(text: str, refs: tuple[str, ...], passages: list[tuple[str, str]]):
    """Resolve an entire local citation only when all literal anchors identify unique records."""
    if not refs:
        return None
    plain = _LOCAL_CITE.sub("", text).strip()
    anchors = _QUOTATION.findall(plain) or [plain]
    resolved = []
    for anchor in anchors:
        matches = [(i, ref) for i, (ref, line) in enumerate(passages, 1) if anchor in line]
        origins = {ref for _, ref in matches}
        if len(origins) != 1 or not anchor.strip() or len(anchor) > 360:
            return None
        resolved.append((matches[0][0], matches[0][1], anchor))
    corrected = tuple(dict.fromkeys(ref for _, ref, _ in resolved))
    if len(refs) != 1 or set(corrected) == set(refs):
        # A mixed citation can support additional, paraphrased clauses.
        return None
    return corrected, [(i, anchor) for i, _, anchor in resolved]


def spans_record_boundary(quote: str, passages: list[tuple[str, str]]) -> bool:
    return any(quote in first + " " + second and quote not in first and quote not in second
               for (_, first), (_, second) in zip(passages, passages[1:], strict=False))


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



@dataclass(frozen=True)
class DraftSpan:
    start: int
    end: int
    text: str
    refs: tuple[str, ...]


_BLOCK_BREAK = re.compile(r"\n[ \t]*\n|\n(?=[ \t]*(?:[-*•]|\d+[.)])\s)")
_BLOCK_MARKER = re.compile(r"[ \t]*(?:[-*•]|\d+[.)])\s+")
_ANNOTATION_ONLY = re.compile(r"(?:[\[\]()*,;\s]|(?:doc|up)_\d+)+", re.I)
_ASK = re.compile(
    r"\b(?:decide|tell|state|show|explain|identify|determine|give|list|compare|calculate|"
    r"describe|recommend|specify|report|check|reconcile|assess|summarize|provide|solve|"
    r"write|estimate|evaluate|work out|find|verify)\b", re.I,
)
_SOURCE_INSTRUCTION = re.compile(
    r"^(?:only\s+)?(?:use|consult|rely on|cite|reference|ground|based on|answer using)\b"
    r".*\b(?:records?|sources?|policy|register|documents?|citations?|evidence|amendments?)\b",
    re.I,
)
_FORMAT_INSTRUCTION = re.compile(
    r"^(?:please\s+)?(?:format|use|respond|answer|write|return|keep)\b.*\b"
    r"(?:bullet points|markdown|json|table format|words or fewer|short|concise|one paragraph)\b",
    re.I,
)
_LEADING_SUBJECT = re.compile(
    r"^(?:\*\*[^\n]+?\*\*\s*)?((?:The|This|That|A|An)\s+[\w’-]+"
    r"(?:\s+[\w’-]+){0,4}|[A-Z][a-z]+(?:[’']s)?)(?=\s+(?:is|are|was|were|has|have|"
    r"may|can|must|does|did|signed|approved|remains|requires|belongs|covers|runs|supersedes|overrides|cancels|leaves|ends|applies)\b)",
)
_LEADING_REFERENCE = re.compile(r"^(It|Its)\b")
_SAME_OBJECT_PREDICATE = re.compile(
    r"\s+(?:(?:may|must|can|should|will)\s+(?:stay|remain)|remains?|stays?)\b",
)
_PERSON_WORD = re.compile(r"\b(he|him|his|she|her|hers)\b", re.I)
_FREQUENCY = re.compile(r"\b(?:usually|typically|commonly|most often|normally|on average)\b", re.I)
_WORLD_TOPIC = re.compile(
    r"\b(?:airports?|arrivals?|departures?|routes?|flights?|schedules?|"
    r"markets?|prices?|costs?|fares?|rates?|averages?|values?|temperatures?)\b", re.I,
)


def draft_spans(text: str) -> list[DraftSpan]:
    """Index editable prose without altering layout or copying a citation to another block."""
    result = []
    edges = [0, *(m.end() for m in _BLOCK_BREAK.finditer(text)), len(text)]
    for left, right in zip(edges, edges[1:], strict=False):
        raw = text[left:right].rstrip()
        raw = raw.removesuffix("\n")
        leading = len(raw) - len(raw.lstrip())
        left += leading
        raw = raw.lstrip()
        bullet = _BLOCK_MARKER.match(raw)
        if bullet:
            left += bullet.end()
            raw = raw[bullet.end():]
        refs = tuple(dict.fromkeys(ref.casefold() for ref in _SOURCE.findall(
            " ".join(_CITATION.findall(raw)),
        )))
        start = 0
        quoted = [m.span() for m in _QUOTATION.finditer(raw)]
        chunks = [m for m in _SENTENCE.finditer(raw)
                  if not any(a < m.start() < b for a, b in quoted)]
        for stop, after in [*((m.start(), m.end()) for m in chunks), (len(raw), len(raw))]:
            original = raw[start:stop].rstrip()
            prose = _CITATION.sub("", original).strip()
            prose = re.sub(r"\s+([.,;:!?])", r"\1", prose)
            if (
                prose and not _ANNOTATION_ONLY.fullmatch(prose)
                and not re.fullmatch(r"(?:#+\s+.+|\*\*[^*]+\*\*)", prose)
            ):
                result.append(DraftSpan(left + start, left + start + len(original), prose, refs))
            start = after
    return result


def explicit_request_items(prompt: str) -> list[str]:
    """Collect questions and explicit requests, leaving context and format in the prompt."""
    requests = []
    for sentence, _ in split_draft(prompt):
        sentence = re.sub(r"^please\s+", "", sentence, flags=re.I)
        if (
            (_SOURCE_INSTRUCTION.search(sentence) or _FORMAT_INSTRUCTION.search(sentence))
            and "?" not in sentence and len(_SUBQUESTION.split(sentence)) == 1
        ):
            continue
        parts = _SUBQUESTION.split(sentence)
        for part in parts:
            if _SOURCE_INSTRUCTION.search(part) or _FORMAT_INSTRUCTION.search(part):
                continue
            preamble = re.match(r"^(?:at |by |given |for ).+?,\s+", part, re.I)
            command = _ASK.match(part[preamble.end():] if preamble else part)
            addressed = re.search(
                r"\b(?:can|could|would) you\b|\bI (?:want|need) you to\b", part, re.I,
            )
            if part.endswith("?") or addressed or command:
                requests.append(part.strip())
    return list(dict.fromkeys(requests))


def make_self_contained(text: str, previous: str, records: str) -> str:
    """Resolve only an immediate antecedent with a plausible explicit subject."""
    match = _LEADING_REFERENCE.match(text)
    subject = _LEADING_SUBJECT.match(previous)
    if match and subject and (
        match[1] == "Its" or _SAME_OBJECT_PREDICATE.match(text[match.end():])
    ):
        name = subject[1]
        if match[1] == "Its":
            name = name.rstrip("'’") + ("’" if name.endswith("s") else "’s")
        text = name + text[match.end():]
    if records and _PERSON_WORD.search(text):
        lead = _LEADING_SUBJECT.match(text)
        first_pronoun = _PERSON_WORD.search(text)
        assert first_pronoun is not None
        prior = text[:first_pronoun.start()]
        explicit_owner = re.match(r"^([A-Z][a-z]+)[’']s\b", text)
        candidates = {
            word for word in re.findall(r"\b[A-Z][a-z]+\b", prior)
            if re.search(rf"\b{re.escape(word)}\b", records)
            and word.casefold() not in {"the", "a", "an", "not", "because", "only", "his", "her"}
        }
        if explicit_owner and re.search(rf"\b{re.escape(explicit_owner[1])}\b", records):
            candidates = {explicit_owner[1]}
        if not candidates and lead and " " not in lead[1]:
            candidates.add(lead[1].removesuffix("’s").removesuffix("'s"))
        if len(candidates) == 1:
            person = next(iter(candidates))
            def pronoun(m):
                word = m[0].casefold()
                possessive = word in {"his", "hers"} or (
                    word == "her" and re.match(r"\s+(?:\d|[A-Za-z])", text[m.end():])
                )
                return person + ("’s" if possessive else "")

            text = _PERSON_WORD.sub(pronoun, text)
    return text


def external_frequency_claim(text: str, context: str) -> bool:
    """Identify unsourced empirical frequency assertions for affirmative confirmation."""
    itinerary = re.search(r"\b[A-Z]{3}\s+(?:or|and|/)\s+[A-Z]{3}\b", text)
    return bool(_FREQUENCY.search(text) and (_WORLD_TOPIC.search(text) or itinerary)
                and text.strip().casefold() not in context.casefold())


def disproved_principal_value(text: str) -> str | None:
    """Catch an unqualified square check that admits the negative root."""
    if not re.search(r"\bsquare root\b", text, re.I):
        return None
    if re.search(r"\b(?:positive|nonnegative|non-negative)\s+(?:root|estimate|value|[a-z])\b"
                 r"|\b[a-z]\s*(?:≥|>=|>)\s*0", text, re.I):
        return None
    if re.search(r"\b(?:is|equals|approximates)\b.{0,50}\bsquare root\b.{0,45}"
                 r"\b(?:if|when|whenever)\b.{0,85}"
                 r"(?:squared|multiplied by itself|\^2|²|\*\s*[a-z])", text, re.I):
        return "The square check admits a negative value, which is not the principal square root."
    return None


def edit_draft(text: str, spans: list[DraftSpan], replacements: dict[int, str],
               extensions: list[str]) -> str:
    """Apply only named edits and preserve the surrounding original Markdown."""
    for index, span in reversed(list(enumerate(spans))):
        if index not in replacements:
            continue
        replacement = replacements[index]
        start = span.start
        if not replacement:
            line_start = text.rfind("\n", 0, span.start) + 1
            if _BLOCK_MARKER.fullmatch(text[line_start:span.start]):
                start = line_start
        text = text[:start] + replacement + text[span.end:]
    extra = "\n\n".join(extensions)
    return "\n\n".join(part for part in (text.strip(), extra) if part)


@dataclass(frozen=True)
class ReleaseDecision:
    text: str | None
    disposition: str


def affirmative_decision(
    original: str, *, repaired: str | None = None, rewrite: str | None = None,
    objection: str | None = None, hard_block: bool = False,
    complete_without: bool = False, needs_confirmation: bool = False, confirmed: bool = False,
) -> ReleaseDecision:
    """A missing verdict is distinct from an affirmative objection."""
    if repaired is not None:
        return ReleaseDecision(repaired, "repaired")
    if hard_block:
        return ReleaseDecision("", "removed")
    if needs_confirmation and not confirmed:
        source = rewrite or original
        shortened = re.sub(
            r"\s*\(([^()]+)\)",
            lambda match: "" if external_frequency_claim(match[1], "") else match[0],
            source,
        )
        if shortened != source and not external_frequency_claim(shortened, ""):
            return ReleaseDecision(shortened, "rewritten")
        return ReleaseDecision("", "removed")
    if objection:
        if complete_without:
            return ReleaseDecision("", "removed")
        return ReleaseDecision(
            f"{rewrite or original} **[Could not be independently verified.]**",
            "marked_unverified",
        )
    return ReleaseDecision(rewrite, "rewritten" if rewrite else "unchanged")


def depends_on_previous(text: str) -> bool:
    prose = _CITATION.sub("", text).lstrip(" *-")
    return bool(re.match(
        r"(?:that|this|these|those|it|its|they|their|he|she|his|her|such|the latter|"
        r"the former)\b", prose, re.I,
    ))


def clean_record_citations(text: str, sources: set[str], names: dict[str, str]) -> str:
    """Remove unknown record references and label only records actually cited."""
    if not sources:
        return text
    known = {ref.casefold(): ref for ref in sources}
    def tidy(group: re.Match) -> str:
        parts = _SOURCE.findall(group[0])
        if not parts or all(p.casefold() in known for p in parts):
            return group[0]
        refs = list(dict.fromkeys(known[p.casefold()] for p in parts if p.casefold() in known))
        return "[" + ", ".join(refs) + "]" if refs else ""

    text = re.sub(r"[\[(](?:\s*(?:doc|up)_\d+\s*[,;–—-]?)+[\])]", tidy, text, flags=re.I)
    text = _SOURCE.sub(lambda m: known.get(m[0].casefold(), ""), text)
    text = re.sub(r"\s+([,;.])", r"\1", text)
    used = set(_SOURCE.findall(text))
    legend = [f"[{ref}] {names[ref]}" for ref in sorted(sources & used)
              if names.get(ref) and names[ref] != ref]
    return text + ("\n\nSources\n" + "\n".join(legend) if legend else "")


def listed_calculation_items(request: str) -> list[str]:
    """Expand an explicit comma-separated request to show or calculate several quantities."""
    match = re.fullmatch(r"(?:show|calculate|compute)\s+(.+?)\s*[.?!]?", request, re.I)
    if not match or "," not in match[1] or not re.search(r"\band\b", match[1], re.I):
        return []
    names = [n.strip() for n in re.split(r",\s*(?:and\s+)?|\s+and\s+", match[1])]
    if any(not n or len(n.split()) > 8 for n in names):
        return []
    return [f"Show {name}, including its inputs and calculation if derived." for name in names]


def iteration_boundary_needed(text: str) -> bool:
    """A review flag, never a mathematical disproof."""
    iterative = re.search(r"\b(?:iterat\w*|converg\w*|repeatedly|updates?)\b", text, re.I)
    generalization = re.search(r"\b(?:every|always|any|improv\w*|for a number)\b", text, re.I)
    return bool(iterative and generalization)


def unattributed_steps(text: str, objection: str) -> str | None:
    """Preserve a proposed action list when the reviewer disputes the assignment of duty."""
    if not re.search(r"\b(?:assign\w*|duty|responsibilit\w*)\b", objection, re.I):
        return None
    match = re.fullmatch(
        r"(?P<when>(?:before|after|until|when)\s+[^,;\n]+,\s*)?"
        r"(?:the\s+[\w-]+(?:\s+[\w-]+){0,2}|[A-Z][\w-]*)\s+"
        r"(?:must|needs to|has to)\s+(?P<steps>.+)", text.strip(), re.I,
    )
    if not match:
        return None
    return (match["when"] or "") + "the draft identifies these steps: " + match["steps"]
