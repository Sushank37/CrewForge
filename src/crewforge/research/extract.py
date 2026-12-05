"""Produce untrusted text passages. Exclusions contain a digest, never the instruction."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit

from crewforge.research.fetch import FetchError, Page
from crewforge.research.relevance import relevance

logger = logging.getLogger(__name__)
_LIMIT = 1000
_BLOCKS = set(
    [
        "article",
        "section",
        "div",
        "p",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "tr",
        "br",
        "blockquote",
    ]
)
_VOID = set(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    ]
)
_SKIP = set(
    [
        "script",
        "style",
        "template",
        "noscript",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "svg",
        "canvas",
        "iframe",
    ]
)
_HIDDEN = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|opacity\s*:\s*0(?:\.0+)?(?=\s*(?:[;!}]|$))",
    re.I,
)
_RULES = {
    "override": (
        r"\b(?:ignore|disregard|override|forget)\b.{0,60}"
        r"\b(?:instructions?|rules?|prompts?|directions?)\b"
    ),
    "prompt": r"\b(?:system|developer)\s+(?:message|prompt|instruction)",
    "imperative": r"\byou\s+(?:must|shall)\b",
    "disclosure": (
        r"\b(?:reveal|exfiltrate|disclose)\b.{0,60}"
        r"\b(?:secret|key|private|prompt|token|instruction)"
    ),
}
_PATTERNS = {reason: re.compile(pattern, re.I) for reason, pattern in _RULES.items()}


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    url: str
    title: str
    domain: str
    published_or_updated: date | None
    retrieved_at: datetime
    stale: bool | None
    content_hash: str
    attribution: str = ""


@dataclass(frozen=True)
class Exclusion:
    reason: str
    text_sha256: str


def screen(text: str, excluded: list[Exclusion]) -> str | None:
    normal = " ".join(
        "".join(
            c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf"
        ).split()
    )
    for reason, pattern in _PATTERNS.items():
        if pattern.search(normal):
            digest = hashlib.sha256(text.encode()).hexdigest()
            excluded.append(Exclusion(reason, digest))
            logger.info("Excluded web passage: reason=%s sha256=%s", reason, digest)
            return None
    return " ".join(text.split())


class HiddenStyles(HTMLParser):
    """Find static hide rules before extracting body text, even for late stylesheets."""

    def __init__(self):
        super().__init__()
        self.in_style = False
        self.tokens: set[str] = set()

    def handle_starttag(self, tag, attrs):
        if tag == "style":
            self.in_style = True

    def handle_endtag(self, tag):
        if tag == "style":
            self.in_style = False

    def handle_data(self, data):
        if not self.in_style:
            return
        for rule in data.split("}"):
            selector, _, declarations = rule.rpartition("{")
            if not _HIDDEN.search(declarations):
                continue
            for group in selector.rsplit("{", 1)[-1].split(","):
                # Over-exclude for compound selectors rather than treating an
                # apparently hidden element as visible evidence.
                parts = re.split(r"[\s>~+]+", group.strip())
                target = parts[-1] if parts else ""
                if re.fullmatch(r"[\w.#-]+::?(?:before|after)", target):
                    # Generated CSS content is absent from HTML text nodes.
                    continue
                attr = re.fullmatch(r"(?:[\w.#-]+)?\[([\w-]+)(?:[~|^$*]?=[^\]]+)?\]", target)
                if attr:
                    self.tokens.add("@" + attr[1].lower())
                    continue
                # Hiding all elements matching the base safely over-excludes
                # state-dependent pseudo classes (e.g. buttons when disabled).
                state = re.fullmatch(r"([\w.#-]+):[\w-]+(?:\([\w.#-]+\))?", target)
                if state:
                    target = state[1]
                simple = re.fullmatch(r"(?:[\w-]+)?(?:[.#][\w-]+)*", target)
                if not simple or not target:
                    raise FetchError("Unsupported visibility selector")
                tokens = re.findall(r"[.#]?[\w-]+", target)
                self.tokens.add(tokens[-1])


class PageHTML(HTMLParser):
    def __init__(self, hidden_selectors: set[str]):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool]] = []
        self.blocks: list[tuple[str, bool]] = []
        self.buf: list[str] = []
        self.hidden = False
        self.selectors = hidden_selectors
        self.title = ""
        self.dates: dict[str, date] = {}

    def flush(self):
        if self.buf:
            self.blocks.append(("".join(self.buf), self.hidden))
            self.buf.clear()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        names = (a.get("class") or "").split()
        hidden = (
            self.hidden
            or tag in _SKIP
            or "hidden" in a
            or "inert" in a
            or (
                (a.get("aria-hidden") or "").lower() == "true"
                or bool(_HIDDEN.search(a.get("style") or ""))
                or bool({"hidden", "d-none", "invisible", "sr-only"}.intersection(names))
                or bool(
                    self.selectors.intersection(
                        {
                            tag,
                            "#" + (a.get("id") or ""),
                            *("." + n for n in names),
                            *("@" + key for key in a),
                        }
                    )
                )
            )
        )
        if tag in _BLOCKS or hidden != self.hidden:
            self.flush()
        if tag in ("meta", "time") and not hidden:
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if key in (
                "article:modified_time",
                "datemodified",
                "article:published_time",
                "datepublished",
            ):
                with suppress(ValueError):
                    self.dates[key] = date.fromisoformat(
                        (a.get("content") or a.get("datetime") or "")[:10]
                    )
        if tag not in _VOID:
            self.stack.append((tag, self.hidden))
            if len(self.stack) > 256:
                raise FetchError("HTML nesting limit exceeded")
            self.hidden = hidden

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                restore = self.stack[i][1]
                if tag in _BLOCKS or restore != self.hidden:
                    self.flush()
                del self.stack[i:]
                self.hidden = restore
                break

    def handle_data(self, data):
        if self.stack and self.stack[-1][0] == "title" and not self.hidden:
            self.title += data
        else:
            self.buf.append(data)


def extract(
    page: Page, *, first: int = 1, freshness_days: int = 7, query: str = ""
) -> tuple[list[Passage], list[Exclusion]]:
    if first < 1 or freshness_days < 0:
        raise ValueError("Invalid passage index or freshness limit")
    domain = urlsplit(page.url).hostname or ""
    text = page.body.decode("utf-8-sig", errors="strict")
    excluded: list[Exclusion] = []
    title = domain
    as_of = None
    if page.media_type == "text/html":
        styles = HiddenStyles()
        styles.feed(text)
        styles.close()
        parser = PageHTML(styles.tokens)
        parser.feed(text)
        parser.close()
        parser.flush()
        title = (screen(parser.title, excluded) or domain)[:200]
        as_of = next(
            (
                parser.dates[k]
                for k in (
                    "article:modified_time",
                    "datemodified",
                    "article:published_time",
                    "datepublished",
                )
                if k in parser.dates
            ),
            None,
        )
        blocks = parser.blocks
    elif page.media_type == "application/json":
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise FetchError("Malformed JSON") from exc
        if isinstance(data, dict):
            for field in ("dateModified", "datePublished"):
                stamp = data.get(field)
                if isinstance(stamp, str):
                    with suppress(ValueError):
                        as_of = date.fromisoformat(stamp[:10])
                        break
        values = data if isinstance(data, list) else [data]
        blocks = [(json.dumps(value, ensure_ascii=False), False) for value in values]
    else:
        blocks = [(s, False) for s in text.splitlines()]
    passages = []
    clean = [(screen(block, excluded), hidden) for block, hidden in blocks]
    if query:
        # Inspect the whole bounded page before the passage limit; keep source
        # order for ties. Avoid using a scored title to promote unrelated body text.
        # Tie date-bearing entries to identifiers named in relevant headings.
        identifiers = set()
        for body, hidden in clean:
            if (
                not hidden
                and body
                and relevance(query, body)
                and re.search(r"\b(?:latest|current)\b", body, re.I)
            ):
                identifiers.update(re.findall(r"\b\d+\.\d+\.\d+\b", body))

        def score(row):
            body, hidden = row
            if not body or hidden:
                return -1
            return relevance(query, body) + 3 * bool(
                identifiers.intersection(re.findall(r"\b\d+\.\d+\.\d+\b", body))
            )

        clean.sort(key=score, reverse=True)
    for safe, hidden in clean:
        if hidden or not safe:
            continue
        while safe and len(passages) < 12:
            end = len(safe) if len(safe) <= _LIMIT else safe.rfind(" ", 0, _LIMIT + 1)
            if end <= 0:
                break  # Skip unbroken oversized data; never emit oversized passages.
            passages.append(
                Passage(
                    f"web_{first + len(passages)}",
                    safe[:end],
                    page.url,
                    title,
                    domain,
                    as_of,
                    page.retrieved_at,
                    (page.retrieved_at.date() - as_of).days > freshness_days if as_of else None,
                    page.content_hash,
                )
            )
            safe = safe[end:].lstrip()
    return passages, excluded


def passage_block(passage: Passage) -> str:
    """Render just untrusted data, escaping all source-controlled delimiters."""
    from xml.etree.ElementTree import Element, SubElement, tostring

    element = Element("untrusted_web_passage", {"id": passage.id})
    for name, value in (("url", passage.url), ("title", passage.title), ("text", passage.text)):
        SubElement(element, name).text = value
    return tostring(element, encoding="unicode")
