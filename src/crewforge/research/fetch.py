"""Read-only, bounded public-web access. Every connection uses a checked IP."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import socket
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import parse_qsl, urljoin, urlsplit

import httpx
from protego import Protego
from publicsuffixlist import PublicSuffixList

from crewforge.core.budget import BudgetManager
from crewforge.core.retrieval import _is_public_ip
from crewforge.research.discovery import Candidate, SearchResult
from crewforge.research.relevance import relevance

AGENT = "CrewForgeResearch/1.0 (+https://github.com/Sushank37/CrewForge)"
MAX_BYTES = 1_500_000
MIMES = {"text/html", "text/plain", "application/json"}
SUFFIXES = PublicSuffixList()
Resolver = Callable[[str, int], Awaitable[list[str]]]


class FetchError(ValueError):
    """Safe diagnostic: never contains a credential or raw remote response."""


class Transient(FetchError):
    pass


def canonical(value: str, blocked_hosts: Iterable[str] = ()) -> httpx.URL:
    if len(value) > 4096 or "\\" in value or any(ord(c) < 33 or ord(c) == 127 for c in value):
        raise FetchError("Malformed URL")
    try:
        original = urlsplit(value)
        url = httpx.URL(value).copy_with(fragment=None)
        host = url.raw_host.decode().lower()
        ip = ipaddress.ip_address(host) if ":" in host else None
        unsafe = (
            original.username is not None
            or "@" in original.netloc
            or "%" in original.netloc
            or url.scheme not in ("http", "https")
            or (original.port is not None and original.port not in (80, 443))
            or not host
            or host.endswith(".")
            or ("." not in host and not ip)
            or host.endswith((".localhost", ".local", ".internal", ".home.arpa"))
            or host in {"metadata.google.internal", "metadata.azure.internal"}
            or any(host == item or host.endswith("." + item) for item in blocked_hosts)
        )
        if unsafe or any(
            k.lower()
            in {
                "api_key",
                "apikey",
                "access_token",
                "password",
                "token",
                "signature",
                "x-amz-signature",
            }
            for k, _ in parse_qsl(original.query)
        ):
            raise FetchError("Disallowed URL")
    except (httpx.InvalidURL, UnicodeError, ValueError) as exc:
        raise FetchError("Disallowed URL") from exc
    return url


def safe_ip(value: str) -> bool:
    ip = ipaddress.ip_address(value)
    if not _is_public_ip(value) or ip == ipaddress.ip_address("168.63.129.16"):
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        # No mapped, scoped or translation/tunnel addresses in a public crawl.
        return not (
            ip.scope_id
            or ip.ipv4_mapped
            or ip.sixtofour
            or ip.teredo
            or ip in ipaddress.ip_network("64:ff9b::/96")
            or ip in ipaddress.ip_network("64:ff9b:1::/48")
        )
    return True


async def dns(host: str, port: int) -> list[str]:
    rows = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [r[4][0] for r in rows]


async def endpoint(url: httpx.URL, resolver: Resolver) -> str:
    host = url.raw_host.decode()
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        addresses = await resolver(host, url.port or (443 if url.scheme == "https" else 80))
    else:
        addresses = [str(literal)]
    if not addresses or not all(safe_ip(v) for v in addresses):
        raise FetchError("DNS destination is not public")
    return str(ipaddress.ip_address(addresses[0]))


def source_attribution(url: str, primary_hosts: Iterable[str] = ()) -> str:
    """Describe the final publisher, only assigning roles for known domains and paths."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    official = ("un.org", "bankofengland.co.uk", "python.org", *primary_hosts)
    if host.endswith((".gov", ".gov.uk", ".int")) or any(
        host == parent or host.endswith("." + parent) for parent in official
    ):
        return "Official domain"
    if host in {"apnews.com", "www.apnews.com"} and parts.path.startswith("/article/"):
        return "Secondary source"
    return "Web source"


async def select_sources(
    result: SearchResult,
    *,
    query: str = "",
    primary_hosts: Iterable[str] = (),
    blocked_hosts: Iterable[str] = (),
    limit: int = 6,
    rejected: list[tuple[str, str]] | None = None,
    resolver: Resolver = dns,
) -> list[Candidate]:
    if not 0 <= limit <= 6:
        raise ValueError("Page limit must be between zero and six.")
    primary = {name.lower() for name in primary_hosts}
    blocked = tuple(name.lower() for name in blocked_hosts)
    ranked = []
    for idx, item in enumerate([*result.citations[:64], *result.sources[:128]]):
        try:
            url = canonical(item.url, blocked)
        except FetchError:
            if rejected is not None:
                # Never echo a malformed URL, credentials, path or query string.
                rejected.append(("discovery candidate", "disallowed URL"))
            continue
        host = url.raw_host.decode()
        official = source_attribution(str(url), primary) == "Official domain"
        score = relevance(query, f"{host} {url.path} {item.title or ''}")
        ranked.append((-score, idx >= min(len(result.citations), 64), not official, idx, url, item))
    selected: list[Candidate] = []
    seen = set()
    duplicates = []
    deadline = time.monotonic() + 5
    for _, _, _, _, url, item in sorted(ranked, key=lambda row: row[:4]):
        if len(selected) >= limit or time.monotonic() >= deadline:
            if rejected is not None:
                rejected.append((url.raw_host.decode(), "candidate limit or selection deadline"))
            continue
        host = url.raw_host.decode()
        domain = SUFFIXES.privatesuffix(host) or host
        if domain in seen:
            if query and str(url) not in {x.url for x in selected}:
                duplicates.append((host, url, item))
            elif rejected is not None:
                rejected.append((host, "duplicate source domain"))
            continue
        try:
            async with asyncio.timeout(min(1, deadline - time.monotonic())):
                await endpoint(url, resolver)
        except (ValueError, OSError):
            if rejected is not None:
                rejected.append((host, "DNS failed or destination was blocked"))
            continue
        seen.add(domain)
        selected.append(Candidate(url=str(url), title=item.title))
    # Prefer independent domains. Fill unused slots with distinct same-domain
    # pages, for instance an official index and its dated release note.
    for host, url, item in duplicates:
        if len(selected) >= limit or str(url) in {c.url for c in selected}:
            if rejected is not None:
                rejected.append((host, "duplicate or candidate limit"))
            continue
        # Each fetch (including redirects) resolves and checks the destination again.
        selected.append(Candidate(url=str(url), title=item.title))
    return selected


@dataclass(frozen=True)
class Page:
    url: str
    media_type: str
    body: bytes
    retrieved_at: datetime

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.body).hexdigest()


@dataclass
class FetchState:
    pages: OrderedDict[str, tuple[float, Page]] = field(default_factory=OrderedDict)
    failures: OrderedDict[tuple[str, bool], tuple[int, float]] = field(default_factory=OrderedDict)


class SecureFetcher:
    def __init__(
        self,
        budget: BudgetManager,
        *,
        resolver: Resolver = dns,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 12,
        state: FetchState | None = None,
        blocked_hosts: Iterable[str] = (),
    ):
        self.blocked_hosts = tuple(name.lower() for name in blocked_hosts)
        self.budget = budget
        self.resolve = resolver
        self.transport = transport
        self.timeout = timeout
        state = state or FetchState()
        self.cache = state.pages
        self.failures = state.failures

    async def _get(self, url: httpx.URL, *, robots: bool) -> tuple[int, str, bytes]:
        host = url.raw_host.decode()
        bucket = (host, robots)
        if self.failures.get(bucket, (0, 0))[1] > time.monotonic():
            raise FetchError("Source circuit open")
        try:
            ip = await endpoint(url, self.resolve)
            # Pin the TCP destination; the original Host and TLS SNI still identify the origin.
            headers = {
                "Host": url.netloc.decode(),
                "User-Agent": AGENT,
                "Accept-Encoding": "identity",
            }
            async with (
                httpx.AsyncClient(
                    transport=self.transport,
                    trust_env=False,
                    follow_redirects=False,
                    timeout=self.timeout,
                ) as client,
                client.stream(
                    "GET",
                    url.copy_with(host=ip),
                    headers=headers,
                    extensions={"sni_hostname": host},
                ) as r,
            ):
                if r.status_code in (301, 302, 303, 307, 308):
                    location = r.headers.get("location")
                    if not location:
                        raise FetchError("Missing redirect location")
                    return r.status_code, location, b""
                if robots and r.status_code in (404, 410):
                    return r.status_code, "", b""
                if r.status_code in (408, 429, 500, 502, 503, 504):
                    raise Transient(f"Transient source HTTP {r.status_code}")
                if r.status_code != 200:
                    raise FetchError(f"Source HTTP {r.status_code}")
                mime = r.headers.get("content-type", "").split(";")[0].strip().lower()
                acceptable = {"text/plain"} if robots else MIMES
                if (
                    mime not in acceptable
                    or r.headers.get("content-encoding", "identity") != "identity"
                ):
                    raise FetchError("Unsupported media type or encoding")
                cap = 512_000 if robots else MAX_BYTES
                size = r.headers.get("content-length")
                if size and (not size.isdecimal() or int(size) > cap):
                    raise FetchError("Response size exceeds limit")
                buf = bytearray()
                async for part in r.aiter_bytes(chunk_size=16384):
                    if len(buf) + len(part) > cap:
                        raise FetchError("Response size exceeds limit")
                    buf.extend(part)
            self.failures.pop(bucket, None)
            return 200, mime, bytes(buf)
        except (httpx.TransportError, OSError, Transient) as exc:
            n, until = self.failures.get(bucket, (0, 0))
            if until and until <= time.monotonic():
                n = 0
            self.failures[bucket] = (n + 1, time.monotonic() + 60 if n + 1 >= 3 else 0)
            self.failures.move_to_end(bucket)
            if len(self.failures) > 256:
                self.failures.popitem(last=False)
            if isinstance(exc, Transient):
                raise  # Preserve our sanitised HTTP status after the bounded retry.
            raise Transient("Transient DNS or transport failure") from exc

    async def fetch(self, run_id: str, value: str) -> Page:
        original = canonical(value, self.blocked_hosts)
        key = str(original)
        retried = False
        redirects = 0

        async def request(url, robots=False):
            nonlocal retried, redirects
            try:
                status, info, body = await self._get(url, robots=robots)
            except Transient:
                if retried:
                    raise
                retried = True
                status, info, body = await self._get(url, robots=robots)
            if 300 <= status < 400:
                redirects += 1
                if redirects > 3:
                    raise FetchError("Redirect limit exceeded")
                return canonical(urljoin(str(url), info), self.blocked_hosts), "", b""
            return None, info, body

        try:
            async with asyncio.timeout(self.timeout):
                await self.budget.admit_live_fetch(run_id)
                cached = self.cache.get(key)
                if cached and cached[0] > time.monotonic():
                    self.cache.move_to_end(key)
                    return cached[1]
                url = original
                rules: dict[str, Protego] = {}
                while True:
                    robots_url = url.copy_with(path="/robots.txt", query=None)
                    origin = str(robots_url)
                    if origin not in rules:
                        while True:
                            redirect, _, raw = await request(robots_url, robots=True)
                            if redirect is None:
                                break
                            robots_url = redirect
                        rules[origin] = Protego.parse(raw.decode("utf-8-sig", errors="strict"))
                    if not rules[origin].can_fetch(str(url), "CrewForgeResearch"):
                        raise FetchError("Robots disallow")
                    redirect, mime, body = await request(url)
                    if redirect is None:
                        break
                    url = redirect
                if not body.strip():
                    raise FetchError("Empty page")
                page = Page(str(url), mime, body, datetime.now(UTC))
                self.cache[key] = (time.monotonic() + 600, page)
                self.cache.move_to_end(key)
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
                return page
        except TimeoutError as exc:
            raise FetchError("Fetch total timeout") from exc
