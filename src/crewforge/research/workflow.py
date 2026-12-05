"""Bounded discovery and snapshot sharing for the two answer paths."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import partial
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crewforge.config import sanitize_error_message
from crewforge.conversation import conversation_context
from crewforge.core.budget import BudgetError
from crewforge.research.currencies import fx_intent, parse_fx
from crewforge.research.evidence import Snapshot, fx_passages
from crewforge.research.extract import extract
from crewforge.research.fetch import FetchError, FetchState, SecureFetcher, select_sources
from crewforge.research.fx import fx_rate
from crewforge.research.routing import INVENTORY, needs_research, request_scopes
from crewforge.schemas import ExecutionEvent


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FX(Action):
    tool: Literal["fx_rate"]
    base: str = Field(pattern="^[A-Z]{3}$")
    quote: str = Field(pattern="^[A-Z]{3}$")
    on: date | None = None
    amount: Decimal | None = Field(default=None, max_digits=32, decimal_places=12)


class Search(Action):
    tool: Literal["web_search"]
    query: str = Field(min_length=1, max_length=220)


class ResearchPlan(Action):
    actions: list[FX | Search] = Field(max_length=3)

    @model_validator(mode="after")
    def limits(self):
        if (
            sum(isinstance(a, FX) for a in self.actions) > 1
            or sum(isinstance(a, Search) for a in self.actions) > 2
        ):
            raise ValueError("At most one FX lookup and two searches")
        return self


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def safe_query(query):
    return sanitize_error_message(query) == query.strip() and not re.search(
        r"@|https?://|\b(?:password|bearer|token|secret|api.?key)\b|[A-Za-z0-9_-]{36,}", query, re.I
    )


class ResearchWindow:
    """Service-local TTL cache; simultaneous comparisons join only identical inputs."""

    def __init__(self, *, fetch_factory=None, selector=select_sources):
        self.cache = OrderedDict()
        self.pending = {}
        self.fetch_factory = fetch_factory or partial(SecureFetcher, state=FetchState())
        self.selector = selector

    async def prepare(self, *, prompt, evidence, run_id, executor, budget, db, settings, deadline):
        stamp = datetime.now(UTC)
        docs = tuple(e.excerpt for e in evidence)
        key = digest(
            json.dumps(
                [
                    stamp.date().isoformat(),
                    prompt,
                    [(e.source_ref, e.excerpt) for e in evidence],
                    conversation_context.get(),
                    str(db.db_path),
                    settings.provider.value,
                    settings.model,
                    settings.live_freshness_days,
                    settings.enable_live_fx,
                    settings.enable_web_research,
                ],
                ensure_ascii=False,
            )
        )

        active_source = "Research planner"

        async def event(tool, status, *, started=None, **detail):
            nonlocal active_source
            if status in {"validated", "started"}:
                active_source = detail.get("domain", tool)
            await db.append_event(
                ExecutionEvent(
                    run_id=run_id,
                    actor="lead",
                    event_type="live_research",
                    message=f"{tool}: {status}",
                    payload=dict(
                        tool=tool,
                        status=status,
                        latency_ms=round((time.monotonic() - started) * 1000, 2) if started else 0,
                        **detail,
                    ),
                )
            )

        cached = self.cache.get(key)
        if cached and time.monotonic() - cached[0] < 600:
            await event(
                "snapshot",
                "reused",
                input_hash=key,
                content_hash=cached[1].fingerprint(),
                incremental_cost_usd=0,
            )
            return cached[1]
        snap = Snapshot(stamp, attached=docs, request=prompt)
        until = min(deadline - 2, time.monotonic() + 50)
        if key in self.pending:
            try:
                async with asyncio.timeout_at(until):
                    result = await asyncio.shield(self.pending[key])
                if result is not None:
                    await event(
                        "snapshot",
                        "reused",
                        input_hash=key,
                        content_hash=result.fingerprint(),
                        incremental_cost_usd=0,
                    )
                    return result
            except TimeoutError:
                pass
            snap.notices.append(f"Shared research was unavailable at {stamp.isoformat()}.")
            return snap
        future = self.pending[key] = asyncio.get_running_loop().create_future()
        completed = False
        try:
            async with asyncio.timeout_at(until):
                await self.collect(snap, prompt, run_id, executor, budget, settings, until, event)
            completed = True
        except TimeoutError:
            completed = True
            snap.notices.append(f"{active_source} timed out at {datetime.now(UTC).isoformat()}.")
            await event("snapshot", "timeout")
        finally:
            if completed:
                self.cache[key] = (time.monotonic(), snap)
                self.cache.move_to_end(key)
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
            self.pending.pop(key)
            if not future.done():
                # Cancellation never causes a second dispatch to be launched automatically.
                future.set_result(snap if completed else None)
        usage = await db.aggregate_run_usage(run_id)
        await event(
            "snapshot",
            "created",
            input_hash=key,
            content_hash=snap.fingerprint(),
            incremental_cost_usd=usage.actual_cost_usd,
            model_calls=usage.model_calls,
        )
        return snap

    async def collect(self, snap, prompt, run_id, executor, budget, settings, until, event):
        fetcher = self.fetch_factory(budget)

        async def issue(tool, origin, reason, start):
            at = datetime.now(UTC).isoformat()
            snap.notices.append(f"{origin} at {at}: {reason}.")
            await event(tool, "unavailable", started=start, origin=origin, reason=reason)

        def reason(exc):
            if isinstance(exc, BudgetError):
                return "research budget or call allowance refused the operation"
            if isinstance(exc, FetchError):
                return sanitize_error_message(str(exc))
            return f"operation unavailable ({type(exc).__name__})"

        start = time.monotonic()
        inventory = snap.inventory = bool(INVENTORY.search(prompt))
        if re.search(r"\b(?:today|tomorrow|yesterday)\b", prompt, re.I):
            snap.notices.append(f"Relative dates use UTC as of {snap.at.date()}.")
        if inventory:
            await issue(
                "inventory",
                "Flight inventory",
                "no provider is configured to verify fares or availability",
                start,
            )
        local, external = request_scopes(prompt)
        direct = parse_fx(external) if settings.enable_live_fx else None
        if direct:
            plan = ResearchPlan(actions=[FX(tool="fx_rate", **direct)])
        else:
            try:
                result = await executor.execute_structured(
                    run_id=run_id,
                    actor="lead",
                    operation="live_plan",
                    response_model=ResearchPlan,
                    prompt=external,
                    system_prompt="Plan minimal public research. Use FX for currency conversion. "
                    "Use web_search only for public facts. Never include personal "
                    "information, "
                    "private record contents or identifiers in queries. No inventory provider "
                    "is available. For an inventory-only request return no actions. For a mixed "
                    "request "
                    "research the independent public fact. Use absolute dates where relevant. UTC: "
                    + snap.at.isoformat(),
                    max_output_tokens=512,
                    max_attempts=1,
                    expand_truncated_output=False,
                    run_deadline_monotonic=until,
                )
                plan = ResearchPlan.model_validate(result.parsed.model_dump())
            except Exception as exc:
                await issue("planner", "Research planner", reason(exc), start)
                return
        await event(
            "planner",
            "validated",
            started=start,
            actions=[a.tool for a in plan.actions],
            mode="deterministic" if direct else "model",
        )
        if local and fx_intent(external) and all(isinstance(a, FX) for a in plan.actions):
            snap.records_request = local
        if not plan.actions and not inventory:
            await issue("planner", "Research planner", "no usable lookup was proposed", start)
        if inventory:
            clauses = re.split(r"[?;\n]|(?<=[.!])\s+|\b(?:and|also)\b", prompt, flags=re.I)
            if not any(not INVENTORY.search(c) and needs_research(c) for c in clauses):
                if plan.actions:
                    await event("inventory", "declined", reason="No inventory provider")
                return
        pages = 0
        remaining_queries = sum(isinstance(a, Search) for a in plan.actions)
        seen = set()
        # Reserve a page for the typed lookup before either generic query can fill all six.
        for a in sorted(plan.actions, key=lambda action: isinstance(action, Search)):
            start = time.monotonic()
            if isinstance(a, FX):
                if not settings.enable_live_fx:
                    await issue(a.tool, "Currency reference service", "typed FX is disabled", start)
                    continue
                domain = "api.frankfurter.dev"
                await event(
                    a.tool,
                    "validated",
                    args=a.model_dump(mode="json", exclude={"tool"}),
                    domain=domain,
                )
                try:
                    if a.on and a.on > snap.at.date():
                        raise FetchError("A future reference rate cannot be verified")
                    fact = await fx_rate(
                        fetcher,
                        run_id,
                        on=a.on,
                        base=a.base,
                        quote=a.quote,
                        amount=a.amount if a.amount is not None else Decimal(1),
                    )
                    snap.fx = fact
                    snap.assumed_usd = (
                        "$" in external
                        and not re.search(r"\bUSD\b|US\$", external, re.I)
                        and a.base == "USD"
                    )
                    snap.passages.extend(fx_passages(fact))
                    await event(
                        a.tool, "ok", domain=domain, started=start, content_hash=fact.content_hash
                    )
                except Exception as exc:
                    await issue(a.tool, domain, reason(exc), start)
                pages += 1
                continue
            page_allowance = (6 - pages + remaining_queries - 1) // remaining_queries
            remaining_queries -= 1
            if not settings.enable_web_research or (local and fx_intent(external)):
                await issue(
                    a.tool, "Discovery", "web discovery outside the enabled request scope", start
                )
                continue
            if not safe_query(a.query) or (inventory and INVENTORY.search(a.query)):
                await issue(
                    a.tool, "Discovery", "query excluded by privacy or inventory policy", start
                )
                continue
            if pages >= 6:
                await issue(a.tool, f"Discovery for “{a.query}”", "page slots exhausted", start)
                continue
            await event(a.tool, "validated", args={"query": a.query}, domain="api.openai.com")
            try:
                result = await executor.provider.web_search(
                    a.query,
                    run_id=run_id,
                    budget=budget,
                    max_tool_calls=1,
                    run_deadline_monotonic=until,
                )
                rejected = []
                urls = await self.selector(
                    result, limit=page_allowance, rejected=rejected, query=a.query
                )
                for host, message in dict.fromkeys(rejected):
                    await event("select", "excluded", domain=host, reason=message)
                await event(
                    a.tool,
                    "ok",
                    started=start,
                    domain="api.openai.com",
                    actions=result.search_actions,
                    cost_usd=result.usage.actual_cost_usd,
                    content_hash=digest(json.dumps([c.url for c in urls])),
                )
            except Exception as exc:
                await issue(a.tool, f"Discovery for “{a.query}”", reason(exc), start)
                continue
            if not urls:
                await issue(a.tool, f"Discovery for “{a.query}”", "no usable sources", start)
            had_failure = False
            for item in urls:
                if item.url in seen or pages >= 6:
                    await event(
                        "fetch",
                        "excluded",
                        domain=urlsplit(item.url).hostname,
                        reason="duplicate URL or run page limit",
                    )
                    continue
                pages += 1
                seen.add(item.url)
                start = time.monotonic()
                host = urlsplit(item.url).hostname
                await event("fetch", "started", domain=host)
                try:
                    page = await fetcher.fetch(run_id, item.url)
                    pieces, excluded = extract(
                        page,
                        first=1 + sum(p.id.startswith("web_") for p in snap.passages),
                        freshness_days=settings.live_freshness_days,
                        query=a.query,
                    )
                    for x in excluded:
                        await event(
                            "screen",
                            "excluded",
                            domain=host,
                            content_hash=x.text_sha256,
                            reason=x.reason,
                        )
                    if excluded:
                        snap.notices.append(
                            f"{host} at {page.retrieved_at.isoformat()}: "
                            "excluded instruction-like content."
                        )
                    if not pieces:
                        raise FetchError("No usable passages")
                    attribution = (
                        "Official domain"
                        if host.endswith((".gov", ".gov.uk", ".int"))
                        else "Secondary source"
                        if had_failure
                        else "Web source"
                    )
                    snap.passages.extend(replace(p, attribution=attribution) for p in pieces)
                    await event(
                        "fetch", "ok", domain=host, started=start, content_hash=page.content_hash
                    )
                except Exception as exc:
                    had_failure = True
                    await issue("fetch", host, reason(exc), start)
