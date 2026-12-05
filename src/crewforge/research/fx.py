"""Dated ECB reference rates published by Frankfurter v2."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from decimal import Decimal, localcontext

from pydantic import BaseModel

from crewforge.research.fetch import FetchError, SecureFetcher


class LiveFact(BaseModel):
    tool: str
    args: dict[str, str]
    value: Decimal
    unit: str
    reference_rate: Decimal
    source_name: str
    source_url: str
    as_of: date
    retrieved_at: datetime
    content_hash: str

    def render(self, *, assumed_usd: bool = False, heading: str = "Live data") -> str:
        amount = Decimal(self.args["amount"])
        base = self.args["base"]
        lines = [
            f"**{heading}**",
            f"{self.source_name} reference rate dated {self.as_of}: "
            f"1 {base} = {self.reference_rate:f} {self.unit}.",
            f"{amount:,f} {base} × {self.reference_rate:f} = {self.value:,f} {self.unit}.",
        ]
        if assumed_usd:
            lines.append("The dollar sign is interpreted as USD.")
        if target := self.args.get("date"):
            requested = date.fromisoformat(target)
            if self.as_of < requested:
                reason = (
                    "The requested date falls on a weekend."
                    if requested.weekday() >= 5
                    else "The provider returned no newer published reference rate for that date."
                )
                lines.append(f"{reason} The dated lookup for {requested} returned {self.as_of}.")
        lines.append(f"Source: {self.source_url} · Retrieved {self.retrieved_at.isoformat()} UTC.")
        return "\n".join(lines)

    def statement(self) -> str:
        return (
            f"{self.args['amount']} {self.args['base']} = {self.value} {self.unit} "
            f"at the {self.source_name} reference rate of {self.reference_rate} "
            f"{self.unit}/{self.args['base']} dated {self.as_of.isoformat()}."
        )


async def fx_rate(
    fetcher: SecureFetcher,
    run_id: str,
    *,
    base: str,
    quote: str,
    amount: Decimal = Decimal(1),
    on: date | None = None,
) -> LiveFact:
    base, quote = base.upper(), quote.upper()
    if not all(re.fullmatch("[A-Z]{3}", c) for c in (base, quote)) or base == quote:
        raise ValueError("Two distinct three-letter currency codes are required")
    if (
        not isinstance(amount, Decimal)
        or not amount.is_finite()
        or (len(amount.as_tuple().digits) > 40 or abs(amount.as_tuple().exponent) > 40)
    ):
        raise ValueError("A bounded finite Decimal amount is required")
    query = (f"date={on.isoformat()}&" if on else "") + "providers=ecb"
    url = f"https://api.frankfurter.dev/v2/rate/{base}/{quote}?{query}"
    page = await fetcher.fetch(run_id, url)
    if page.url != url or page.media_type != "application/json":
        raise FetchError("Unexpected FX source or media type")
    try:
        row = json.loads(page.body, parse_float=Decimal, parse_int=Decimal)
        if row["base"] != base or row["quote"] != quote:
            raise ValueError
        stamp = date.fromisoformat(row["date"])
        if stamp > (on or page.retrieved_at.date()) or stamp > page.retrieved_at.date():
            raise ValueError
        rate = row["rate"]
        if (
            not isinstance(rate, Decimal)
            or not rate.is_finite()
            or rate <= 0
            or (len(rate.as_tuple().digits) > 40 or abs(rate.as_tuple().exponent) > 40)
        ):
            raise ValueError
    except (TypeError, ValueError, KeyError, RecursionError) as exc:
        raise FetchError("Invalid Frankfurter reference-rate response") from exc
    with localcontext() as ctx:
        ctx.prec = 80
        value = amount * rate
    args = dict(base=base, quote=quote, amount=str(amount))
    if on:
        args["date"] = on.isoformat()
    return LiveFact(
        tool="fx_rate",
        args=args,
        value=value,
        unit=quote,
        reference_rate=rate,
        source_name="ECB via Frankfurter",
        source_url=url,
        as_of=stamp,
        retrieved_at=page.retrieved_at,
        content_hash=page.content_hash,
    )
