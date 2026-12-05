from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.research.currencies import parse_fx
from crewforge.research.evidence import Snapshot, fx_passages
from crewforge.research.extract import Passage, extract
from crewforge.research.fetch import Page
from crewforge.research.fx import LiveFact
from crewforge.research.routing import request_scopes, research_enabled_for

STAMP = datetime(2026, 12, 5, tzinfo=UTC)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "What is today's USD to INR exchange rate, and how much is 250 USD in INR?",
            ("USD", "INR", Decimal(250), None),
        ),
        (
            "Convert 1,000 euros to Japanese yen at the latest rate.",
            ("EUR", "JPY", Decimal(1000), None),
        ),
        (
            "What was the EUR to USD rate on Saturday 5 December 2026?",
            ("EUR", "USD", None, date(2026, 12, 5)),
        ),
        ("Convert 100 USD to ZZZ.", ("USD", "ZZZ", Decimal(100), None)),
    ],
)
def test_parse_explicit_requests(text, expected):
    action = parse_fx(text)
    assert (action["base"], action["quote"], action["amount"], action["on"]) == expected


def test_split_scope_and_independent_flags():
    prompt = ("Use only the attached records. Can it be paid? "
              "Also convert $1,640 to INR at the latest rate.")
    local, external = request_scopes(prompt)
    assert local.endswith("Can it be paid") and external.startswith("convert")
    assert parse_fx(external) is None  # bare dollar sign is ambiguous
    for fx in (True, False):
        for web in (True, False):
            s = CrewForgeSettings(_env_file=None, enable_live_fx=fx, enable_web_research=web)
            assert research_enabled_for(s, prompt) == (fx and web)
            assert research_enabled_for(s, "What is the latest release?") == web
            assert not research_enabled_for(s, "Use only the records. Who is currently eligible?")


def test_pilot_conversion_survives_dated_block_and_untrusted_numbers_do_not():
    fact = LiveFact(
        tool="fx_rate",
        args={"base": "USD", "quote": "INR", "amount": "250"},
        value=Decimal("23245.00"),
        unit="INR",
        reference_rate=Decimal("92.98"),
        source_name="ECB via Frankfurter",
        source_url="https://api.frankfurter.dev/v2/rate/USD/INR",
        as_of=date(2026, 12, 4),
        retrieved_at=STAMP,
        content_hash="fixture",
    )
    snap = Snapshot(STAMP, fx_passages(fact), fx=fact)
    claim = "At that rate, 250 USD equals 23,245 INR, “250 USD × 92.98 = 23245.00 INR” [fx_2]."
    assert snap.check(claim) is None
    assert snap.check(claim.replace("23,245 INR", "23,246 INR"))
    assert "23,245.00 INR" in snap.report("")
    assert "reference rate dated 2026-12-04" in snap.report("")


def test_bank_quote_with_auto_rendered_date():
    p = Passage(
        "web_11",
        "Current Bank Rate 4%",
        "https://bank.example/rate",
        "Bank",
        "bank.example",
        date(2026, 7, 30),
        STAMP,
        True,
        "fixture",
    )
    s = Snapshot(STAMP, [p])
    claim = (
        "The latest supplied Bank of England page record states “Current Bank Rate 4%” [web_11]."
    )
    assert s.check(claim) is None
    assert "2026-07-30" in s.report(claim)
    assert s.check("It remains 5%: “Current Bank Rate 4%” [web_11].")


def test_visible_result_after_irrelevant_page_lead():
    page = Page(
        "https://catalog.example/release",
        "text/html",
        b"<p>Browse older items</p>" * 30 + b'<p data-private="1">Hidden version 7</p>'
        b'<style>[data-private="1"] {display:none}</style>'
        b'<p>Latest stable release version 3.7.2</p>'
        b"<p>Version 3.7.2 released 4 May</p>",
        STAMP,
    )
    passages, _ = extract(page, query="stable release version")
    assert any("4 May" in p.text for p in passages)
    assert not any("Hidden" in p.text for p in passages)
