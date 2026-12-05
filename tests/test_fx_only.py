"""Exercise standalone FX and its fail-closed routing with offline transports."""

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from crewforge.config import CrewForgeSettings
from crewforge.public_mcp_service import PublicJobManager
from crewforge.research.fetch import SecureFetcher, source_attribution
from crewforge.research.routing import research_enabled_for
from crewforge.research.workflow import ResearchWindow
from tests.fake_provider import FakeProvider


@pytest.mark.parametrize(
    "text",
    [
        "What is the rate of photosynthesis?",
        "What is the interest rate?",
        "Birth rate",
        "Describe an exchange of ideas.",
        "Convert USD to INR and INR to USD.",
        "Convert 5 km to miles.",
        "What is the cheapest flight from Mumbai to London tomorrow?",
        "What is the current share price of Zorbex Holdings?",
        "What is the latest news?",
        "Who is the Secretary-General?",
        "Convert CSV to PDF.",
        "Find the GCD of 84 and 36.",
        "Convert USD to INR and explain the tax implications.",
    ],
)
def test_fx_only_nonmatches(text):
    settings = CrewForgeSettings(_env_file=None, enable_live_fx=True, enable_web_research=False)
    assert not research_enabled_for(settings, text)


def test_records_disable_fx_before_reviewing_either_prompt_or_files():
    settings = CrewForgeSettings(_env_file=None, enable_live_fx=True, enable_web_research=False)
    prompt = "Convert 250 US dollars to Indian rupees."
    assert research_enabled_for(settings, prompt)
    assert not research_enabled_for(settings, prompt, ["USD and Indian rupees"])
    assert not research_enabled_for(settings, "What is the amount?", [prompt])
    assert not research_enabled_for(
        settings.model_copy(update={"reference_documents": ["notes"]}), prompt
    )


def test_publisher_role_uses_domain_boundary_and_article_role():
    assert source_attribution("https://www.un.org/pga/81/sg-selection/") == "Official domain"
    assert source_attribution("https://un.org.example/pga/81/sg-selection/") == "Web source"
    assert source_attribution("https://apnews.com/article/report") == "Secondary source"
    assert source_attribution("https://apnews.com/about") == "Web source"


@pytest.mark.parametrize(
    "case,prompt",
    [
        ("decimal", "Convert 1,000.50 US dollars to Indian rupees."),
        ("fractional", "Convert .50 usd to inr."),
        ("weekend", "What was the USD to INR rate on Saturday 6 January 2024?"),
        ("stale", "250 USD in INR"),
        ("down", "250 USD in INR"),
        ("slow", "250 USD in INR"),
        ("bad_json", "250 USD in INR"),
        ("wrong_pair", "250 USD in INR"),
        ("unknown", "Convert 100 USD to ZZZ."),
        ("unprocessable", "250 USD in INR"),
    ],
)
async def test_mocked_public_fx_pair_without_model(tmp_path, case, prompt):
    today = datetime.now(UTC).date()
    stamp = (
        "2024-01-05"
        if case == "weekend"
        else (today - timedelta(days=33) if case == "stale" else today).isoformat()
    )
    requests = []

    async def public_dns(*_):
        return ["8.8.8.8"]

    async def respond(request):
        assert request.headers["host"] == "api.frankfurter.dev"
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        requests.append(request.url.path)
        if case == "slow":
            await asyncio.sleep(1)
        if case == "down":
            return httpx.Response(503)
        if case in {"unknown", "unprocessable"}:
            assert request.url.path.endswith("ZZZ" if case == "unknown" else "INR")
            return httpx.Response(422)
        if case == "bad_json":
            return httpx.Response(
                200, content=b"{broken", headers={"content-type": "application/json"}
            )
        if case == "weekend":
            assert request.url.params["date"] == "2024-01-06"
        return httpx.Response(
            200,
            json={
                "base": "USD",
                "quote": "EUR" if case == "wrong_pair" else "INR",
                "date": stamp,
                "rate": 81.125,
            },
        )

    provider = FakeProvider(handler=lambda *_: pytest.fail("unexpected inference"))
    service = PublicJobManager(
        settings=CrewForgeSettings(
            _env_file=None, enable_live_fx=True, enable_web_research=False, allow_paid_runs=False
        ),
        db_path=tmp_path / "jobs.db",
        budget_db_path=tmp_path / "budget.db",
        provider_factory=lambda _: provider,
    )
    service.research_window = ResearchWindow(
        fetch_factory=lambda b: SecureFetcher(
            b,
            resolver=public_dns,
            transport=httpx.MockTransport(respond),
            timeout=0.1 if case == "slow" else 5,
        )
    )
    answers = []
    for lane in ("network", "baseline"):
        job = await service.enqueue_task(mode=lane, prompt=prompt)
        tid = job["task_id"]
        async with asyncio.timeout(8):
            while (await service.get_task_status(tid))["status"] in ("queued", "running"):  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        result = await service.get_task_result(tid)
        assert result["status"] in ("completed", "partial"), result
        assert result["usage"]["model_calls"] == 0 and result["usage"]["actual_cost_usd"] == 0
        assert result["returned_model"] is None
        answer = result["answer"]
        answers.append(answer)
        assert "https://api.frankfurter.dev/" in answer
        if case in {"decimal", "fractional", "weekend", "stale"}:
            assert f"reference rate dated {stamp}" in answer
            assert result["sources"] and any(
                e["source_ref"].startswith("https://api.frankfurter.dev/")
                for e in result["evidence"]
            )
            if case == "decimal":
                assert "1,000.50 USD × 81.125 = 81,165.56250 INR" in answer
            elif case == "fractional":
                assert "0.50 USD × 81.125 = 40.56250 INR" in answer
            elif case == "weekend":
                assert "weekend" in answer and "2024-01-06" in answer
            else:
                assert "freshness limit" in answer and result["status"] == "partial"
        else:
            assert (
                "could not verify" in answer
                and " = " not in answer
                and result["status"] == "partial"
            )
            expected = {
                "down": "503",
                "slow": "timeout",
                "bad_json": "Invalid Frankfurter",
                "wrong_pair": "Invalid Frankfurter",
                "unknown": "422",
                "unprocessable": "422",
            }
            assert expected[case].lower() in answer.lower()
    assert answers[0] == answers[1] and 1 <= len(requests) <= 2
