"""Production-path regressions for affirmative draft review and release."""

import json

import pytest

from crewforge.core.baseline import BaselineModelOutput
from crewforge.core.draft_text import (
    affirmative_decision,
    disproved_principal_value,
    explicit_request_items,
    make_self_contained,
)
from crewforge.core.draft_verify import DraftRepair, DraftReview
from tests.fake_provider import FakeProvider
from tests.test_draft_verify import approval, general, run_case
from tests.test_single_draft_verify import document


async def run_affirmative(tmp_path, handler, prompt, docs=()):
    return await run_case(
        tmp_path, handler, prompt, docs, provider=FakeProvider(handler=handler),
        draft_verify_strategy="affirmative_draft",
    )


@pytest.mark.asyncio
async def test_unreviewed_grant_amount_stays_in_the_draft(tmp_path):
    first = "The eligible base is $24,000."
    second = "The resulting award is $6,000."
    draft = f"**Calculation**\n\n{first} {second}"

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": draft}
        context = json.loads(prompt)
        if schema is DraftReview:
            return {"checks": [approval(1, first)]}
        assert schema is DraftRepair
        assert not context["failed_claims"]
        return {"changes": []}

    result, trace = await run_affirmative(
        tmp_path, handler, "State the eligible base. State the resulting award.",
    )
    assert result.answer == draft
    assert result.answer_status == "completed_with_unverified"
    assert result.status.value == "partial"
    assert result.verification.answer_complete is False
    diff = next(event.payload for event in trace.events if event.event_type == "draft_release_diff")
    assert len(diff["not_independently_verified"]) == 1
    assert not diff["unverified"]


@pytest.mark.parametrize("valid_quote", [True, False])
@pytest.mark.asyncio
async def test_compound_coverage_requires_all_quotes_from_supported_claims(tmp_path, valid_quote):
    first = "Expenses are eligible when paid by the applicant."
    second = "The submission deadline is 31 March."
    draft = f"{first}\n\n{second}"

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": draft}
        if schema is DraftRepair:
            assert not valid_quote
            assert json.loads(prompt)["open_requirements"]
            return {"changes": []}
        assert schema is DraftReview
        return {
            "checks": [dict(approval(i, statement), coverage=[])
                       for i, statement in enumerate((first, second), 1)],
            "joint_coverage": [{
                "requirement": "deliv_1",
                "quotes": [first, second if valid_quote else "The deadline is 14 May."],
            }],
        }

    result, trace = await run_affirmative(
        tmp_path, handler, "Explain eligibility and the deadline.",
    )
    assert result.answer == draft
    assert result.verification.answer_complete == valid_quote
    diff = next(event.payload for event in trace.events if event.event_type == "draft_release_diff")
    assert bool(diff["joint_coverage"]) == valid_quote


@pytest.mark.parametrize("worse", [True, False])
@pytest.mark.asyncio
async def test_only_objection_repaired_and_other_claims_protected(tmp_path, worse):
    first = "The procedure requires a signed form."
    wrong = "The previously submitted form is unsigned."
    corrected = "The previously submitted form is signed."
    calls = []

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": f"{first}\n\n{wrong}"}
        context = json.loads(prompt)
        if schema is DraftRepair:
            target, = context["failed_claims"]
            assert target["claim"] == wrong and target["reason"] == "The record shows a signature."
            calls.append(schema)
            ownership = "protected-id" if worse else target["id"]
            return {"changes": [{**general(corrected), "replaces": ownership}]}
        assert schema is DraftReview
        if context["claims"][0]["text"] == corrected:
            return {"checks": [approval(1, corrected, "deliv_2")]}
        return {"checks": [approval(1, first), {
            "index": 2, "verdict": "contradicted", "reason": "The record shows a signature.",
        }]}

    result, trace = await run_affirmative(
        tmp_path, handler, "State the procedure. State whether the submitted form is signed.",
    )
    assert len(calls) == 1
    assert first in result.answer and wrong not in result.answer
    assert (corrected in result.answer) is not worse
    assert any(e.event_type == "draft_repair_discarded" for e in trace.events) is worse


def test_actual_requests_and_principal_square_root_boundary():
    request = (
        "The office opens at noon. Use only the records. State who signed the permit. "
        "Explain the cutoff and its consequence. Use bullets."
    )
    assert explicit_request_items(request) == [
        "State who signed the permit.", "Explain the cutoff and its consequence.",
    ]
    assert disproved_principal_value(
        "For a positive number n, an estimate r is approximately its square root "
        "when r multiplied by itself is approximately n."
    )
    assert not disproved_principal_value(
        "For a positive number n, a nonnegative estimate r is approximately its square root "
        "when r multiplied by itself is approximately n."
    )
    assert make_self_contained(
        "Mira signed the permit because she was authorized.", "",
        "Mira signed the permit. Mira was authorized.",
    ) == "Mira signed the permit because Mira was authorized."
    assert make_self_contained(
        "It must be signed before 16:40.", "Ruth may provide it.", "",
    ) == "It must be signed before 16:40."
    assert make_self_contained(
        "Mira’s 11:00 signature is for Research because her delegation covers Research.",
        "", "Mira is authorized for Research.",
    ) == "Mira’s 11:00 signature is for Research because Mira’s delegation covers Research."


def test_essential_unsupported_claim_keeps_its_place_but_known_falsehood_is_removed():
    draft = "The procedure ends at 3 p.m."
    postponed = affirmative_decision(draft, objection="No cutoff in the available records.")
    assert postponed.disposition == "marked_unverified"
    assert postponed.text.startswith(draft)
    assert affirmative_decision(draft, hard_block=True).text == ""
    assert affirmative_decision(draft, objection="Unsupported.", complete_without=True).text == ""


def test_unconfirmed_arrival_airports_removed_without_losing_search_guidance():
    source = (
        "Please check a live booking site for the date you mean by “tomorrow” "
        "(Mumbai’s BOM to London, usually LHR or LGW), or share search results and I can compare."
    )
    decision = affirmative_decision(source, needs_confirmation=True)
    assert decision.disposition == "rewritten"
    assert decision.text == (
        "Please check a live booking site for the date you mean by “tomorrow”, "
        "or share search results and I can compare."
    )


@pytest.mark.asyncio
async def test_unconfirmed_airport_frequency_and_unstated_role_do_not_release(tmp_path):
    guidance = "Compare dates and verify live fares before booking."
    frequency = "Flights usually arrive at London Heathrow or Gatwick."
    role = "Mira is the finance officer."

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": f"{guidance} {frequency} {role}"}
        context = json.loads(prompt)
        if schema is DraftRepair:
            return {"changes": []}
        assert schema is DraftReview
        assert "general_knowledge" in json.dumps(context["claims"][1])
        return {"checks": [approval(1, guidance), approval(2, frequency)]}

    result, _ = await run_affirmative(
        tmp_path, handler, "Give general flight-search guidance.",
        [document("doc_1", "Mira prepared the trip request.")],
    )
    assert guidance in result.answer
    assert frequency not in result.answer and role not in result.answer
