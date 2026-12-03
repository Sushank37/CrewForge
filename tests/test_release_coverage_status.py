import json

import pytest

from crewforge.core.baseline import BaselineModelOutput
from crewforge.core.draft_verify import DraftRepair
from tests.fake_provider import FakeProvider
from tests.test_affirmative_draft import run_affirmative
from tests.test_draft_verify import approval, run_case
from tests.test_single_draft_verify import document


@pytest.mark.asyncio
async def test_quote_for_method_cannot_complete_missing_demonstration(tmp_path):
    method = "Average the observations."
    check = "Check the total against the original observations."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": method + " " + check}
        if schema is DraftRepair:
            return {"changes": []}
        return {"checks": [approval(1, method), approval(2, check, "deliv_3")]}

    result, trace = await run_affirmative(tmp_path, handler, "How can I estimate the mean?")
    assert result.status.value == "partial" and result.answer_status == "completed_with_unverified"
    assert result.verification.answer_complete is False
    assert any("concrete worked example" in reason for reason in result.missing_information)
    event = next(e for e in trace.events if e.event_type == "draft_verify_summary")
    assert event.payload["status_reasons"]


@pytest.mark.asyncio
async def test_duty_objection_cannot_remove_necessary_actions(tmp_path):
    claim = "Before entry is allowed, the curator must obtain a countersignature and record a test."
    rule = "Entry requires a countersignature and a recorded test."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": claim}
        if schema is DraftRepair:
            return {"changes": []}
        return {"checks": [{"index": 1, "verdict": "unsupported", "essential_to": [],
                            "reason": "The records require both actions but do not assign the "
                                      "curator the duty to perform them."}]}

    result, _ = await run_affirmative(tmp_path, handler, "Tell me what must happen before entry.",
                                      [document("doc_1", rule)])
    assert "obtain a countersignature and record a test" in result.answer
    assert "the curator must" not in result.answer
    assert result.status.value == "partial"


@pytest.mark.asyncio
async def test_generic_compound_show_request_needs_component_workings(tmp_path):
    draft = "The weighted total is 90, the rate is 2%, and the remaining margin is 7."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": draft}
        if schema is DraftRepair:
            return {"changes": []}
        return {"checks": [approval(1, draft)]}

    result, _ = await run_affirmative(tmp_path, handler,
                                      "Show the weighted total, rate, and remaining margin.")
    assert draft in result.answer
    assert result.status.value == "partial"
    assert any("weighted total" in reason for reason in result.missing_information)


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.asyncio
async def test_unscoped_iteration_flag_requires_opt_in(tmp_path, opt_in):
    claim = "Every iteration improves the estimate."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": claim}
        if schema is DraftRepair:
            return {"changes": []}
        return {"checks": [approval(1, claim)]}
    options = {"draft_verify_require_boundary_check": True} if opt_in else {}
    result, trace = await run_case(
        tmp_path, handler, "Explain convergence.", provider=FakeProvider(handler=handler),
        draft_verify_strategy="affirmative_draft", **options,
    )
    assert any(e.event_type == "draft_math_boundary_flagged" for e in trace.events) == opt_in
    assert (result.status.value == "completed") != opt_in


@pytest.mark.parametrize(("bad_first", "max_calls"), [(False, 8), (True, 8), (True, 4)])
@pytest.mark.asyncio
async def test_repair_retains_independently_supported_sentence(tmp_path, bad_first, max_calls):
    original = "The application is decided by lottery."
    good = "The application is decided by a recorded vote."
    bad = "Every recorded vote must be unanimous."
    compound = " ".join([bad, good] if bad_first else [good, bad])

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": original}
        ctx = json.loads(prompt)
        if schema is DraftRepair:
            return {"changes": [{"text": compound, "claim_class": "general_knowledge",
                                 "replaces": ctx["failed_claims"][0]["id"]}]}
        checks = []
        for item in ctx["claims"]:
            i, text = item["index"], item["text"]
            if text == good:
                checks.append(approval(i, good))
            else:
                checks.append({"index": i, "verdict": "contradicted",
                               "reason": "The source specifies majority vote."})
        return {"checks": checks}

    result, trace = await run_case(
        tmp_path, handler, "State how the application is decided.",
        [document("doc_1", "The application is decided by a recorded majority vote.")],
        provider=FakeProvider(handler=handler), draft_verify_strategy="affirmative_draft",
        draft_verify_max_calls=max_calls,
    )
    assert good in result.answer and bad not in result.answer and original not in result.answer
    assert result.status.value == "completed"
    assert any(e.event_type == "draft_repair_sentences_checked" for e in trace.events)
