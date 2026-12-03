
import pytest

from crewforge.core.baseline import BaselineModelOutput
from crewforge.core.draft_verify import DraftRepair
from tests.test_affirmative_draft import run_affirmative
from tests.test_draft_verify import approval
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


@pytest.mark.asyncio
async def test_unscoped_iteration_flag_requires_a_boundary_check(tmp_path):
    claim = "Every iteration improves the estimate."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": claim}
        if schema is DraftRepair:
            return {"changes": []}
        return {"checks": [approval(1, claim)]}
    result, trace = await run_affirmative(tmp_path, handler, "Explain convergence.")
    assert any(e.event_type == "draft_math_boundary_flagged" for e in trace.events)
    assert result.status.value != "completed"
    assert claim not in result.answer or "verified" in result.answer.lower()
