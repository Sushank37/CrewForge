"""Offline release checks using the production affirmative orchestration path."""

import json
import time

import pytest

from crewforge.core.baseline import BaselineModelOutput
from crewforge.core.draft_text import clean_record_citations
from crewforge.core.draft_verify import DraftRepair, DraftReview
from crewforge.core.executor import ModelExecutor
from crewforge.core.retrieval import ReferenceDocument
from crewforge.providers.base import ProviderError
from tests.test_affirmative_draft import run_affirmative
from tests.test_draft_verify import approval, general


@pytest.mark.asyncio
@pytest.mark.parametrize("proposed,expected", [("3.25", True), ("5", False)])
async def test_single_example_extension_recomputes_and_reviews(tmp_path, proposed, expected):
    method = "Average the estimate and the quotient of the input by the estimate."
    check = "Check the squared result against the input."
    example = f"Example: For 9 with a guess of 2, the next estimate is {proposed}."
    extensions = []
    reviewed = []

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": method + " " + check}
        data = json.loads(prompt)
        if schema is DraftRepair:
            if "obligation" not in data:
                return {"changes": []}
            extensions.append(data["obligation"])
            return {"changes": [{
                "text": example, "claim_class": "computed", "replaces": None,
                "computation": {
                    "expression": "avg(guess,n/guess)",
                    "variable_bindings": [
                        {"name": "guess", "value": 2, "provenance_ref": "illustrative"},
                        {"name": "n", "value": 9, "provenance_ref": "illustrative"},
                    ],
                    "proposed_result": proposed,
                },
            }]}
        assert schema is DraftReview
        reviewed.extend(c["text"] for c in data["claims"])
        refs = {method: "deliv_1", example: "deliv_2", check: "deliv_3"}
        return {"checks": [approval(c["index"], c["text"], refs[c["text"]])
                           for c in data["claims"]]}

    result, trace = await run_affirmative(tmp_path, handler, "How can I estimate a square root?")
    assert len(extensions) == 1
    assert method in result.answer and check in result.answer
    assert (example in result.answer) == expected
    assert (example in reviewed) == expected
    event, = [e.payload for e in trace.events if e.event_type == "draft_example_checked"]
    assert event["accepted"] == expected and (event["outcome"] == "verified") == expected


@pytest.mark.parametrize("basis,essential,note,visible", [
    ("uncertain", True, False, True),
    ("affirmative", False, False, False),
    ("affirmative", True, True, True),
])
@pytest.mark.asyncio
async def test_release_after_failed_repair_distinguishes_objections(
    tmp_path, basis, essential, note, visible,
):
    disputed = "The applicant must countersign the receipt."
    other = "The committee meets on Monday."

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": other + " " + disputed}
        if schema is DraftRepair:
            return {"changes": []}
        assert schema is DraftReview
        return {"checks": [approval(1, other), {
            "index": 2, "verdict": "unsupported", "objection_basis": basis,
            "essential_to": ["deliv_2"] if essential else [],
            "reason": "The source specifies a signature and leaves the actor unspecified.",
        }]}

    result, _ = await run_affirmative(tmp_path, handler, "State the meeting day. State who signs.")
    assert other in result.answer
    assert (disputed in result.answer) == visible
    assert ("Could not be independently verified" in result.answer) == note


@pytest.mark.asyncio
async def test_named_record_citations_and_antecedent_survive(tmp_path):
    draft = ("Mira's inspection counts because she was an authorized inspector. "
             "That is one approval.")
    doc = ReferenceDocument(doc_id="doc_1", source_ref="doc_1", title="Inspector register",
                            content="Mira and Jo were authorized inspectors. Mira signed.")
    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": draft}
        if schema is DraftRepair:
            return {"changes": []}
        ctx = json.loads(prompt)
        return {"checks": [dict(approval(c["index"], c["text"]),
                                passage_citations=[{"passage_number": 2, "quote": "Mira signed."}])
                           for c in ctx["claims"]]}
    result, _ = await run_affirmative(tmp_path, handler, "State which inspection counts.", [doc])
    assert "Mira was an authorized inspector" in result.answer
    assert result.answer.index("Mira was") < result.answer.index("That is one approval")
    assert "[doc_1] Inspector register" in result.answer
    assert "up_1" not in clean_record_citations("Supported [doc_1, up_1].", {"doc_1"}, {})


@pytest.mark.asyncio
async def test_transient_service_error_retries_inside_reserved_stage_window(tmp_path, monkeypatch):
    calls = []
    deadlines = []
    original = ModelExecutor.execute_structured
    async def observe(self, **kw):
        deadlines.append((kw["operation"], kw["run_deadline_monotonic"], time.monotonic()))
        return await original(self, **kw)
    monkeypatch.setattr(ModelExecutor, "execute_structured", observe)
    first = "The room is open."
    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            calls.append(1)
            if len(calls) == 1:
                return ProviderError("Service temporarily unavailable", provider="fake",
                                     model="offline", status_code=501, code="provider_error")
            return {"answer": first}
        if schema is DraftReview:
            return {"checks": [dict(approval(1, first), coverage=[])]}
        assert schema is DraftRepair
        return {"changes": []}
    result, trace = await run_affirmative(tmp_path, handler, "State whether the room is open.")
    assert first in result.answer and len(calls) == 2
    assert any(e.event_type == "draft_transient_retry" for e in trace.events)
    review = next(d for op, d, _ in deadlines if op == "draft_review")
    repair = next(d for op, d, _ in deadlines if op == "draft_repair")
    assert repair > review + 10


@pytest.mark.asyncio
async def test_reviewer_checks_assignment_of_duty_and_repairs_only_objection(tmp_path, monkeypatch):
    false = "The clerk must obtain the signature."
    fixed = "A signature is required."
    observed = []
    original = ModelExecutor.execute_structured
    async def observe(self, **kw):
        if kw["operation"] == "draft_review":
            observed.append(kw["system_prompt"])
        return await original(self, **kw)
    monkeypatch.setattr(ModelExecutor, "execute_structured", observe)

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": false}
        data = json.loads(prompt)
        if schema is DraftRepair:
            target, = data["failed_claims"]
            return {"changes": [dict(general(fixed), replaces=target["id"])]}
        if data["claims"][0]["text"] == fixed:
            return {"checks": [approval(1, fixed)]}
        return {"checks": [{"index": 1, "verdict": "unsupported", "objection_basis": "affirmative",
                            "reason": "The policy requires a signature but names no collector."}]}
    doc = ReferenceDocument(doc_id="doc_1", source_ref="doc_1", content=fixed)
    result, _ = await run_affirmative(tmp_path, handler, "State what is required.", [doc])
    assert false not in result.answer and fixed in result.answer
    assert all("record assigning that action to that actor" in p for p in observed)
