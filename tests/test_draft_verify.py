"""Offline regressions for the selectable draft-first path."""

import json

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetManager
from crewforge.core.draft_verify import DraftExtraction, DraftOutput, DraftRepair, DraftReview
from crewforge.core.orchestrator import NetworkRunner
from crewforge.core.retrieval import ReferenceDocument
from crewforge.providers.base import ProviderResponseError
from crewforge.storage.database import Database
from tests.fake_provider import FakeProvider


async def run_case(tmp_path, handler, prompt, docs=(), **kwargs):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "draft.sqlite", enable_draft_verify=True,
        max_retries=0, **kwargs,
    )
    database = Database(settings.db_path)
    try:
        await database.initialize()
        runner = NetworkRunner(provider=FakeProvider(handler=handler), database=database,
                               budget_manager=BudgetManager(database, settings), settings=settings)
        result = await runner.run(prompt, reference_documents=list(docs))
        return result, await database.get_run_trace(result.run_id)
    finally:
        await database.close()


def approval(index, text, ref="deliv_1"):
    return {"index": index, "verdict": "supported", "reason": "Independently checked.",
            "coverage": [{"requirement": ref, "quote": text}]}


@pytest.mark.asyncio
async def test_draft_verifies_example_and_repairs_missing_quote_only(tmp_path):
    rule = "Average the guess and the radicand divided by the guess."
    wrong = "Example: For 9 with a guess of 2, the next estimate is 4."
    good = "Example: For 9 with a guess of 2, the next estimate is 3.25."
    seen = []

    def handler(prompt, schema):
        context = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": f"{rule}\n{wrong}", "requirements": ["Give rule", "Show example"]}
        if schema is DraftExtraction:
            claims = []
            if rule in context["sections"][0]:
                claims.append({"text": rule, "claim_class": "general_knowledge"})
            text = good if good in context["sections"][0] else wrong
            claims.append({"text": text, "claim_class": "computed", "computation": {
                "expression": "avg(guess,n/guess)",
                "variable_bindings": [
                    {"name": "guess", "value": 2, "provenance_ref": "illustrative"},
                    {"name": "n", "value": 9, "provenance_ref": "illustrative"},
                ],
                "proposed_result": "3.25" if text == good else "4",
            }})
            return {"claims": claims}
        if schema is DraftReview:
            claim, = context["claims"]
            assert "sections" not in context and "answer" not in context
            seen.append(claim["text"])
            return {"checks": [approval(1, claim["text"],
                                       "deliv_1" if claim["text"] == rule else "deliv_2")]}
        assert schema is DraftRepair
        failed, = context["failed_claims"]
        assert "arithmetic" in failed["reason"]
        assert "deliv_2" in context["open_requirements"] and rule not in prompt
        return {"changes": [{"replaces": failed["id"], "text": good}]}

    result, trace = await run_case(tmp_path, handler, "Explain Newton's method with an example.")
    assert result.verification is not None, result.error
    assert result.status.value == "completed"
    assert rule in result.answer and good in result.answer and wrong not in result.answer
    assert seen == [rule, good]
    assert [r.computed_result for r in trace.tool_executions] == ["3.25", "3.25"]
    assert result.usage.model_calls == 6


@pytest.mark.asyncio
async def test_draft_record_faults_and_scoped_conflicts(tmp_path):
    valid = "Mira signed the current release."
    wrong_source = "Ivo authorized the current release."
    superseded = "The earlier authorization still applies."
    off_scope = "Rin signed the current release."
    pronoun = "She signed the current release."
    fragment = "The current rule applies when the."
    texts = [valid, wrong_source, superseded, off_scope, pronoun, fragment]
    numbered = [2, 1, 1, 3, 2, 1]
    quotes = [
        valid, "Ivo authorized the current release.", "The earlier release was superseded.",
        "Rin signed a separate release.", valid, "The earlier release was superseded.",
    ]
    calls = []

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": "\n".join(texts), "requirements": ["Name who signed"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": text, "claim_class": "record_grounded", "passages": [ref], "quote": quote}
                for text, ref, quote in zip(texts, numbered, quotes, strict=True)
            ] + [{"text": valid}]}
        if schema is DraftReview:
            rows = ctx["claims"]
            calls.append([c["text"] for c in rows])
            if len(rows) == 1:
                assert rows[0]["index"] == 1 and rows[0]["text"] == valid
                return {"checks": [approval(1, valid)]}
            assert [c["text"] for c in rows] == [valid, superseded, off_scope]
            statuses = [
                approval(1, valid),
                {"index": 1, "verdict": "unsupported", "reason": "Conflicting duplicate."},
                {"index": 2, "verdict": "contradicted", "reason": "Superseded authorization."},
                {"index": 3, "verdict": "unsupported", "reason": "Wrong release scope."},
                {"index": 100, "verdict": "supported", "reason": "Invalid index."},
            ]
            return {"checks": statuses}
        assert schema is DraftRepair
        assert len(ctx["failed_claims"]) == 5
        return {"changes": []}

    docs = [ReferenceDocument(doc_id="doc_1", source_ref="doc_1", title="Register",
                              content="The earlier release was superseded. "
                                      "Mira signed the current release. "
                                      "Rin signed a separate release.")]
    result, trace = await run_case(tmp_path, handler, "Use the register. Name who signed.", docs)
    assert calls == [[valid, superseded, off_scope], [valid]]
    assert result.status.value == "completed" and valid in result.answer
    assert all(text not in result.answer for text in texts[1:])
    assert len([v for v in trace.review_verdicts if v.decision.value != "approve"]) == 5
    assert trace.honesty_gate.passed
    assert any(e.payload.get("raw_output") for e in trace.events
               if e.event_type == "draft_review_recorded")


@pytest.mark.asyncio
async def test_draft_rejects_live_fare_and_missing_quote(tmp_path):
    bad = "Flight AX123 costs $289 tomorrow."
    good = "Current fares cannot be verified without live listings."

    def handler(prompt, schema):
        if schema is DraftOutput:
            return {"answer": f"{bad}\n{good}", "requirements": ["Explain availability"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": bad, "claim_class": "live_data"},
                {"text": good, "claim_class": "general_knowledge"},
            ]}
        if schema is DraftReview:
            assert [c["text"] for c in json.loads(prompt)["claims"]] == [good]
            return {"checks": [approval(1, "This coverage text is absent from the draft.")]}
        assert schema is DraftRepair
        assert json.loads(prompt)["open_requirements"] == {"deliv_1": "Explain availability"}
        return {"changes": []}

    result, trace = await run_case(tmp_path, handler, "What flight is cheapest tomorrow?")
    assert result.status.value == "partial"
    assert good in result.answer and bad not in result.answer
    assert any("Live data" in v.rationale for v in trace.review_verdicts)


@pytest.mark.asyncio
async def test_draft_review_ladder_does_not_consume_other_chunk(tmp_path):
    statements = [f"Proposition {i} has its own independent proof." for i in range(11)]
    call_sizes = []

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": "\n".join(statements),
                    "requirements": ["Report the final proposition"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": text, "claim_class": "general_knowledge"} for text in statements
            ]}
        if schema is DraftReview:
            call_sizes.append(len(ctx["claims"]))
            if len(ctx["claims"]) == 10:
                return ProviderResponseError(
                    "Output limit", code="truncated_response", provider="fake", model="fake-model",
                )
            return {"checks": [approval(1, statements[-1])]}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_case(
        tmp_path, handler, "Report the final proposition", review_max_output_tokens=100,
        structured_recovery_max_output_tokens=400,
    )
    assert call_sizes == [10, 10, 10, 1]
    assert statements[-1] in result.answer and statements[0] not in result.answer
    assert result.usage.model_calls <= 16
    assert len([v for v in trace.review_verdicts if v.decision.value == "unresolved"]) == 10


def test_extraction_anchors_full_assertions():
    from crewforge.core.draft_verify import _draft_offset

    assert _draft_offset("The register says the test may not begin.", "the test may") == -1
    assert _draft_offset("The example is 3.25 exactly.", "The example is 3.") == -1
    draft = "A condition applies. A separate fact follows."
    assert _draft_offset(draft, "A separate fact follows.") > 0
