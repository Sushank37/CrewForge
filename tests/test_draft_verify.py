"""Offline regressions for the selectable draft-first path."""

import json
from pathlib import Path

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetManager
from crewforge.core.draft_verify import (
    DraftAtom,
    DraftExtraction,
    DraftOutput,
    DraftRepair,
    DraftReview,
    DraftVerifyPipeline,
)
from crewforge.core.executor import ModelExecutor
from crewforge.core.ledger import ClaimLedger
from crewforge.core.orchestrator import NetworkRunner
from crewforge.core.retrieval import ReferenceDocument
from crewforge.providers.base import ProviderError, ProviderResponseError, ProviderTimeoutError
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
                claims.append({"text": rule, "claim_class": "record_grounded",
                               "passages": [0, 19], "quote": "An irrelevant quote."})
            text = good if good in context["sections"][0] else wrong
            claims.append({"text": text, "claim_class": "record_grounded",
                           "passages": [0, 19], "quote": "An irrelevant quote.",
                           "computation": {
                "expression": "avg(guess,n/guess)",
                "variable_bindings": [
                    {"name": "guess", "value": 2, "provenance_ref": "illustrative"},
                    {"name": "n", "value": 9, "provenance_ref": "illustrative"},
                ],
                "proposed_result": "3.25" if text == good else "4",
            }})
            return {"claims": claims}
        if schema is DraftReview:
            assert "sections" not in context and "answer" not in context
            for claim in context["claims"]:
                assert claim["passages"] == [] and claim["quote"] is None
                seen.append(claim["text"])
                if claim["text"] == wrong:
                    assert "arithmetic" in claim["checker_diagnostic"]
            return {"checks": [
                approval(c["index"], c["text"], "deliv_1" if c["text"] == rule else "deliv_2")
                for c in context["claims"]
            ]}
        assert schema is DraftRepair
        assert not context["failed_claims"]
        assert "deliv_2" in context["open_requirements"] and rule not in prompt
        assert wrong not in prompt
        return {"changes": [{"replaces": None, "text": good}]}

    result, trace = await run_case(tmp_path, handler, "Explain Newton's method with an example.")
    assert result.verification is not None, result.error
    assert result.status.value == "completed"
    assert rule in result.answer and good in result.answer and wrong not in result.answer
    assert seen == [rule, wrong, good]
    assert any(e.event_type == "draft_checker_fault" for e in trace.events)
    summary = next(e.payload for e in trace.events if e.event_type == "draft_verify_summary")
    assert summary["claims_by_class"] == {"general_knowledge": 1, "computed": 2}
    assert summary["repair_loops"] == 1 and summary["reviewer_verdicts"] == {"supported": 3}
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
            claims = json.loads(prompt)["claims"]
            assert [c["text"] for c in claims] == [good, bad]
            return {"checks": [approval(1, "This coverage text is absent from the draft."),
                               approval(2, bad)]}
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


@pytest.mark.asyncio
async def test_replay_all_recorded_paid_extractor_and_repair_artifacts(tmp_path):
    path = Path(__file__).parent / "fixtures" / "draft_verify_sqrt_replay.json"
    archived = json.loads(path.read_text())
    settings = CrewForgeSettings(_env_file=None, db_path=tmp_path / "replay.sqlite")
    db = Database(settings.db_path)
    retained = repairs = 0
    try:
        await db.initialize()
        await db.create_run("replay", "network", "Explain square-root calculation.",
                            settings.to_run_config())
        pipeline = DraftVerifyPipeline(
            executor=ModelExecutor(provider=FakeProvider(), database=db, settings=settings,
                                   budget_manager=BudgetManager(db, settings)),
            database=db, ledger=ClaimLedger(db),
        )
        for run in archived["runs"]:
            assert DraftOutput.model_validate({"answer": run["draft"]}).answer == run["draft"]
            for patches in run["repair_proposals"]:
                output = DraftRepair.model_validate({"changes": patches})
                assert [p.model_dump() for p in output.changes] == patches
                repairs += 1
            for batch in run["extractions"]:
                assert batch["proposed_count"] >= len(batch["retained"])
                for row in batch["retained"]:
                    assert row["historical_failure"] == "A numbered passage does not exist."
                    atom = DraftAtom.model_validate({
                        **row, "passages": [0, 27], "quote": "Unavailable historical citation.",
                    })
                    result = await pipeline._check(
                        "replay", "lead", None, "", atom, [], (retained, 0, 0), row["text"],
                    )
                    assert result.failure != row["historical_failure"]
                    assert result.atom.passages == [] and result.atom.quote is None
                    assert result.atom.claim_class != "record_grounded"
                    retained += 1
    finally:
        await db.close()
    assert (retained, repairs) == (97, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, None])
async def test_every_draft_stage_retries_transient_errors_once(tmp_path, status):
    claim = "The original statement is verified."
    add = "A second verified proposition fills the gap."
    attempts = {}

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        key = (schema, tuple(ctx.get("sections", [])), len(ctx.get("claims", [])))
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] == 1:
            if status is None:
                return ProviderTimeoutError("Timed out.", provider="fake", model="m")
            return ProviderError("Transient HTTP response.", code="api_error", status_code=status,
                                 provider="fake", model="m")
        if schema is DraftOutput:
            return {"answer": claim, "requirements": ["Give the claim", "Fill the gap"]}
        if schema is DraftExtraction:
            return {"claims": [{"text": ctx["sections"][0], "claim_class": "general_knowledge"}]}
        if schema is DraftRepair:
            return {"changes": [{"text": add}]}
        assert schema is DraftReview
        text = ctx["claims"][0]["text"]
        return {"checks": [approval(1, text, "deliv_1" if text == claim else "deliv_2")]}

    result, trace = await run_case(tmp_path, handler, "Give both verified results.")
    retries = [e.payload["operation"] for e in trace.events
               if e.event_type == "draft_transient_retry"]
    assert {"draft_answer", "draft_extract", "draft_review", "draft_repair"} <= set(retries)
    assert result.usage.model_calls <= 16
    assert result.status.value == "completed"
    assert claim in result.answer and add in result.answer
