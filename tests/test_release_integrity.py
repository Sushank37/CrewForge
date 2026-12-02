"""Scripted failure and negative controls for the ordinary network release path."""

import asyncio
import json
import re

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetManager
from crewforge.core.orchestrator import NetworkRunner
from crewforge.core.planner import DocumentPlan
from crewforge.core.retrieval import ReferenceDocument
from crewforge.core.reviewer import DocumentReview
from crewforge.core.synthesis import DocumentAnswerAudit
from crewforge.core.worker import (
    DocumentReading,
    IndexedDocumentReading,
    IndexedDocumentSalvage,
    records_style_request,
)
from crewforge.providers.base import ProviderResponseError
from crewforge.schemas import (
    ClaimCategory,
    PlannerOutput,
    ReviewerBatchOutput,
    RevisionOutput,
    SpecialistOutput,
    UsageMetrics,
)
from crewforge.storage.database import Database
from tests.fake_provider import FakeProvider, with_document_audit_quotes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("site", "reorder", "block"), [("Harbor", False, False), ("Inlet", True, False),
                                  ("Summit", True, True)],
)
async def test_record_atoms_survive_schema_conflicts_and_are_audited(
    tmp_path, site, reorder, block,
):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "runs.sqlite",
        enable_v7_collaboration=True, enable_compact_construction=True,
        max_retries=0, separate_review_dimensions=False, document_worker_max_partitions=1,
    )
    records = [
        ("Routing rule", "A supervisor may delegate to an engineer by a signed amendment."),
        ("Latest register", f"{site} accepted the signed dispatch amendment."),
        ("Obsolete record", "The original register limits dispatch to the supervisor."),
        ("Other site", "Offshore signed the calibration exception."),
    ]
    if reorder:
        records.reverse()
    good = f"{site} may dispatch under the signed amendment."
    needed = "The engineer must log the delegated dispatch."
    wrong = f"{site} also has the calibration exception."
    stale = "The original restriction still prohibits delegation."
    log_rule = "A delegated dispatch must be logged by the engineer."
    records.append(("Logging rule", log_rule))
    calls = []

    def handler(prompt, model):
        calls.append(model.__name__)
        if model is DocumentPlan:
            return {"deliverables": ["Explain dispatch permission and the logging obligation"]}
        ctx = json.loads(prompt)
        if model is DocumentReading:
            passages = ctx.get("passages", ctx.get("records", []))
            passage_map = {p["text"]: p["number"] for p in passages}

            def finding(answer, citations):
                return {"answer": answer, "deliverable_refs": ["deliv_1"],
                        "passage_numbers": [passage_map[c] for c in citations]}

            if "missing_parts" in ctx:
                assert ctx["approved_atoms_to_keep"] == [good]
                assert "logging" in repr(ctx["missing_parts"])
                return {"findings": [
                    finding(needed, [log_rule]),
                    {"answer": "Truncated " * 100, "deliverable_refs": ["deliv_1"]},
                ]}
            return {"findings": [
                finding(good, [records[0][1], f"{site} accepted the signed dispatch amendment."]),
                finding(wrong, ["Offshore signed the calibration exception."]),
                finding(stale, ["The original register limits dispatch to the supervisor."]),
                finding("An overlong finding " + "adds further details " * 16 + "because,",
                        [log_rule]),
                {"answer": "This has a fabricated passage.", "deliverable_refs": ["deliv_1"],
                 "passage_numbers": [500]},
            ]}
        if model is DocumentReview:
            checks = []
            for claim in ctx["claims"]:
                text = claim["finding"]
                check = {"claim": claim["claim"], "supported": text not in {wrong, stale}}
                if text == good:
                    check["missing_part"] = "The logging obligation still needs a finding."
                    check["covers"] = ["deliv_1"]
                if text == wrong:
                    check["correction"] = "This exception belongs to a different entity."
                if text == stale:
                    check["correction"] = "The signed amendment supersedes the restriction."
                checks.append(check)
            if any(c["finding"] == good for c in ctx["claims"]):
                conflict = next(i for i in checks if not i["supported"])
                checks += [checks[0], {**conflict, "supported": True},
                           {"claim": -4, "supported": True}, {"claim": 400, "supported": False}]
            return {"checks": checks}
        assert model is DocumentAnswerAudit
        assert [entry["text"] for entry in ctx["answer"]] == [good, needed]
        return {"safe": not block, "complete": not block,
                "covered_deliverable_ids": ["deliv_1"],
                "reason": "Independent check of both jointly displayed propositions."}

    db = Database(settings.db_path)
    try:
        await db.initialize()
        runner = NetworkRunner(
            provider=FakeProvider(handler=with_document_audit_quotes(handler)), database=db,
            budget_manager=BudgetManager(db, settings), settings=settings,
        )
        result = await runner.run(
            "Use the attached policy and register. Determine whether dispatch is allowed "
            "and explain any logging obligation.",
            reference_documents=[
                ReferenceDocument(
                    doc_id=f"doc_{i}", source_ref=f"doc_{i}", title=title, content=body,
                )
                for i, (title, body) in enumerate(records, 1)
            ],
        )
        trace = await db.get_run_trace(result.run_id)
        assert trace is not None
    finally:
        await db.close()

    assert calls.count("DocumentReview") == 3  # initial, conflicting index only, repaired atom
    assert calls.count("DocumentReading") == 2  # original proposals and one missing-part repair
    assert "SynthesisOutput" not in calls
    assert result.verification.answer_complete is (not block)
    assert (good in result.answer) is (not block)
    assert (needed in result.answer) is (not block)
    assert trace.honesty_gate.release_mode == ("blocked" if block else "full")
    assert wrong not in result.answer and stale not in result.answer
    assert not any("because," in c.statement or "fabricated passage" in c.statement
                   for c in trace.claims)
    atom = next(c for c in trace.claims if c.statement == good)
    assert atom.category == ClaimCategory.INFERENCE and atom.premise_refs
    individual = next(v for v in trace.review_verdicts if v.claim_id == atom.claim_id)
    assert individual.decision.value == "approve"
    assert individual.required_correction == "The logging obligation still needs a finding."
    assert not individual.covered_deliverable_refs
    for text in (wrong, stale):
        rejected = next(c for c in trace.claims if c.statement == text)
        assert rejected.status.value == "rejected"


@pytest.mark.asyncio
async def test_illustrative_math_repairs_undefined_binding_and_rejects_factual_reuse(tmp_path):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "runs.sqlite", max_retries=0,
        separate_review_dimensions=False, max_model_calls_per_run=12,
        enable_deterministic_synthesis_fast_path=True,
    )
    statement = "Example: Starting at 3 for 10, the next estimate is 3.1667."
    factual = "The measured value of the physical sample is 3.1667."
    explanation = "Average the current estimate with the input divided by that estimate."
    revised_ids = []

    def calculation(expression):
        return {
            "expression": expression, "proposed_result": "3.1667",
            "variable_bindings": [
                {"name": "n", "value": 10, "provenance_ref": "illustrative"},
                {"name": "guess", "value": 3, "provenance_ref": "illustrative"},
                {"name": "places", "value": 4, "provenance_ref": "illustrative"},
            ],
        }

    def handler(prompt, model):
        if model is PlannerOutput:
            return {
                "goal": "Explain and demonstrate the update",
                "user_requirements": ["Explain and demonstrate the update"],
                "acceptance_criteria": ["Explain and compute"],
                "agents": [{"agent_ref": "a1", "role": "Analyst", "instructions": "Solve.",
                            "capabilities": ["analysis"]}],
                "tasks": [{"task_ref": "t1", "title": "Demonstrate", "description": "Solve.",
                           "assigned_agent_ref": "a1", "expected_deliverables": ["Update"]}],
                "deliverables": [
                    {"deliverable_id": "deliv_1", "requirement_ref": "req_1", "task_ref": "t1",
                     "kind": "calculation", "text": "Demonstrate one update"},
                    {"deliverable_id": "deliv_2", "requirement_ref": "req_1", "task_ref": "t1",
                     "kind": "explanation", "text": "Explain the rule"},
                ],
            }
        if model is SpecialistOutput:
            return {"findings": explanation, "claims": [
                {"statement": statement, "category": "computation", "requirement_refs": ["deliv_1"],
                 "computation": calculation("round(avg(guess,n/divisor),places)")},
                {"statement": explanation, "category": "logical_inference",
                 "requirement_refs": ["deliv_2"]},
                {"statement": factual, "category": "logical_inference",
                 "premise_claim_ids": ["clm_1"]},
            ]}
        if model is RevisionOutput:
            assert "Undefined variable 'divisor'" in prompt
            claim_id, version = re.search(
                r"Target claim: claim_id=(\w+), expected_version=(\d+)", prompt,
            ).groups()
            revised_ids.append(claim_id)
            return {"updated_findings": statement, "revisions": [{
                "target_claim_id": claim_id, "expected_version": int(version),
                "new_statement": statement,
                "computation": calculation("round(avg(guess,n/guess),places)"),
                "revision_notes": "Use the current estimate as the divisor.",
            }]}
        assert model is ReviewerBatchOutput
        # The two targets are reviewed in separate calls. Fake the semantic check,
        # leaving real expression and lineage validation to the production toolkit.
        deliverable = "deliv_1" if statement in prompt else "deliv_2"
        return {"verdicts": [{"claim_id": "c1", "decision": "approve",
                             "rationale": "Checked the update.", "covered_deliverable_refs":
                                 [deliverable]}]}

    db = Database(settings.db_path)
    try:
        await db.initialize()
        runner = NetworkRunner(
            provider=FakeProvider(handler=with_document_audit_quotes(handler)), database=db,
            budget_manager=BudgetManager(db, settings), settings=settings,
        )
        result = await runner.run("Explain the square-root averaging update with a worked example.")
        trace = await db.get_run_trace(result.run_id)
        assert trace is not None
    finally:
        await db.close()
    assert len(revised_ids) == 1
    assert result.verification is not None, result.error
    assert result.verification.answer_complete is True
    assert statement in result.answer and explanation in result.answer
    assert factual not in result.answer
    assert any(not t.success and "Undefined variable" in t.error for t in trace.tool_executions)
    assert any(t.success and t.computed_result == "3.1667" for t in trace.tool_executions)


@pytest.mark.asyncio
async def test_structured_output_ladder_recovers_reasoning_heavy_calls(tmp_path):
    from crewforge.core.executor import ModelExecutor

    settings = CrewForgeSettings(_env_file=None, db_path=tmp_path / "limit.sqlite",
                                 max_retries=0, max_output_tokens=1700,
                                 structured_recovery_max_output_tokens=3000)
    attempts = 0

    class RecordingProvider(FakeProvider):
        caps = []

        async def generate_structured(self, prompt, response_model, **kwargs):
            self.caps.append(kwargs["max_output_tokens"])
            return await super().generate_structured(prompt, response_model, **kwargs)

    def handler(_, model):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            cap = (850, 1700)[attempts - 1]
            raise ProviderResponseError(
                "max_output_tokens", code="truncated_response", provider="fake", model="fake-model",
                usage=UsageMetrics(input_tokens=300, output_tokens=cap, reasoning_tokens=cap - 50,
                                   total_tokens=300 + cap, usage_reported=True),
                billing_outcome="billed",
            )
        assert model is DocumentPlan
        return {"deliverables": ["Determine eligibility"]}

    db = Database(settings.db_path)
    try:
        await db.initialize()
        await db.create_run(
            run_id="truncation", prompt="Decide", mode="network", config=settings.to_run_config(),
        )
        provider = RecordingProvider(handler=handler)
        executor = ModelExecutor(provider=provider, database=db,
                                 budget_manager=BudgetManager(db, settings), settings=settings)
        result = await executor.execute_structured(
            run_id="truncation", actor="lead", operation="planner", prompt="Decide",
            response_model=DocumentPlan, max_output_tokens=850,
        )
        assert result.parsed.deliverables == ["Determine eligibility"]
        assert provider.caps == [850, 1700, 3000]
        trace = await db.get_run_trace("truncation")
        failures = [e.payload for e in trace.events if e.event_type == "model_call_failed"]
        assert [event["usage"]["reasoning_tokens"] for event in failures] == [800, 1650]
        assert [event["response_schema"] for event in failures] == ["DocumentPlan"] * 2
    finally:
        await db.close()


def test_records_routing_requires_reconciliation_intent():
    assert records_style_request("Determine current authority under the corrected register.")
    assert records_style_request("Rely on the attachments and explain the conflicting entries.")
    assert not records_style_request("Translate the attached records into Spanish.")
    assert not records_style_request("Write an unrelated sorting program.")


@pytest.mark.asyncio
async def test_whole_answer_audit_requests_only_missing_atom(tmp_path):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "calibration.sqlite",
        enable_v7_collaboration=True, enable_compact_construction=True,
        separate_review_dimensions=False, max_retries=0, document_worker_max_partitions=1,
    )
    sources = [
        "A borrowed gauge needs a current calibration and a supervisor's counter-entry.",
        "This gauge was calibrated at the home lab this morning.",
        "The storage clerk recorded 20 degrees Celsius for a different gauge.",
        "A supervisor's counter-entry is missing from the transfer docket.",
    ]
    calibrated = "The borrowed gauge has a current calibration."
    unavailable = "The borrowed gauge cannot be used until a supervisor makes a counter-entry."
    counts = {"audit": 0, "repair": 0}

    def handler(prompt, model):
        if model is DocumentPlan:
            return {"deliverables": ["Determine usability and all outstanding prerequisites"]}
        ctx = json.loads(prompt)
        if model is DocumentReading:
            is_repair = "missing_parts" in ctx
            if is_repair:
                counts["repair"] += 1
                assert ctx["approved_atoms_to_keep"] == [calibrated]
                assert ctx["missing_parts"] == {"deliv_1": ["Determine counter-entry status."]}
            return {"findings": [{
                "answer": unavailable if is_repair else calibrated,
                "passage_numbers": [1, 4] if is_repair else [1, 2],
                "deliverable_refs": ["deliv_1"],
            }]}
        if model is DocumentReview:
            return {"checks": [{"claim": c["claim"], "supported": True} for c in ctx["claims"]]}
        assert model is DocumentAnswerAudit
        counts["audit"] += 1
        complete = counts["audit"] == 2
        assert [claim["text"] for claim in ctx["answer"]] == (
            [calibrated, unavailable] if complete else [calibrated]
        )
        return {"safe": True, "complete": complete, "reason": "Checked the transfer records.",
                "missing_parts": [] if complete else [
                    {"deliverable_id": "deliv_1", "missing_part": "Determine counter-entry status."}
                ], "covered_deliverable_ids": ["deliv_1"] if complete else []}

    db = Database(settings.db_path)
    try:
        await db.initialize()
        runner = NetworkRunner(provider=FakeProvider(handler=with_document_audit_quotes(handler)), database=db,
                               budget_manager=BudgetManager(db, settings), settings=settings)
        result = await runner.run(
            "Which requirements for using the borrowed gauge are valid, and what is missing?",
            reference_documents=[
                ReferenceDocument(doc_id="doc_1", source_ref="doc_1", title="Transfer docket",
                                  content=" ".join(sources)),
            ],
        )
    finally:
        await db.close()
    assert counts == {"audit": 2, "repair": 1}
    assert result.verification.answer_complete
    assert calibrated in result.answer and unavailable in result.answer
    assert "[doc_1]" in result.answer


def test_worker_prompt_has_no_case_specific_reconciliation_instruction():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "src/crewforge/core/worker.py"
    prompt_source = path.read_text().casefold()
    assert "roster eligibility from signatures" not in prompt_source
    assert "crates" not in prompt_source and "humidity" not in prompt_source


@pytest.mark.asyncio
@pytest.mark.parametrize("salvage_succeeds", [False, True])
async def test_grouped_document_workers_run_concurrently_and_salvage(tmp_path, salvage_succeeds):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "partitioned.sqlite",
        enable_v7_collaboration=True, enable_compact_construction=True,
        max_concurrency=2, max_retries=0, separate_review_dimensions=False,
        max_output_tokens=1000, worker_max_output_tokens=200,
        structured_recovery_max_output_tokens=800,
    )
    requirements = ["Resolve the North dispatch", "Resolve the South dispatch"]
    north = "North may dispatch because the release is signed."
    south = "South may not dispatch because no signed release exists."
    entered = set()
    ready = asyncio.Event()
    caps = []
    passage_snapshots = []

    class ConcurrentProvider(FakeProvider):
        async def generate_structured(self, prompt, response_model, **kwargs):
            if response_model is IndexedDocumentReading:
                ctx = json.loads(prompt)
                ref, = ctx["deliverables"]
                passage_snapshots.append(ctx["passages"])
                entered.add(ref)
                if len(entered) == 2:
                    ready.set()
                await asyncio.wait_for(ready.wait(), timeout=2)
                if ref == "deliv_2":
                    caps.append(kwargs["max_output_tokens"])
            return await super().generate_structured(prompt, response_model, **kwargs)

    def truncation():
        return ProviderResponseError(
            "max_output_tokens", code="truncated_response", provider="fake", model="fake-model",
        )

    def handler(prompt, model):
        if model is DocumentPlan:
            return {"deliverables": requirements}
        context = json.loads(prompt)
        if model is IndexedDocumentReading:
            if list(context["deliverables"]) == ["deliv_2"]:
                return truncation()
            return {"groups": [{"deliverable": "deliv_1",
                                "atoms": [{"text": north, "passages": [1, 2]}]}]}
        if model is IndexedDocumentSalvage:
            assert context["deliverable"] == requirements[1]
            return {"atoms": [{"text": south, "passages": [1, 3]}]} if salvage_succeeds else (
                truncation()
            )
        if model is DocumentReview:
            return {"checks": [
                {"claim": c["claim"], "supported": True, "covers": c["deliverables"]}
                for c in context["claims"]
            ]}
        assert model is DocumentAnswerAudit
        assert {item["text"] for item in context["answer"]} == (
            {north, south} if salvage_succeeds else {north}
        )
        return {
            "safe": True, "complete": salvage_succeeds,
            "covered_deliverable_ids": ["deliv_1", "deliv_2"] if salvage_succeeds else ["deliv_1"],
            "reason": "Checked against the policy and register.",
        }

    db = Database(settings.db_path)
    try:
        await db.initialize()
        runner = NetworkRunner(
            provider=ConcurrentProvider(handler=with_document_audit_quotes(handler)), database=db,
            budget_manager=BudgetManager(db, settings), settings=settings,
        )
        result = await runner.run(
            "Use the attached register to determine which dispatches may proceed.",
            reference_documents=[
                ReferenceDocument(
                    doc_id="doc_1", source_ref="doc_1", title="Dispatch policy and register",
                    content="Dispatch requires a signed release. North has a signed release. "
                            "South has no signed release.",
                )
            ],
        )
        trace = await db.get_run_trace(result.run_id)
    finally:
        await db.close()
    assert caps == [200, 400, 800]
    assert len(trace.plan.agents) == 2 and len(trace.plan.tasks) == 2
    assert all(p == passage_snapshots[0] for p in passage_snapshots)
    assert north in result.answer and (south in result.answer) is salvage_succeeds
    assert result.verification.answer_complete is salvage_succeeds
    assert len([event for event in trace.events
                if event.event_type == "document_worker_salvage"]) == 1


@pytest.mark.asyncio
async def test_review_chunk_failure_and_formatting_audit_keep_verified_content(tmp_path):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "review-chunks.sqlite",
        enable_v7_collaboration=True, enable_compact_construction=True,
        enable_targeted_repair=False, max_concurrency=1, max_retries=0,
        separate_review_dimensions=False, max_output_tokens=1000,
        review_max_output_tokens=200, structured_recovery_max_output_tokens=800,
    )
    labels = ["North", "East", "West", "Inner", "Outer"]
    records = " ".join(f"{label} cleared steps A, B, and C." for label in labels)
    planner_calls = 0
    batches = []
    diagnostic = "A harmless formatting note with many extra words. " * 24

    def handler(prompt, model):
        nonlocal planner_calls
        if model is DocumentPlan:
            planner_calls += 1
            if planner_calls == 1:
                return ProviderResponseError(
                    "max_output_tokens", code="truncated_response", provider="fake",
                    model="fake-model",
                )
            return {"deliverables": [f"Describe the {label} clearance" for label in labels]}
        ctx = json.loads(prompt)
        if model is IndexedDocumentReading:
            groups = []
            for ref in ctx["deliverables"]:
                index = int(ref.rsplit("_", 1)[1]) - 1
                label = labels[index]
                atoms = [{"text": f"{label} cleared step {step}.", "passages": [index + 1]}
                         for step in ("A", "B", "C")]
                groups.append({"deliverable": ref, "atoms": [
                    atoms[0], {**atoms[0], "passages": [index + 1, index + 1]},
                    {"text": "Malformed without passage indices."},
                    {"text": "Unfinished " * 90, "passages": [index + 1]},
                    *atoms[1:],
                ]})
            return {"groups": groups}
        if model is DocumentReview:
            texts = [claim["finding"] for claim in ctx["claims"]]
            batches.append(texts)
            if any("North" in text for text in texts):
                return ProviderResponseError(
                    "max_output_tokens", code="truncated_response", provider="fake",
                    model="fake-model",
                )
            checks = [{"claim": c["claim"], "supported": True, "covers": c["deliverables"],
                       "correction": diagnostic} for c in ctx["claims"]]
            return {"checks": [*checks, checks[0], {"claim": 200, "supported": False},
                               {"supported": False}]}
        assert model is DocumentAnswerAudit
        assert all(c["source"] == "doc_1" for a in ctx["answer"] for c in a["citations"])
        assert len(ctx["answer"]) == 5
        return json.dumps({
            "safe": False, "complete": False, "block_kind": "formatting",
            "covered_deliverable_ids": ["deliv_5"], "reason": diagnostic,
        })

    db = Database(settings.db_path)
    try:
        await db.initialize()
        runner = NetworkRunner(provider=FakeProvider(handler=with_document_audit_quotes(handler)), database=db,
                               budget_manager=BudgetManager(db, settings), settings=settings)
        result = await runner.run(
            "Use the attached register. Explain which steps each location cleared.",
            reference_documents=[ReferenceDocument(
                doc_id="doc_1", source_ref="doc_1", title="Clearance", content=records,
            )],
        )
        trace = await db.get_run_trace(result.run_id)
    finally:
        await db.close()
    assert planner_calls == 2
    assert [len(batch) for batch in batches] == [10, 10, 10, 5]
    assert all(batch == batches[0] for batch in batches[:3])
    assert "Outer cleared step C." in result.answer and "North cleared step A." not in result.answer
    assert "[doc_1]" in result.answer and "evd_" not in result.answer
    assert not result.verification.answer_complete
    assert trace.honesty_gate.release_mode == "partial"
    assert any(e.event_type == "document_answer_rerendered" for e in trace.events)
    audit = next(e.payload for e in trace.events if e.event_type == "document_answer_audited")
    assert json.loads(audit["raw_output"])["reason"] == diagnostic
    assert any(v.rationale.endswith("…") and len(v.rationale) <= 250
               for v in trace.review_verdicts)
    assert sum(e.payload["queued"] for e in trace.events
               if e.event_type == "document_review_queue") == 15


@pytest.mark.parametrize("canonical", [True, False])
def test_record_citation_needs_exact_verified_parent(canonical):
    from crewforge.core.retrieval import record_source
    from crewforge.schemas import Evidence

    parent = Evidence(run_id="r", source_ref="doc_1", source_type="external_retrieved",
                      excerpt="The final certificate was signed.", verified_in_input=True,
                      created_by="lead")
    excerpt = Evidence(
        run_id="r", source_ref=parent.evidence_id, source_type="external_retrieved",
        excerpt="certificate was signed", verified_in_input=True, created_by="worker",
        source_location=f"excerpt:{parent.evidence_id if canonical else 'evd_missing'}",
    )
    assert record_source(excerpt, {parent.evidence_id: parent}) == (
        "doc_1" if canonical else None
    )


@pytest.mark.asyncio
async def test_absent_quote_reopens_subrequirement_and_repairs_without_period(tmp_path):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "quotes.sqlite",
        enable_v7_collaboration=True, enable_compact_construction=True,
        separate_review_dimensions=False, document_worker_max_partitions=1,
    )
    move = "The parcel may move."
    missing = "Sera must sign the release"
    reviewed = []

    def handler(prompt, model):
        if model is DocumentPlan:
            return {"deliverables": ["Decide whether the parcel may move and who must sign."],
                    "subrequirements": [["State whether movement is allowed.",
                                         "Name the signer who must act."]]}
        ctx = json.loads(prompt)
        if model is DocumentReading:
            if "missing_parts" in ctx:
                assert ctx["missing_parts"] == {"deliv_1": ["Name the signer who must act."]}
                parts = [(missing, [2])]
            else:
                parts = [(move + " The documents say that when the.", [1]),
                         ("She holds the release.", [2])]
            return {"findings": [{"answer": text, "passage_numbers": refs,
                                  "deliverable_refs": ["deliv_1"]} for text, refs in parts]}
        if model is DocumentReview:
            return {"checks": [
                {"claim": c["claim"], "supported": True, "covers": c["deliverables"]}
                for c in ctx["claims"]
            ]}
        assert model is DocumentAnswerAudit
        by_text = {a["text"]: a["claim_id"] for a in ctx["answer"]}
        reviewed.append(set(by_text))
        return {"safe": True, "complete": True, "reason": "Read the answer.",
                "covered_deliverable_ids": ["deliv_1"],
                "coverage_quotes": [
                    {"subrequirement_id": "deliv_1.1", "claim_id": by_text[move], "quote": move},
                    {"subrequirement_id": "deliv_1.2", "claim_id": by_text.get(missing, by_text[move]),
                     "quote": missing},
                ]}

    db = Database(settings.db_path)
    try:
        await db.initialize()
        runner = NetworkRunner(provider=FakeProvider(handler=handler), database=db,
                               budget_manager=BudgetManager(db, settings), settings=settings)
        result = await runner.run(
            "Use the attached policy. Explain whether movement is allowed and who must sign.",
            reference_documents=[ReferenceDocument(
                doc_id="doc_1", source_ref="doc_1", title="Parcel policy",
                content="The parcel may move. Sera must sign the release.",
            )],
        )
        trace = await db.get_run_trace(result.run_id)
    finally:
        await db.close()
    assert reviewed == [{move}, {move, missing}]
    assert result.verification.answer_complete and missing in result.answer
    assert "She holds" not in result.answer and "when the" not in result.answer
    events = [e.payload for e in trace.events if e.event_type == "document_answer_audited"]
    assert events[0]["open_subrequirements"] == {"deliv_1": ["Name the signer who must act."]}
    assert not events[0]["complete"] and events[1]["complete"]
    assert sum(e.event_type == "model_call_completed"
               and e.payload.get("operation") == "document_coverage_repair"
               for e in trace.events) == 1


def test_record_prose_ignores_punctuation_as_semantic_requirement():
    from crewforge.core.record_prose import (
        unfinished_proposition,
        unsupported_record_attribute,
        without_trailing_fragment,
    )

    assert not unfinished_proposition("Sera must sign the release")
    assert not unfinished_proposition("The order says which")
    assert unfinished_proposition("The release was superseded when the.")
    assert without_trailing_fragment("The release is valid. It applies if.") == (
        "The release is valid."
    )
    assert unsupported_record_attribute("She approved it.", "Dara approved it.")
    assert unsupported_record_attribute("Dara is an engineer.", "Dara is a courier.")
    assert not unsupported_record_attribute("Dara is a courier.", "Dara is a courier.")
