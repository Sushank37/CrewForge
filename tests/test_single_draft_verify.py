"""Scripted production-path checks for the single-draft verification strategy."""

import asyncio
import json
from pathlib import Path

import pytest

from crewforge.core.baseline import BASELINE_SYSTEM_PROMPT, BaselineModelOutput
from crewforge.core.draft_text import disproved_date_order, split_draft
from crewforge.core.draft_verify import DraftRepair, DraftReview, DraftVerifyPipeline
from crewforge.core.retrieval import ReferenceDocument
from crewforge.providers.base import ProviderConnectionError, ProviderTimeoutError
from tests.fake_provider import FakeProvider
from tests.test_draft_verify import approval, general, run_case


async def run_single_draft(tmp_path, handler, prompt, docs=(), **settings):
    return await run_case(tmp_path, handler, prompt, docs,
                          draft_verify_strategy="single_draft", **settings)


def document(ref, text):
    return ReferenceDocument(doc_id=ref, source_ref=ref, content=text)


@pytest.mark.asyncio
async def test_single_draft_same_first_contract_and_unchanged_release(tmp_path):
    text = "A useful and correct conclusion."
    prompt = "Give one conclusion."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            assert value.startswith("User request:\n" + prompt)
            assert provider.calls[-1]["system_prompt"] == BASELINE_SYSTEM_PROMPT
            return {"answer": text}
        assert schema is DraftReview
        return {"checks": [approval(1, text)]}

    provider = FakeProvider(handler=handler)
    result, trace = await run_single_draft(tmp_path, handler, prompt, provider=provider)
    assert result.answer == text and result.answer_status == "completed"
    assert result.usage.model_calls == 2
    assert {e.event_type for e in trace.events} >= {
        "draft_extracted_deterministically", "draft_release_diff",
    }
    authored = next(e.payload for e in trace.events if e.event_type == "draft_answer_written")
    assert authored["draft_source"] == "single_agent_equivalent" and authored["draft"] == text
    diff = next(e.payload for e in trace.events if e.event_type == "draft_release_diff")
    assert diff["changed"] == diff["removed"] == 0


@pytest.mark.asyncio
async def test_calendar_disproof_and_targeted_repair(tmp_path):
    initial = "The 17:05 signature on 15 July 2027 was after the cutoff."
    corrected = "The 17:05 signature on 15 July 2027 preceded the cutoff on 17 July 2027."
    prompt = "At 16:00 UTC on 17 July 2027, determine whether the signature preceded the cutoff."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": initial}
        ctx = json.loads(value)
        if schema is DraftRepair:
            assert initial == ctx["failed_claims"][0]["claim"]
            assert "calendar" in ctx["failed_claims"][0]["reason"]
            return {"changes": [{**general(corrected),
                                 "replaces": ctx["failed_claims"][0]["id"]}]}
        assert schema is DraftReview
        assert [c["text"] for c in ctx["claims"]] == [corrected]
        return {"checks": [approval(1, corrected)]}

    result, trace = await run_single_draft(tmp_path, handler, prompt)
    assert corrected in result.answer and initial not in result.answer, result.error
    assert result.answer_status == "completed" and not trace.tool_executions
    diff = next(e.payload for e in trace.events if e.event_type == "draft_release_diff")
    assert diff["changed"] == 1 and diff["removed"] == 0


@pytest.mark.asyncio
async def test_repair_cannot_replace_verified_original_or_lose_coverage(tmp_path):
    first = "The verified first answer remains intact."
    uncertain = "The second statement has no independent evidence."
    weaker = "The first answer should be discarded."
    before = {}

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": f"{first} {uncertain}"}
        ctx = json.loads(value)
        if schema is DraftReview:
            before.update({c["text"]: c["index"] for c in ctx["claims"]})
            return {"checks": [approval(before[first], first), {
                "index": before[uncertain], "verdict": "unsupported", "reason": "No support.",
            }]}
        assert schema is DraftRepair
        return {"changes": [{**general(weaker), "replaces": "protected-original"}]}

    result, trace = await run_single_draft(
        tmp_path, handler, "Give the first conclusion. State the second conclusion.",
    )
    assert first in result.answer and weaker not in result.answer
    assert result.answer_status == "completed_with_unverified"
    assert [entry["statement"] for entry in result.unverified_statements] == [uncertain]
    assert "**Unverified draft excerpts**" in result.answer
    assert any(e.event_type == "draft_repair_discarded" for e in trace.events)


@pytest.mark.asyncio
async def test_typed_quote_with_wrong_passage_and_spanning_quote_replay(tmp_path):
    context = "Say which permit applies. Say whether it was signed."
    draft = "The active permit has an uncertain signature."
    spans = "The current permit was signed by El."
    false = "The current permit was signed by Jo."
    docs = [document("doc_1", "The current permit is valid. El signed the current permit."),
            document("doc_2", "Jo signed a superseded permit.")]

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": draft}
        ctx = json.loads(value)
        if schema is DraftReview:
            claim, = ctx["claims"]
            if claim["text"] == draft:
                return {"checks": [{"index": 1, "verdict": "unsupported",
                                    "reason": "The register shows a signature."}]}
            assert claim["text"] == spans
            assert claim["deterministic_outcome"] == "unverifiable"
            assert "spans passages" in claim["checker_diagnostic"]
            past = approval(1, spans)
            past["coverage"].append({"requirement": "deliv_2", "quote": spans})
            past["passage_citations"] = [{"passage_number": 2,
                                          "quote": "El signed the current permit."}]
            return {"checks": [past]}
        assert schema is DraftRepair
        return {"changes": [
            {**general(false), "claim_class": "record_grounded",
             "passage_citations": [
                 {"passage_number": 1, "quote": "Jo signed a superseded permit."},
             ]},
            {**general(spans), "claim_class": "record_grounded",
             "replaces": ctx["failed_claims"][0]["id"],
             "passage_citations": [{"passage_number": 1, "quote": docs[0].content}]},
        ]}

    result, trace = await run_single_draft(tmp_path, handler, context, docs)
    assert spans in result.answer and false not in result.answer and "[doc_1]" in result.answer
    assert result.answer_status == "completed"
    assert any("absent from its numbered passage" in v.rationale for v in trace.review_verdicts)


@pytest.mark.asyncio
async def test_superseded_and_off_scope_claims_remain_unreleased(tmp_path):
    old = "A prior signature still counts for the current permit."
    off_scope = "An unrelated authorization counts for this site."
    fact = "The active register requires an on-site signature."
    docs = [document("doc_1", fact)]

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": f"{old} {off_scope} {fact}"}
        if schema is DraftReview:
            return {"checks": [
                {"index": 1, "verdict": "contradicted", "reason": "Superseded permit."},
                {"index": 2, "verdict": "contradicted", "reason": "Wrong site."},
                approval(3, fact),
                approval(100, old),
                approval(3, fact),
            ]}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_single_draft(tmp_path, handler, "Explain the permit rule.", docs)
    assert fact in result.answer and old not in result.answer and off_scope not in result.answer
    assert not result.unverified_statements
    assert len([v for v in trace.review_verdicts if v.decision.value == "reject"]) == 2


@pytest.mark.asyncio
async def test_chunk_timeout_and_repair_disconnect_keeps_ordered_verified_work(tmp_path):
    texts = [f"Context {i} supplies a complete sentence." for i in range(10)]
    safe = "The last verified fact is worth keeping."
    started = asyncio.Event()

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": " ".join([*texts, safe])}
        if schema is DraftReview:
            return {"checks": [approval(1, safe)]}
        assert schema is DraftRepair
        return ProviderConnectionError("Repair disconnected.", provider="fake", model="m")

    class ParallelProvider(FakeProvider):
        async def generate_structured(self, prompt, response_model, **kwargs):
            if response_model is DraftReview:
                claim = json.loads(prompt)["claims"][0]["text"]
                if claim in texts:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    raise ProviderTimeoutError(
                        "First review timed out.", provider="fake", model="m",
                    )
                started.set()
            return await super().generate_structured(prompt, response_model, **kwargs)

    result, trace = await run_single_draft(
        tmp_path, handler, "Give the verified fact. Check the other context.",
        provider=ParallelProvider(handler=handler), max_concurrency=2,
    )
    assert started.is_set() and safe in result.answer
    assert result.answer_status == "completed_with_unverified"
    assert len(result.unverified_statements) == 10
    assert any("Repair disconnected" in reason for reason in result.missing_information)
    assert len([v for v in trace.review_verdicts if v.decision.value == "approve"]) == 1


@pytest.mark.asyncio
async def test_deadline_after_draft_preserves_labeled_draft(tmp_path, monkeypatch):
    text = "A complete draft sentence is available for later checking."
    original = DraftVerifyPipeline._check

    async def delayed(self, *args, **kwargs):
        await asyncio.sleep(.42)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(DraftVerifyPipeline, "_check", delayed)

    def handler(value, schema):
        assert schema is BaselineModelOutput
        return {"answer": text}

    result, trace = await run_single_draft(
        tmp_path, handler, "Give a conclusion.", draft_verify_deadline_seconds=2.4,
    )
    assert text in result.answer and "**Unverified draft excerpts**" in result.answer
    assert result.answer_status == "completed_with_unverified"
    assert not result.referenced_claim_ids
    assert not trace.honesty_gate.passed
    assert result.usage.model_calls == 1


def test_archived_prose_split_preserves_facts_and_detects_bad_calendar_comparison():
    fixture = Path(__file__).parent / "fixtures/single_draft_archive_replay.json"
    rows = json.loads(fixture.read_text())
    for item in rows[:3]:
        original = "\n".join(f"- {statement}" for statement in item["drafted_claims"])
        split = split_draft(original)
        assert len(split) >= len(item["drafted_claims"])
        assert split[0][0] in original
        assert all(proposition in original for proposition, _ in split)
    bad = next(text for text, _ in split_draft(rows[3]["released_draft"])
               if "all after the cutoff" in text)
    prompt = "Decision cutoff at 16:00 UTC on 17 July 2027."
    records = ["On 15 July at 16:40 UTC the unit was recalibrated. "
               "At 17:05 Sima signed. At 17:20 Leon signed. At 17:45 Jules signed."]
    assert disproved_date_order(bad, prompt, records)


@pytest.mark.asyncio
async def test_public_result_and_trace_provenance_remain_backward_compatible(tmp_path):
    from crewforge.config import CrewForgeSettings
    from crewforge.public_mcp_service import PublicJobManager

    text = "The unverified draft proposition remains visibly labeled."

    def handler(value, schema):
        if schema is BaselineModelOutput:
            return {"answer": text}
        if schema is DraftReview:
            return {"checks": [{"index": 1, "verdict": "unsupported", "reason": "Unresolved."}]}
        assert schema is DraftRepair
        return {"changes": []}

    db_path = tmp_path / "jobs.sqlite"
    settings = CrewForgeSettings(
        _env_file=None, db_path=db_path, enable_draft_verify=True,
        draft_verify_strategy="single_draft",
    )
    manager = PublicJobManager(
        settings=settings, db_path=db_path, budget_db_path=tmp_path / "budget.sqlite",
        provider_factory=lambda _: FakeProvider(handler=handler),
    )
    try:
        job = await manager.enqueue_task(prompt="Give a conclusion.", mode="network")
        key = job["task_id"]
        task = manager._tasks.get(key)
        if task is not None:
            await asyncio.wait_for(task, timeout=5)
        result = await manager.get_task_result(key)
        trace = await manager.get_task_trace(key)
        assert result["status"] == "partial" and result["ready"]
        assert result["answer_status"] == trace["answer_status"] == "completed_with_unverified"
        assert result["unverified_statements"][0]["statement"] == text
        assert trace["draft_source"] == "single_agent_equivalent"
        events = {e["event_type"]: e for e in trace["events"]}
        assert events["draft_review_recorded"]["details"]["verdicts"][0]["verdict"] == "unsupported"
        delta = events["draft_release_diff"]["details"]["changes"][0]
        assert delta["change"] == "marked_unverified"
        assert "raw_output" not in events["draft_answer_written"]["details"]
    finally:
        await manager.shutdown()
