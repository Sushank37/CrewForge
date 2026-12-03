import json

import pytest

from crewforge.core.baseline import BaselineModelOutput
from crewforge.core.draft_verify import DraftRepair, DraftReview
from tests.test_affirmative_draft import run_affirmative
from tests.test_draft_verify import approval
from tests.test_single_draft_verify import document


@pytest.mark.parametrize(
    "verdict,marker,objection",
    [
        ("unsupported", None, True),
        ("partly supported", None, True),
        (None, None, True),
        ("unsupported", "uncertain", False),
        ("uncertain", "uncertain, not objecting", False),
        ("unsupported", "maybe", True),
        ("supported", None, False),
    ],
)
def test_indexed_verdict_survives_legacy_or_malformed_fields(verdict, marker, objection):
    review = DraftReview.model_validate(
        {
            "checks": [
                {
                    "index": 1,
                    "verdict": verdict,
                    "reason": "Check the record.",
                    "objection_basis": marker,
                }
            ]
        }
    )
    (check,) = review.checks
    assert (check.verdict != "supported" and check.objection_basis != "uncertain") == objection


@pytest.mark.parametrize("cited", ["doc_1", "up_1"])
@pytest.mark.asyncio
async def test_literal_source_is_corrected_before_review(tmp_path, cited):
    docs = [document("doc_1", "A request was filed."), document("doc_2", "The panel is sealed.")]

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": f"The register states “The panel is sealed.” [{cited}]."}
        if schema is DraftRepair:
            return {"changes": []}
        ctx = json.loads(prompt)
        (claim,) = ctx["claims"]
        assert claim["document_refs"] == ["doc_2"]
        assert claim["passage_citations"] == [{"passage_number": 2, "quote": docs[1].content}]
        return {"checks": [approval(1, claim["text"])]}

    result, trace = await run_affirmative(tmp_path, handler, "State the panel condition.", docs)
    assert docs[1].content in result.answer and "[doc_2]" in result.answer
    assert cited not in result.answer
    assert any(e.event_type == "draft_citation_corrected" for e in trace.events)


@pytest.mark.parametrize("quote,reviewable", [("unbroken. Inventory", True), ("absent", False)])
@pytest.mark.asyncio
async def test_cross_record_quote_requires_review_absent_quote_is_blocked(
    tmp_path,
    quote,
    reviewable,
):
    docs = [document("doc_1", "Seal unbroken."), document("doc_2", "Inventory complete.")]
    seen = []

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": f"The report states “{quote}” [doc_1]."}
        if schema is DraftRepair:
            return {"changes": []}
        seen.extend(json.loads(prompt)["claims"])
        return {"checks": [{"index": 1, "verdict": "unsupported", "reason": "Not one record."}]}

    result, _ = await run_affirmative(tmp_path, handler, "Describe the report.", docs)
    assert bool(seen) == reviewable
    assert quote not in result.answer


@pytest.mark.asyncio
async def test_objection_with_matching_evidence_is_not_approval_of_semantics(tmp_path):
    docs = [document("doc_1", "Permit signed."), document("doc_2", "Permit revoked.")]

    def handler(prompt, schema):
        if schema is BaselineModelOutput:
            return {"answer": "[doc_1] The permit is currently valid."}
        if schema is DraftRepair:
            return {"changes": []}
        return {
            "checks": [
                {
                    "index": 1,
                    "verdict": "unsupported",
                    "reason": "It was revoked.",
                    "passage_citations": [{"passage_number": 2, "quote": "Permit revoked."}],
                }
            ]
        }

    result, _ = await run_affirmative(tmp_path, handler, "State current validity.", docs)
    assert "currently valid" not in result.answer


def test_legacy_replay_keeps_indexed_objections_and_binds_to_exact_statements():
    from scripts.archived_draft_review import read_archived_review
    payload = {"claims": ["a", "b"], "raw_output": "incomplete JSON",
               "verdicts": [{"index": 2, "verdict": "not established", "coverage": "malformed"},
                            {"index": 99, "verdict": "supported"}]}
    bound, joint = read_archived_review(payload, {"a": "First.", "b": "Second."})
    assert list(bound) == ["Second."] and not joint
    verdict, = DraftReview.model_validate({"checks": bound["Second."]}).checks
    assert verdict.objection_basis == "affirmative" and verdict.verdict == "unsupported"
