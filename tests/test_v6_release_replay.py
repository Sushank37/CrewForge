"""Replay the known rejected-allocation release failure without provider access."""

import json
from pathlib import Path

import pytest

from crewforge.core.honesty_gate import HonestyGate
from crewforge.schemas import (
    Claim,
    ClaimStatus,
    ExecutionPlan,
    ReviewDecision,
    ReviewVerdict,
    SynthesisOutput,
    VerificationStatus,
)
from crewforge.storage.database import Database

_STRESS_TRACE = Path(".crewforge/cf_final_stress_01/raw/network-internal-trace.json")


def _evaluate(gate, claims, verdicts):
    target = claims[-1]
    return gate.evaluate(
        run_id=target.run_id,
        original_prompt="Check the allocation.",
        plan=ExecutionPlan(run_id=target.run_id, goal="Check allocation"),
        synthesis=SynthesisOutput(accepted_segments=[{
            "segment_type": "accepted_claim",
            "claim_refs": [{"claim_id": target.claim_id, "claim_version": target.version}],
        }]),
        all_claims=claims, evidence_list=[], tool_executions=[], verdicts=verdicts,
        incomplete_tasks=[], extra_assumptions=[], extra_missing=[], uncertainties=[],
        is_partial_run=False,
    )


def test_rejected_witness_not_resurrected_but_replacement_can_release(tmp_path):
    gate = HonestyGate(Database(tmp_path / "release.sqlite"))
    rejected = Claim(
        run_id="test", author_agent_id="solver", statement="The list includes (2, 4, 5).",
        status="rejected", verification_status="contradicted",
    )
    latest = rejected.model_copy(update={
        "version": 2, "status": ClaimStatus.SUPPORTED,
        "verification_status": VerificationStatus.INDEPENDENTLY_REVIEWED_INFERENCE,
        "statement": "The feasible list includes (2,4,5).",
    })
    reject = ReviewVerdict(
        run_id="test", claim_id=rejected.claim_id, claim_version=1, reviewer_id="reviewer",
        decision="reject", rationale="The vector (2, 4, 5) violates the first period capacity.",
        review_dimension="feasibility",
    )
    approve = reject.model_copy(update={"claim_version": 2, "decision": ReviewDecision.APPROVE})
    blocked = _evaluate(gate, [rejected, latest], [reject, approve])
    assert latest.claim_id not in blocked.referenced_claim_ids
    assert "previously rejected allocation" in str(blocked.gate_record.rejected_claim_refs)
    corrected = latest.model_copy(update={"statement": "The feasible list includes (2,3,5)."})
    released = _evaluate(gate, [rejected, corrected], [reject, approve])
    assert corrected.claim_id in released.referenced_claim_ids


@pytest.mark.skipif(not _STRESS_TRACE.is_file(), reason="private local stress trace unavailable")
def test_saved_stress_claim_and_verdicts_replay_through_gate(tmp_path):
    trace = json.loads(_STRESS_TRACE.read_text())["persisted_trace"]
    # Pick the archived violation and later approval. Do not copy benchmark input into tests.
    prior = next(v for v in trace["review_verdicts"]
                 if v["decision"] == "reject" and "violates" in v["rationale"])
    claim_id = prior["claim_id"]
    claims = [
        Claim.model_validate(row) for row in trace["claims"] if row["claim_id"] == claim_id
    ]
    verdicts = [
        ReviewVerdict.model_validate(row)
        for row in trace["review_verdicts"] if row["claim_id"] == claim_id
    ]
    report = _evaluate(HonestyGate(Database(tmp_path / "replay.sqlite")), claims, verdicts)
    assert claim_id not in report.referenced_claim_ids
    assert "previously rejected allocation" in str(report.gate_record.rejected_claim_refs)
