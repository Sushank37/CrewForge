"""Release a stand-alone typed lookup without dispatching a language model."""

from datetime import UTC, date, datetime
from decimal import Decimal, localcontext

from crewforge.core.honesty_gate import HonestyGate
from crewforge.research.evidence import fx_passages
from crewforge.schemas import (
    ExecutionEvent,
    HonestyGateRecord,
    RunResult,
    RunStatus,
    VerificationSummary,
)


async def release_fx(
    snapshot, evidence, *, db, run_id, prompt, mode, provider, created_at, freshness_days
):
    fact = snapshot.fx
    missing = []
    verified = False
    if fact:
        stored = {
            (e.source_location, e.source_ref, e.content_hash, e.excerpt.partition("\n")[2])
            for e in evidence
        }
        with localcontext() as ctx:
            ctx.prec = 80
            verified = Decimal(fact.args["amount"]) * fact.reference_rate == fact.value and all(
                (p.id, p.url, p.content_hash, p.text) in stored for p in fx_passages(fact)
            )
    if verified:
        answer = fact.render(heading="Currency conversion")
        requested = (
            date.fromisoformat(fact.args["date"]) if "date" in fact.args else snapshot.at.date()
        )
        if (requested - fact.as_of).days > freshness_days:
            missing.append(
                f"The published observation exceeds the {freshness_days}-day freshness limit "
                "for the requested date."
            )
    else:
        answer = (
            "I could not verify a reference rate from [Frankfurter](https://api.frankfurter.dev/)."
        )
        missing.append("A verified conversion is unavailable.")
    answer = "\n\n".join([answer, *missing, *snapshot.notices])
    complete = verified and not missing
    verification = VerificationSummary(
        execution_completed=True,
        answer_complete=complete,
        content_released_safely=True,
        honesty_gate_passed=verified and mode == "network",
        coverage_methodology="typed_fx_source_binding_and_decimal_recomputation",
    )
    if mode == "network":
        await HonestyGate(db).persist_decision(
            HonestyGateRecord(
                run_id=run_id,
                passed=verified,
                release_mode="full" if complete else "partial",
                reasons=missing,
                verification_summary=verification,
            )
        )
    completed_at = datetime.now(UTC)
    usage = await db.aggregate_run_usage(run_id)
    result = RunResult(
        run_id=run_id,
        mode=mode,
        prompt=prompt,
        provider=provider.provider_name,
        model=provider.model_name,
        answer=answer,
        conversational_answer=answer,
        status=RunStatus.COMPLETED if complete else RunStatus.PARTIAL,
        answer_status="completed" if complete else None,
        missing_information=missing,
        verification=verification,
        synthesis_mode="deterministic_fx",
        usage=usage,
        created_at=created_at,
        completed_at=completed_at,
        latency_ms=max(0, (completed_at - created_at).total_seconds() * 1000),
    )
    await db.complete_run(result)
    await db.append_event(
        ExecutionEvent(
            run_id=run_id,
            actor="fx_rate",
            event_type="run_completed",
            message="Finished deterministic FX lookup.",
            payload={"status": result.status.value, "source_verified": verified},
        )
    )
    return result
